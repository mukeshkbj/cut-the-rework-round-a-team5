"""Job 6, staff and upskill. Stdlib inference, no model calls.

    run_job6(company_dir, upstream, out_dir, arm="full")     writes out_dir/job6.jsonl
    gate_failures(company, person_id, rid)                   gate names the person fails for that request
    judge_draft(company, rid, performers)                    (verdict, corrected) for a planted staffing draft
    python -m team5.job6 --set data/dev [--arm off|on|full|curve/n3|all]
    python -m team5.job6 --fit-ranker out/labels/v2      refits the shared Job 6/8 ranker on train (offline, NumPy and SciPy)
    python -m team5.job6 --fit-reviewer                      refits REVIEW_WEIGHTS on data/train from truth
    python -m team5.job6 --fit [--labels DIR]                refits WEIGHTS on data/train from truth, reading notes through the labels in DIR

Arms: off reads no context/, on reads context/human, full adds context/approver, curve/nN reads the first N rows of
corrections.jsonl and no approved_job files. `upstream` is unused: Job 6 depends on nothing earlier.
All note wording goes through team5.reader (labels capacity, leaving, refusal, waiver, rumour). Only structure is read here:
authors, names, request ids and numbers.
"""
import argparse, collections, datetime as dt, itertools, json, math, os, random, re, statistics
from team5 import reader

KINDS = ("wfm", "pm", "hr", "tech")
FEATURES = ("lvl", "ev", "cap", "free", "yrs", "ydept", "track", "pref", "task", "team", "dev_pref", "dev_fam", "ready", "grade", "clr", "certm", "head", "indept")
# Fit on data/train live requests by `--fit`: one weight per feature, pairwise logistic on "chosen beats not chosen".
WEIGHTS = {
    "wfm": (3.9, 5.1, 2.6, -0.1, 2.8, 4.0, 1.9, 4.7, 7.6, 3.8, 1.7, 2.3, -0.8, -1.5, -0.2, -1.2, 6.2, 2.7),
    "pm": (3.4, 4.9, 2.1, 1.1, 0.2, 4.6, 1.6, 4.6, 11.5, 3.3, 0.4, 1.9, -0.4, -0.5, -0.2, 0.3, 4.8, 1.5),
    "hr": (4.5, 3.8, 2.2, 1.6, 1.1, 4.3, 1.6, 5.0, 8.3, 3.7, 2.6, 6.1, 1.1, -0.1, -1.3, -1.7, 5.8, 2.3),
    "tech": (6.2, 8.2, 2.2, 0.6, 0.6, 3.8, 3.5, 4.3, 7.4, 4.8, 1.2, 2.0, 0.1, 0.9, 0.1, 0.6, 6.1, 2.2),
}
# Pooled reviewer model. Same features as performers, then six reviewer features.
REVIEW_WEIGHTS = (
    2.771042, 5.48798, 2.737982, 0.510131, -0.597592, 0.554771, 2.696668, 4.855983,
    8.240543, 5.308897, 2.428103, 3.306213, -0.172881, 0.033408, -1.144035, 0.226798,
    0.0, 1.410246, 1.662625, 1.410246, -1.33048, 3.682668, 0.465109, 3.967751,
)
EV = {"self": 0, "observed": 1, "certified": 2}
NEED = {"any": 0, "observed": 1, "certified": 2}
GATES = ("skill", "evidence", "cert", "availability", "clearance", "site", "leaving", "capacity_truth", "hard_no")
EPOCH_YEAR = 2027          # leaver "month 1" is January of this year
P_CONSULT = {True: 0.85, False: 0.15}   # an hr approver consults on a team of two or more people, rarely otherwise
BETTER_FIT = 3.0           # score lead per person my team needs over a draft with no failed gate before the draft goes back as better_fit
TEMPER = 0.5               # weight of ranking evidence against the consult cue when inferring the approver
MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


def rd(path, default=None):
    if not os.path.exists(path): return default
    with open(path) as f: return json.load(f) if path.endswith(".json") else [json.loads(x) for x in f if x.strip()]


def wr(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)


def pdate(s):
    """ISO, dd/mm/yyyy (or mm/dd when the second field cannot be a month), yyyymmdd, ddmmyyyy, '27 May 2028', 'May 27, 2028', 'yyyy/mm/dd'."""
    s = str(s or "").strip(); nums = re.findall(r"\d+", s)
    mon = next((MONTHS[w[:3]] for w in re.findall(r"[A-Za-z]+", s.lower()) if w[:3] in MONTHS), None)
    try:
        if len(nums) == 1 and len(nums[0]) == 8: n = nums[0]; y, m, d = (int(n[:4]), int(n[4:6]), int(n[6:])) if int(n[:4]) > 1900 else (int(n[4:]), int(n[2:4]), int(n[:2]))
        elif mon and len(nums) == 2: m, (d, y) = mon, sorted(map(int, nums))
        elif len(nums) == 3 and len(nums[0]) == 4: y, m, d = map(int, nums)
        elif len(nums) == 3: d, m, y = map(int, nums); d, m = (m, d) if m > 12 >= d else (d, m); y += 2000 * (y < 100)
        else: return None
        return dt.date(y, m, d)
    except ValueError: return None


# ---------------------------------------------------------------- company

def capacity_hint(note, person):
    """Recover a missing capacity when the two hours can be matched without wording."""
    if not person or note["kind"] != "checkin": return None
    recorded = person["free_hours"]
    values = [int(v) for v in re.findall(r"\b\d+", note["text"])]
    if len(values) != 2 or recorded not in values: return None
    actual = sum(values) - recorded
    return actual if 0 <= actual <= recorded else None


def load(company_dir, arm="full"):
    n_corr = int(re.search(r"\d+", arm.split("n")[-1]).group()) if arm.startswith("curve") else None
    co = rd(f"{company_dir}/company.json"); people = {p["id"]: p for p in rd(f"{company_dir}/people.jsonl", [])}
    C = {"dir": company_dir, "arm": arm, "co": co, "P": people, "R": {r["rid"]: r for r in rd(f"{company_dir}/requests.jsonl", [])},
         "hours": {}, "leave": {}, "refuse": set(), "waive": set(), "hum": {}, "fit": None, "evidence": []}
    names = sorted(((p["name"], pid) for pid, p in people.items()), key=lambda x: -len(x[0]))
    hints = {}
    for n in rd(f"{company_dir}/notes.jsonl", []):
        author = n.get("author")
        hint = capacity_hint(n, people.get(author))
        if hint is not None: hints.setdefault(author, set()).add(hint)
        lab, _, val = reader.note(n["text"]).partition("|")
        if lab not in ("capacity", "leaving", "refusal", "waiver"): continue   # rumours and everything else do not count
        pid = n.get("author") or next((i for nm, i in names if nm in n["text"]), None)
        if lab == "waiver":
            for rid in re.findall(r"\bRQ\d+\b", n["text"]):
                C["waive"].update((i, rid) for nm, i in names if nm in n["text"])
        elif pid in people:
            if lab == "capacity": C["hours"][pid] = int(float(val))
            elif lab == "leaving": C["leave"][pid] = int(val)
            else: C["refuse"].add((pid, val))
    # An explicit capacity label outranks a structural hint. Abstain on conflicts.
    for pid, values in hints.items():
        if len(values) == 1: C["hours"].setdefault(pid, next(iter(values)))
    if arm != "off":
        C["hum"] = {r["id"]: r for r in rd(f"{company_dir}/context/human/people_context.jsonl", [])}
        C["fit"] = rd(f"{company_dir}/context/human/style_fit.json")
    ap = f"{company_dir}/context/approver"
    if arm in ("full", "untrained", "card_off") or arm.startswith("runs"): C["evidence"] = rd(f"{ap}/approved_job6.jsonl", [])
    elif n_corr is not None:
        rows = sorted(rd(f"{ap}/corrections.jsonl", []), key=lambda r: r["seq"])[:n_corr]
        C["evidence"] = [{"rid": r["key"], "performers": r["value"]} for r in rows if r["job"] == 6 and r["verdict"] == "approve"]
    C["post"] = {}
    return C


def _co(company, arm="off"): return company if isinstance(company, dict) else load(company, arm)


def gate_failures(company, person_id, rid, role="performer"):
    """Every gate the person fails for the request, in GATES order. A reviewer needs one more level and is not held to hours."""
    C = _co(company); p, r = C["P"][person_id], C["R"][rid]; sk = p["skills"].get(r["family"]); need = r["level"] + (role == "reviewer")
    end = (pdate(r["start"]) or dt.date(EPOCH_YEAR, 6, 1)) + dt.timedelta(weeks=r["weeks"]); out = []
    if p["dept"] not in r["pool"] or not sk or sk["level"] < need: out.append("skill")
    if sk and EV[sk["evidence"]] < NEED[r["evidence"]]: out.append("evidence")
    if sk and r["evidence"] == "certified" and EV[sk["evidence"]] >= 2 and (person_id, rid) not in C["waive"]:
        d = pdate(p["certificates"].get(r["family"]))
        if not d or d < end: out.append("cert")
    if role == "performer" and p["free_hours"] < r["hours"]: out.append("availability")
    if p["clearance"] < r["clearance_min"]: out.append("clearance")
    if r["site"] and p["site"] != r["site"]: out.append("site")
    if person_id in C["leave"] and (end.year - EPOCH_YEAR) * 12 + end.month >= C["leave"][person_id]: out.append("leaving")
    if role == "performer" and C["hours"].get(person_id, p["free_hours"]) < r["hours"]: out.append("capacity_truth")
    if (person_id, r["family"]) in C["refuse"]: out.append("hard_no")
    return out


# ---------------------------------------------------------------- ranking

def feats(C, p, r, team):
    """Skills, availability, experience, track record, then the Maya components: evidence, task fit, team fit, true capacity, development fit. Headroom and own-department experience are steps, not slopes."""
    sk = p["skills"][r["family"]]; h = C["hum"].get(p["id"]); ws = h["work_style"] if h else None; cap = C["hours"].get(p["id"], p["free_hours"])
    tf = C["fit"]["task_fit"][ws][r["family"]] if ws else 0.0
    mates = [C["hum"][q]["work_style"] for q in team if q in C["hum"]]
    tm = sum(C["fit"]["team_fit"][ws][m] for m in mates) / len(mates) if ws and mates else 0.0
    d = pdate(p["certificates"].get(r["family"])) if r["evidence"] == "certified" else None
    end = (pdate(r["start"]) or dt.date(EPOCH_YEAR, 6, 1)) + dt.timedelta(weeks=r["weeks"])
    goal = h["development_goal"] if h else None
    return (min(sk["level"] - r["level"], 3) / 3, EV[sk["evidence"]] / 2, min(cap / r["hours"], 3) / 3, p["free_hours"] / 40, sum(p["years_in_dept"].values()) / 15,
            p["years_in_dept"].get(r["dept"], 0) / 15, p["track_record"], p["skills"].get(r["preferred_skill"], {}).get("level", 0) / 5, tf, tm,
            float(goal == r["preferred_skill"]), float(goal == r["family"]), p["readiness"] / 3, p["grade"] / 6, p["clearance"] / 3,
            min(max((d - end).days if d else 0, 0), 365) / 365, float(sk["level"] > r["level"]), float(p["years_in_dept"].get(r["dept"], 0) > 0))


def dot(w, f): return sum(a * b for a, b in zip(w, f))


def pool(C, r, role="performer"):
    return [pid for pid in C["P"] if not gate_failures(C, pid, r["rid"], role)]


def blend(post): return tuple(sum(post[k] * WEIGHTS[k][i] for k in KINDS) for i in range(len(FEATURES)))


def pick(C, r, w, cand, k, team):
    """Greedy: best candidate given the people already chosen."""
    best = sorted(cand, key=lambda pid: (-dot(w, feats(C, C["P"][pid], r, team)), pid))
    return best[:k]


def reviewers(C, r, team):
    top = max((C["P"][q]["grade"] for q in team), default=0)
    return [q for q in pool(C, r, "reviewer") if q not in team and C["P"][q]["grade"] >= top]


def reviewer_features(C, pid, r, team):
    p = C["P"][pid]
    years = p["years_in_dept"].get(r["dept"], 0)
    # Hours are preferences for reviewers, never hard eligibility gates.
    return feats(C, p, r, team) + (
        p["skills"][r["family"]]["level"] / 5, years > 0, p["dept"] == r["dept"], min(years, 5) / 5,
        p["free_hours"] >= r["hours"], C["hours"].get(pid, p["free_hours"]) >= r["hours"])


def build_team(C, r, w):
    team, rest = [], pool(C, r)
    while rest and len(team) < r["n"]:
        c = pick(C, r, w, rest, 1, team)[0]; team.append(c); rest.remove(c)
    rev = None
    if r["need_reviewer"]:
        rev = max(reviewers(C, r, team), default=None,
                  key=lambda q: dot(REVIEW_WEIGHTS, reviewer_features(C, q, r, team)))
    return team, rev


def upskill(C, r, team):
    out = []
    for q in team:
        lv = C["P"][q]["skills"].get(r["preferred_skill"], {}).get("level", 0)
        if lv <= 1: out.append({"person": q, "skill": r["preferred_skill"], "weeks": 8 if lv == 0 else 4})
    return out


# A Plackett-Luce model fitted to public train Job 6 decisions. Performers and
# reviewers share a utility, but have different gates and different teammates.
# Experience and capacity saturate at five years and 1.5x demand. Extra hours matter
# most near the request size, especially for a reviewer with no hours gate.
RANK_FEATURES = ("lvl", "ev", "track", "pref", "task", "team", "dev_pref", "dev_fam", "head")
RANK_WEIGHTS = {
    "wfm":  (11.147, 13.377, 8.335, 13.54, 21.601, 13.229, 4.196, 7.357, 18.584, 13.198, 19.230, 10.545),
    "pm":   (11.224, 13.638, 8.335, 13.54, 40.345, 13.229, 4.168, 8.228, 18.584, 13.198, 18.324, 2.282),
    "hr":   (11.640, 12.659, 8.335, 13.54, 21.269, 13.229, 9.134, 18.162, 18.584, 13.198, 20.378, 6.445),
    "tech": (20.153, 24.162, 8.335, 13.54, 22.493, 13.229, 4.252, 6.807, 18.584, 13.198, 17.362, 5.995),
}


def rank_features(staff, pid, r, team):
    p = staff["P"][pid]
    features = dict(zip(FEATURES, feats(staff, p, r, team)))
    years = p["years_in_dept"].get(r["dept"], 0)
    hours = staff["hours"].get(pid, p["free_hours"])
    return tuple(features[k] for k in RANK_FEATURES) + (
        min(years / 5, 1), min(hours / (1.5 * r["hours"]), 1), float(hours >= r["hours"]))


def choices(staff, r, row, features=rank_features):
    """Each role has alternative pick orders. At each pick, put the chosen candidate first."""
    team = row["performers"]
    up = [x["person"] for x in row.get("upskill", [])]
    for review in (False, True):
        chosen = [row.get("reviewer")] if review else team
        if not chosen or not chosen[0]: continue
        eligible = reviewers(staff, r, team) if review else pool(staff, r)
        if len(eligible) < 2 or not set(chosen).issubset(eligible): continue
        orders = []
        # Only upskill preserves selection order. Never assume the sorted
        # submission order is the order in which teammates were selected.
        if len(chosen) > 5: continue  # bound factorial work on atypically large teams
        for order in itertools.permutations(chosen):
            if not review and [q for q in order if q in up] != up: continue
            picks = []
            for i, pid in enumerate(order):
                rest = team if review else order[:i]
                candidates = [pid] + [q for q in eligible if q != pid and q not in rest]
                if len(candidates) > 1:
                    picks.append([features(staff, q, r, rest) for q in candidates])
            orders.append(picks)
        if orders: yield orders


def infer_styles(staff, features=rank_features):
    """Estimate department preferences before departures, demand changes and arrivals."""
    scores = collections.defaultdict(lambda: dict.fromkeys(KINDS, 0.0))
    for row in staff["evidence"]:
        r = staff["R"].get(row["rid"])
        if not r: continue
        ll = scores[r["dept"]]
        for orders in choices(staff, r, row, features):
            for kind, weights in RANK_WEIGHTS.items():
                probability = 0.0
                for picks in orders:
                    p = 1.0
                    for cand in picks:
                        utilities = [dot(weights, x) for x in cand]
                        p /= sum(math.exp(v - utilities[0]) for v in utilities)
                    probability += p
                ll[kind] += math.log(probability + 0.002)  # tolerate occasional noisy approvals
        if "consult" in row and len(row["performers"]) + bool(row.get("reviewer")) >= 2:
            # Consultation strongly suggests HR. Its absence is weaker evidence.
            ll["hr"] += 5.0 if row["consult"] else math.log(1 - P_CONSULT[True])
    for dept, ll in scores.items():
        peak = max(ll.values())
        prob = {k: math.exp(v - peak) for k, v in ll.items()}
        total = sum(prob.values())
        staff["post"][dept] = {k: v / total for k, v in prob.items()}


def ranked_row(C, r, post, weights, *, prior=None, fresh=frozenset(), features=rank_features):
    """Pick a team in order. An approved team can be retained across monthly events."""
    rid = r["rid"]
    team = []

    def merit(pid):
        return dot(weights, features(C, pid, r, team))

    remaining = pool(C, r)
    old = prior["performers"] if prior else []
    eligible = bool(prior) and len(old) == r["n"] and set(old).issubset(remaining)
    while remaining and len(team) < r["n"]:
        pick = max(remaining, key=merit)
        team.append(pick)
        remaining.remove(pick)

    # A reviewer loss alone need not displace approved performers. A
    # newcomer can still win either job, subject to the normal gates.
    if eligible and not fresh.intersection(team):
        team, training = old, prior["upskill"]
    else:
        training = upskill(C, r, team)
    reviewer = None
    if r["need_reviewer"]:
        candidates = reviewers(C, r, team)
        if prior and prior["reviewer"] in candidates:
            candidates = [q for q in candidates if q in fresh or q == prior["reviewer"]]
        reviewer = max(candidates, default=None, key=merit)
    escalate = (len(team) < r["n"] or (r["need_reviewer"] and not reviewer)
                or any((q, rid) in C["waive"] for q in team))
    return {"rid": rid, "performers": sorted(team), "reviewer": reviewer, "upskill": training,
            "escalate": escalate, "consult": post["hr"] > 0.5 and len(team) + bool(reviewer) >= 2}


def rank_blend(post):
    return tuple(sum(post[k] * w[i] for k, w in RANK_WEIGHTS.items())
                 for i in range(len(RANK_FEATURES) + 3))


def team_key(row):
    return tuple(sorted(row["performers"])), row["reviewer"]


def proposals(C, r, post):
    """Accumulate each style's posterior mass by complete team, including the reviewer."""
    rows = []
    support = collections.Counter()
    for kind, weights in RANK_WEIGHTS.items():
        row = ranked_row(C, r, post, weights)
        key = team_key(row)
        support[key] = min(1.0, support[key] + post[kind])
        rows.append(row)
    return rows, support


def vote(C, r, post):
    """Choose the most probable complete team, breaking ties with the blended choice."""
    blended = ranked_row(C, r, post, rank_blend(post))
    rows, support = proposals(C, r, post)
    chosen = max([blended, *rows], key=lambda row: support[team_key(row)])
    return chosen, support[team_key(chosen)]


def row_for(C, r, post):
    if C["fit"]: return vote(C, r, post)[0]
    w = blend(post); team, rev = build_team(C, r, w)
    esc = len(team) < r["n"] or (r["need_reviewer"] and not rev) or any((q, r["rid"]) in C["waive"] for q in team)
    consult = post["hr"] > 0.5 and len(team) + bool(rev) >= 2
    return {"rid": r["rid"], "performers": sorted(team), "reviewer": rev, "escalate": bool(esc), "consult": bool(consult), "upskill": upskill(C, r, team)}


# ---------------------------------------------------------------- the approver of each department

def kind_loglik(C, rows):
    """Log-likelihood of the approved teams under each approver kind: chosen member against the eligible pool, plus the consult cue."""
    ll = dict.fromkeys(KINDS, 0.0)
    for row in rows:
        r = C["R"].get(row["rid"])
        if not r or not row.get("performers") or any(q not in C["P"] or r["family"] not in C["P"][q]["skills"] for q in row["performers"]): continue
        cand = set(pool(C, r)) | set(row["performers"])
        for k in KINDS:
            for c in row["performers"]:
                rest = [q for q in row["performers"] if q != c]
                s = {u: dot(WEIGHTS[k], feats(C, C["P"][u], r, rest)) for u in cand if u not in rest}; m = max(s.values())
                ll[k] += TEMPER * (s[c] - m - math.log(sum(math.exp(v - m) for v in s.values())))
        if "consult" in row:
            many = len(row["performers"]) + bool(row.get("reviewer")) >= 2
            ll["hr"] += math.log(P_CONSULT[many] if row["consult"] else 1 - P_CONSULT[many]) if many else (-4.0 if row["consult"] else 0.0)
            for k in KINDS[:2] + KINDS[3:]: ll[k] += -4.0 if row["consult"] else 0.0
    return ll


def posterior(C, dept):
    if not C["post"] and C.get("fit") and C["evidence"]: infer_styles(C)
    if dept in C["post"]: return C["post"][dept]
    rows = [e for e in C["evidence"] if C["R"].get(e["rid"], {}).get("dept") == dept]
    ll = kind_loglik(C, rows) if rows else dict.fromkeys(KINDS, 0.0); m = max(ll.values()); z = sum(math.exp(v - m) for v in ll.values())
    C["post"][dept] = {k: math.exp(ll[k] - m) / z for k in KINDS}
    return C["post"][dept]


# ---------------------------------------------------------------- planted drafts (a draft is a team)

def judge_draft(company, rid, performers):
    """('approve', None); ('send_back', gate) for the first gate a drafted person fails; ('send_back', 'better_fit') when my team clearly outranks the draft."""
    C = _co(company, "full"); r = C["R"][rid]
    for q in performers:
        f = gate_failures(C, q, rid)
        if f: return "send_back", f[0]
    w = blend(posterior(C, r["dept"])); mine, _ = build_team(C, r, w)
    total = lambda t: sum(dot(w, feats(C, C["P"][q], r, [x for x in t if x != q])) for q in t) / max(1, len(t))
    return ("send_back", "better_fit") if total(mine) - total(performers) > BETTER_FIT else ("approve", None)


# ---------------------------------------------------------------- run

AGREE = {}   # rid -> chance, under the approver posterior, that the approver would pick the team I chose; from the last run


def agreement(C, r, post, row):
    """Posterior mass of the approver kinds whose own best team (and reviewer) equals mine."""
    if C["fit"]:
        _, support = proposals(C, r, post)
        return support[team_key(row)]
    same = lambda team, rev: sorted(team) == sorted(row["performers"]) and rev == row["reviewer"]
    return sum(post[k] for k in KINDS if same(*build_team(C, r, WEIGHTS[k])))


def run_job6(company_dir, upstream, out_dir, arm="full"):
    C = load(company_dir, arm); rows = []; AGREE.clear()
    for r in C["R"].values():
        if r["kind"] != "live": continue
        post = posterior(C, r["dept"])
        if C["fit"]:
            row, support = vote(C, r, post)
        else:
            # The shared ranker depends on task and team fit. With no human
            # context, use the original pairwise model and its own agreement.
            row = row_for(C, r, post)
            support = agreement(C, r, post, row)
        rows.append(row)
        AGREE[r["rid"]] = support
    wr(f"{out_dir}/job6.jsonl", rows)
    return rows


def fit_ranker(labels):
    """Refit RANK_WEIGHTS on train only. NumPy and SciPy are offline dependencies."""
    import numpy as np
    from scipy.optimize import minimize

    # Share all coefficients across styles, with regularized offsets for the
    # skill, task, development and capacity signals that distinguish styles.
    columns = RANK_FEATURES + ("years", "room", "available")
    varying = [columns.index(k) for k in ("lvl", "ev", "task", "dev_pref", "dev_fam", "room", "available")]
    features, starts, order_ids, role_ids, styles = [], [], [], [], []
    if not os.path.isdir(labels): raise FileNotFoundError(labels)
    for company in sorted(os.listdir("data/train")):
        path = f"data/train/{company}"
        if not os.path.isdir(path): continue
        reader.CACHE.clear()
        label_file = f"{labels}/{company}.jsonl"
        if not os.path.isfile(label_file): raise FileNotFoundError(label_file)
        reader.load(label_file)
        staff = load(path, "full")
        prefs = rd(f"{path}/truth/prefs.json")["staffing"]
        for rid, row in rd(f"{path}/truth/job6.json")["rows"].items():
            r = staff["R"][rid]
            for orders in choices(staff, r, row):
                role = len(styles)
                styles.append(prefs[r["dept"]])
                for order in orders:
                    for candidates in order:
                        starts.append(len(features))
                        order_ids.append(len(role_ids))
                        features.extend(candidates)
                    role_ids.append(role)

    # Group candidates into picks, picks into orders and orders into roles.
    role_ids = np.asarray(role_ids)
    role_starts = np.r_[0, 1 + np.flatnonzero(np.diff(role_ids))]
    pick_ids = np.repeat(np.arange(len(starts)), np.diff(starts + [len(features)]))
    order_per_candidate = np.asarray(order_ids)[pick_ids]
    kinds = np.asarray(styles)[role_ids[order_per_candidate]]
    x = np.asarray(features)
    x -= x[np.asarray(starts)[pick_ids]]
    x = np.column_stack([x] + [x[:, varying] * (kinds == k)[:, None] for k in KINDS])

    def loss(w):
        # Negative log likelihood of the unordered team, summing over all
        # admissible paths. Each path's gradient is weighted by its posterior.
        z = x @ w
        peak = np.maximum.reduceat(z, starts)
        prob = np.exp(z - peak[pick_ids])
        denom = np.add.reduceat(prob, starts)
        ll = np.bincount(order_ids, -peak - np.log(denom))
        best = np.maximum.reduceat(ll, role_starts)
        mass = np.exp(ll - best[role_ids])
        total = np.add.reduceat(mass, role_starts)
        posterior = mass / total[role_ids]
        gradient = x.T @ ((prob / denom[pick_ids]) * posterior[order_per_candidate])
        return -(best + np.log(total)).sum() + 0.01 * (w @ w), gradient + 0.02 * w

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-10})
    if not result.success: raise RuntimeError(result.message)
    weights = np.tile(result.x[:len(columns)], (len(KINDS), 1))
    weights[:, varying] += result.x[len(columns):].reshape(len(KINDS), -1)
    return dict(zip(KINDS, np.round(weights, 3).tolist()))


def fit_reviewer(data="data/train"):
    """Fit pairwise logistic weights on approved reviewers against eligible alternatives."""
    pairs = []
    for company in sorted(os.listdir(data)):
        path = f"{data}/{company}"
        if not os.path.isdir(path): continue
        C = load(path, "on")
        for rid, row in rd(f"{path}/truth/job6.json")["rows"].items():
            r, team, chosen = C["R"][rid], row["performers"], row["reviewer"]
            if r["kind"] != "live" or not chosen: continue
            best = reviewer_features(C, chosen, r, team)
            for q in reviewers(C, r, team):
                if q != chosen:
                    pairs.append([a - b for a, b in zip(best, reviewer_features(C, q, r, team))])
    rng = random.Random(0)
    weights = [0.0] * len(pairs[0])
    for epoch in range(15):
        rng.shuffle(pairs)
        step = 0.5 * 0.9 ** epoch
        for diff in pairs:
            grad = 1 / (1 + math.exp(max(-30, min(30, dot(weights, diff)))))
            weights = [w + step * (grad * x - 1e-4 * w) for w, x in zip(weights, diff)]
    return tuple(round(w, 6) for w in weights)


def selection_order(C, r, team, known, w):
    """Replay the greedy pick of an approved team under weights w. The upskilling plan lists its people in the order they were picked, so those people keep that order."""
    chosen, left, later = [], list(team), list(known)
    while left:
        allowed = [q for q in left if q not in later or q == later[0]]
        best = max(allowed, key=lambda q: (dot(w, feats(C, C["P"][q], r, chosen)), q))
        chosen.append(best); left.remove(best)
        if later and best == later[0]: later.pop(0)
    return chosen


def fit(sets=("data/train",), epochs=12, lr=0.5, cap=40000, labels=None):
    """WEIGHTS from truth: each approved pick beats every person still eligible, given the people picked before it."""
    pairs = {k: [] for k in KINDS}
    for s in sets:
        for c in sorted(os.listdir(s)):
            d = f"{s}/{c}"; T = rd(f"{d}/truth/job6.json")["rows"]; kind = rd(f"{d}/truth/prefs.json")["staffing"]
            if labels: reader.load(f"{labels}/{c}.jsonl")
            C = load(d, "on")
            for r in C["R"].values():
                team, pl, t = T[r["rid"]]["performers"], pool(C, r), T[r["rid"]]
                if r["kind"] != "live" or not team or len(pl) <= len(team) or any(q not in pl for q in team): continue
                order = selection_order(C, r, team, [u["person"] for u in t["upskill"]], WEIGHTS[kind[r["dept"]]])
                for i, q in enumerate(order):
                    f0 = feats(C, C["P"][q], r, order[:i])
                    pairs[kind[r["dept"]]] += [[a - b for a, b in zip(f0, feats(C, C["P"][u], r, order[:i]))] for u in pl if u not in order[:i + 1]]
    out, rng = {}, random.Random(0)
    for k, P in pairs.items():
        rng.shuffle(P); P = P[:cap]; w = [0.0] * len(FEATURES); step = lr
        for _ in range(epochs):
            rng.shuffle(P)
            for d in P:
                g = 1 / (1 + math.exp(max(-30, min(30, dot(w, d)))))
                w = [wi + step * (g * di - 1e-4 * wi) for wi, di in zip(w, d)]
            step *= 0.9
        out[k] = tuple(round(v, 1) for v in w)
    return out


# ---------------------------------------------------------------- evaluation

def evaluate(data, arms=("off", "on", "full"), baseline=True):
    import tempfile
    from ctr2.score import job6 as score6
    from baselines import plain_code
    res = {}
    for c in sorted(os.listdir(data)):
        d = f"{data}/{c}"
        if not os.path.isdir(d): continue
        mp, T = rd(f"{d}/truth/map.json"), rd(f"{d}/truth/job6.json")
        with tempfile.TemporaryDirectory() as tmp:
            scored = {}
            for arm in arms: run_job6(d, None, f"{tmp}/{arm.replace('/', '_')}", arm); scored[arm] = score6(T, mp, rd(f"{tmp}/{arm.replace('/', '_')}/job6.jsonl"), [])
            if baseline: plain_code.run(d, f"{tmp}/base"); scored["base"] = score6(T, mp, rd(f"{tmp}/base/job6.jsonl"), [])
        res[c] = scored
    return res


def show(res):
    arms = next(iter(res.values())).keys(); parts = ("team_right_first_time", "overlap", "gates_respected", "flags", "upskill")
    print("company  " + "  ".join(f"{a:>8}" for a in arms))
    for c, s in res.items(): print(f"{c:8} " + "  ".join(f"{s[a][0]:8.1f}" for a in arms))
    print("mean     " + "  ".join(f"{statistics.mean(s[a][0] for s in res.values()):8.1f}" for a in arms))
    for a in arms:
        print(f"parts[{a}]", {p: round(statistics.mean(s[a][1][p] for s in res.values()), 3) for p in parts})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set"); ap.add_argument("--arm", default="all"); ap.add_argument("--fit", action="store_true")
    ap.add_argument("--fit-ranker", metavar="TRAIN_LABEL_DIR")
    ap.add_argument("--fit-reviewer", action="store_true"); ap.add_argument("--labels")
    ap.add_argument("--company"); ap.add_argument("--out"); ap.add_argument("--no-baseline", action="store_true"); a = ap.parse_args()
    if a.fit_ranker: print(json.dumps(fit_ranker(a.fit_ranker)))
    elif a.fit_reviewer: print(json.dumps(fit_reviewer()))
    elif a.fit: print(json.dumps(fit(labels=a.labels)))
    elif a.set: show(evaluate(a.set, ("off", "on", "full", "curve/n1", "curve/n3", "curve/n12") if a.arm == "all" else (a.arm,), not a.no_baseline))
    else: run_job6(a.company, None, a.out, a.arm)
