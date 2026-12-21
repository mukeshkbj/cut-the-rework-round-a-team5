"""Jobs 2 (hotspots) and 7 (transformation plan) for team 5. Stdlib only.

run_job2(company_dir, job1_rows, out_dir, arm, features=None)
run_job7(company_dir, upstream, out_dir, arm)
python -m team5.job27 --set data/dev

Everything that depends on the wording of free text lives in the read_* functions in the READER section,
so a trained reader can replace them one by one. The rest works on what they return.
"""
import argparse, json, math, os, random, re, statistics as st, tempfile
from collections import Counter, defaultdict
from baselines.plain_code import rd, wr, parse as vocab_parse
from ctr2.simulate import simulate, outcome
from team5 import reader

# ---------- constants learned from data/train + data/dev (113 departments, 4 distinct sponsor vectors) ----------
CRITERIA = ["volume", "rework", "complaints", "rekey", "variation", "approval", "amend", "signal"]
PROFILES = [(0.1, 0.15, 0.35, 0.05, 0.05, 0.2, 0.05, 0.05), (0.05, 0.3, 0.15, 0.05, 0.1, 0.05, 0.25, 0.05),
            (0.3, 0.2, 0.05, 0.15, 0.1, 0.1, 0.05, 0.05), (0.1, 0.1, 0.05, 0.15, 0.1, 0.1, 0.05, 0.35)]
PRIOR_W = (0.1375, 0.1875, 0.15, 0.1, 0.0875, 0.1125, 0.1, 0.125)  # mean of the four vectors: ranks best when a department has no history
REPORT_W = (0.1, 0.2, 0.15, 0.15, 0.1, 0.1, 0.15, 0.05)  # what to state then: nearest in L1 to the four vectors (score 0.50, the mean 0.46)
APPETITE_PRIOR = 1          # approved regulated starts per month when the sponsor history is not readable
VOLUME_SCALE = 1.132        # log runs vs true process volume
VOLUME_LEVELS = (40, 120, 300, 800, 2000)  # the only true step volumes in train and dev; each entity logs about 1/entities of them
TOTAL_SCALE = 1.0975        # log runs vs true company volume
BAG_MIN, BAG_MARGIN = 1.0, 1.2  # synonym-bag matcher: minimum score and lead over the runner-up
WAIT_LEVELS = (0, 1, 4, 12, 30, 60)  # observed approval wait hours
AUTO_SHARE_PRIOR = 0.287    # mean automatable share over the train and dev companies
MODE_W = {"automate": 1.07, "augment": 0.343, "humanize": 0.045}
APPROVER_ARMS = ("full", "untrained", "card_off")


def has_approver(arm): return arm in APPROVER_ARMS or arm.startswith(("runs", "curve"))


# ======================= READER: every wording-dependent rule is one of these functions =======================
STOP = set("the a an of to for on in and or at by with from each every this that it is its their then so as be do todo".split())
LAYOUT_SKIP = ("entity", "process")


def read_step_key(text):
    """(action, object) of a step name, log label or note phrase. Either part may be None when the wording is unseen."""
    return reader.pair(str(text))


def read_log_row(row):
    """A log row in any system layout. Field names change per system; the nine fields always follow entity and process in the same order."""
    v = [row[k] for k in row if k not in LAYOUT_SKIP]
    if len(v) < 9: return None
    flag = v[3] in (True, 1, "Y", "y", "yes", "Yes", "true", "True")
    return {"entity": row.get("entity"), "pid": row.get("process"), "label": str(v[0]), "perf": str(v[1]), "appr": v[2], "manual": flag,
            "runs": v[4] or 0, "back": v[5] or 0, "amend": v[6] or 0, "wait": v[7] or 0, "mins": v[8] or 0}


def read_dependency(text, names):
    """(prerequisite_pid, dependent_pid) from a memo, or None. `names` = [(lowercase process name, pid)] longest first."""
    label = reader.note(text)
    if not label.startswith("dep|"): return None
    first = {}
    for pos, pid, n in mentions(text, names): first.setdefault(pid, (pos, pid, n))
    spots = sorted(first.values())
    if len(spots) != 2: return None
    (_, a, _), (_, b, _) = spots
    return (a, b) if label == "dep|a_first" else (b, a)


def read_rule_reserved(text):
    """True when a regulation reserves a step to a person (not a mere 'keep this control' rule)."""
    return reader.rule(text).startswith("reserve|")


def read_instruction_clear(text): return reader.instr(text) == "clear"


def read_instruction_judgement(text): return reader.instr(text) == "judgement"


# ======================= generic helpers =======================
def mentions(text, names):
    """Process names found in text, longest first and never inside a longer name: [(position, pid, name)] by position."""
    t = text.lower(); taken = [False] * len(t); out = []
    for n, pid in names:
        for m in re.finditer(re.escape(n), t):
            if not any(taken[m.start():m.end()]):
                out.append((m.start(), pid, n)); taken[m.start():m.end()] = [True] * len(n)
    return sorted(out)


def tokens(text, skip=()):
    out = set()
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in STOP or w in skip: continue
        for suf in ("ing", "ed", "es", "s", "e"):
            if len(w) > 4 and w.endswith(suf): w = w[:-len(suf)]; break
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiouls": w = w[:-1]
        out.add(w)
    return out


def jaccard(a, b): return len(a & b) / len(a | b) if a | b else 0.0


def maj(vals):
    c = Counter(json.dumps(v, sort_keys=True) for v in vals)
    return json.loads(c.most_common(1)[0][0]) if c else None


def mean(xs): xs = list(xs); return sum(xs) / len(xs) if xs else 0.0


class Co:
    """One company, loaded once. `rows1` are job 1 rows (submission format) for the processes we work on."""

    def __init__(self, path, rows1):
        self.path = path
        g = lambda f, d=None: rd(f"{path}/{f}") if os.path.exists(f"{path}/{f}") else d
        self.C = g("company.json"); self.procs = g("processes.jsonl"); self.chk = {s["src"]: s for s in g("checklists.jsonl", [])}
        self.notes = g("notes.jsonl", []); self.rules = g("rules.jsonl", []); self.reqs = g("requests.jsonl", [])
        self.title = {r["id"]: r["title"].lower() for r in self.C["roles"]}
        self.kind = {p["pid"]: p["kind"] for p in self.procs}; self.dept = {p["pid"]: p["dept"] for p in self.procs}
        self.names = sorted(((p["name"].lower(), p["pid"]) for p in self.procs), key=lambda x: -len(x[0]))
        self.rows1 = {r["src"]: r for r in rows1 if "src" in r and r.get("group") is not None}
        self.group_of = {s: r["group"] for s, r in self.rows1.items()}
        self.members = defaultdict(list)
        for s, gid in self.group_of.items(): self.members[gid].append(s)
        self.gpid = {gid: self.rows1[ss[0]]["process"] for gid, ss in self.members.items()}
        self._attach_logs()

    def _attach_logs(self):
        """Join every log row to a source step of job 1: the real performer and system first, then how well the label reads like the step's synonyms."""
        self.logs = []
        step_name = lambda s: self.chk[s]["name"] if s in self.chk else ""
        by_ep = defaultdict(list)
        for s, r in self.rows1.items():
            if s in self.chk: by_ep[(self.chk[s]["entity"], r["process"])].append(s)
        keys = {s: read_step_key(step_name(s)) for s in self.chk}
        names = {g: set().union(*[tokens(step_name(s)) for s in ss]) for g, ss in self.members.items()}
        df = defaultdict(Counter)
        for g, bag in names.items(): df[self.gpid[g]].update(bag)
        npg = Counter(self.gpid.values())
        def sim(s, lt):
            g = self.group_of[s]; pid = self.gpid[g]; idf = lambda t: math.log(1 + npg[pid] / df[pid][t]) if df[pid][t] else 0.0
            return sum(idf(t) for t in lt & names[g]) / math.sqrt(1 + sum(idf(t) for t in names[g]))
        for sysd in self.C["systems"]:
            fn = f"{self.path}/logs/{sysd['id']}.jsonl"
            for raw in (rd(fn) if os.path.exists(fn) else []):
                x = read_log_row(raw)
                if not x: continue
                cands = by_ep.get((x["entity"], x["pid"]))
                if not cands: continue
                k = read_step_key(x["label"]); lt = tokens(x["label"])
                score = lambda s: (3.0 * (None not in k and keys[s] == k) + jaccard(lt, tokens(step_name(s))) + sim(s, lt) + 1.5 * (self.rows1[s].get("system") == sysd["id"])
                                   + 1.5 * (self.title.get(self.rows1[s].get("owner")) == x["perf"].lower()))
                best = max(cands, key=lambda s: (score(s), s))
                if score(best) < 2.5: continue
                x["src"], x["sys"], x["group"] = best, sysd["id"], self.group_of[best]; self.logs.append(x)

    def process_in(self, text):
        m = mentions(text, self.names); return m[0][1] if m else None

    def locate_note(self, text):
        """Group of the step a note talks about, or None."""
        pid = self.process_in(text)
        if not pid: return None
        gids = [g for g, p in self.gpid.items() if p == pid]
        k = read_step_key(text)
        for _, _, n in mentions(text, self.names): text = re.sub(re.escape(n), " ", text, flags=re.I)
        if None in k: k = read_step_key(text)
        if None not in k:
            hit = [g for g in gids if any(read_step_key(self.chk[s]["name"]) == k for s in self.members[g] if s in self.chk)]
            return hit[0] if hit else self.best_group(pid, tokens(text), 2 * BAG_MIN, 1.1 * BAG_MARGIN)
        return self.best_group(pid, tokens(text))

    def bags(self):
        """Per group, every word its variants use for it (checklist names and log labels): the company's own synonym list for that step."""
        if not hasattr(self, "_bags"):
            self._bags = {g: set().union(*[tokens(self.chk[s]["name"]) for s in ss if s in self.chk] or [set()]) for g, ss in self.members.items()}
            for x in self.logs: self._bags[x["group"]] |= tokens(x["label"])
            self._df = defaultdict(Counter)
            for g, bag in self._bags.items(): self._df[self.gpid[g]].update(bag)
        return self._bags

    def best_group(self, pid, tt, lo=None, lead=None):
        """The group of process pid whose synonym bag overlaps the phrase most, weighted by how rare each word is among that process's steps."""
        bags = self.bags(); gids = [g for g, p in self.gpid.items() if p == pid]; df = self._df[pid]
        idf = lambda t: math.log(1 + len(gids) / df[t]) if df[t] else 0.0
        sc = sorted(((sum(idf(t) for t in tt & bags[g]) / math.sqrt(1 + sum(idf(t) for t in bags[g])), g) for g in gids), reverse=True)
        return sc[0][1] if sc and sc[0][0] >= (lo or BAG_MIN) and (len(sc) == 1 or sc[0][0] > (lead or BAG_MARGIN) * sc[1][0]) else None


# ======================= Job 2 =======================
def volume_level(co, runs, rows):
    """True volume of a step from its log rows: the level nearest to the mean runs per row scaled up to all entities."""
    return min(VOLUME_LEVELS, key=lambda v: abs(math.log(v / max(1.0, VOLUME_SCALE * len(co.C["entities"]) * runs / max(1, rows)))))


def rate_percent(rows, field):
    """Estimate a whole percentage from counts truncated separately in each log row."""
    # count <= runs * percent / 100 < count + 1. Intersect integer bounds,
    # including zero counts, which constrain small rates on high-volume rows.
    lo = max((100 * r[field] + r["runs"] - 1) // r["runs"] for r in rows)
    hi = min((100 * (r[field] + 1) - 1) // r["runs"] for r in rows)
    if lo <= hi: return round((lo + hi) / 2)
    # A noisy group can mix steps with different rates.
    return round(100 * sum(r[field] for r in rows) / sum(r["runs"] for r in rows))


def group_features(co):
    """Eight raw criteria per step. Volume and rates use central estimates when logs are absent."""
    logs = defaultdict(list)
    for x in co.logs:
        if x["runs"] > 0: logs[x["group"]].append(x)
    cnt = {"complaint": Counter(), "checkin": Counter()}
    for n in co.notes:
        if n["kind"] in cnt:
            g = co.locate_note(n["text"])
            if g: cnt[n["kind"]][g] += 1
    F = {}
    for g, members in co.members.items():
        rows = logs[g]
        ways = sum(len({co.rows1[s].get(k) for s in members}) for k in ("system", "owner"))
        F[g] = dict(volume=volume_level(co, sum(r["runs"] for r in rows), len(rows)) if rows else 300,
                    rework=rate_percent(rows, "back") if rows else 15, complaints=cnt["complaint"][g],
                    rekey=mean("rekey" in co.rows1[s]["tags"] for s in members), variation=ways / len(members),
                    approval=max((r["wait"] for r in rows), default=0),
                    amend=rate_percent(rows, "amend") if rows else 20, signal=cnt["checkin"][g])
    return F


def scaled_features(f):
    """Fixed scales keep the eight sponsor weights comparable across history and live work."""
    wait = min(WAIT_LEVELS, key=lambda h: abs(h - f["approval"]))
    return [VOLUME_LEVELS.index(f["volume"]) / (len(VOLUME_LEVELS) - 1),
            (min(30, max(1, f["rework"])) - 1) / 29, min(3, f["complaints"]) / 3,
            f["rekey"], f["variation"], WAIT_LEVELS.index(wait) / (len(WAIT_LEVELS) - 1),
            (min(40, max(1, f["amend"])) - 1) / 39, min(3, f["signal"]) / 3]


def hist_rows(path, f):
    p = f"{path}/context/approver/approved_job{f}.jsonl"; return rd(p) if os.path.exists(p) else []


def learn_profiles(path, co_all, R_all):
    """Per department: the sponsor vector (one of the four known) that best reproduces last year's approved ranking."""
    score = {r["src"]: r["score"] for r in hist_rows(path, 2)}; out = {}
    gscore = defaultdict(list)
    for s, v in score.items():
        g = co_all.group_of.get(s)
        if g: gscore[g].append(v)
    for d in {p["dept"] for p in co_all.procs}:
        gs = [g for g in gscore if co_all.kind[co_all.gpid[g]] == "history" and co_all.dept[co_all.gpid[g]] == d]
        if len(gs) < 4: continue
        y = [mean(gscore[g]) for g in gs]
        out[d] = min(PROFILES, key=lambda w: sum((sum(a * b for a, b in zip(w, R_all[g])) - t) ** 2 for g, t in zip(gs, y)))
    return out


def reserved_groups(co):
    """Groups of steps that a regulation reserves to a person."""
    return {g for r in co.rules if r["source"] == "regulation" and read_rule_reserved(r["text"]) for g in [co.locate_note(r["text"])] if g}


def estimate_modes(co, rows3):
    """p(automate) per source step: the given job 3 when there is one, else the learned rule (clear instruction, typed in a system, not reserved: 88%)."""
    manual = {x["src"] for x in co.logs if x["manual"]}; reserved = reserved_groups(co); p = {}
    for s in co.rows1:
        if s in rows3: p[s] = float(rows3[s].get("keep", True) and rows3[s].get("mode") == "automate")
        else: p[s] = 0.88 * (read_instruction_clear(co.chk[s]["instruction"] if s in co.chk else "") and s not in manual and co.group_of[s] not in reserved)
    return p


def reader_blind(co):
    """True when the instruction readers recognise fewer than half of the instructions: the wording is new, so the learned rule cannot be trusted."""
    ins = [co.chk[s]["instruction"] for s in co.rows1 if s in co.chk]
    return mean(read_instruction_clear(i) or read_instruction_judgement(i) for i in ins) < .5


def run_job2(company_dir, job1_rows, out_dir, arm="full", features=None):
    features = features or {}
    live_rows = [r for r in job1_rows if r.get("process") in {p["pid"] for p in rd(f"{company_dir}/processes.jsonl") if p["kind"] == "live"}]
    approver = has_approver(arm) and os.path.exists(f"{company_dir}/context/approver/approved_job1.jsonl")
    allrows = live_rows + (hist_rows(company_dir, 1) if approver else [])
    co = Co(company_dir, allrows); R = {g: scaled_features(f) for g, f in group_features(co).items()}
    prof = learn_profiles(company_dir, co, R) if approver else {}
    live = [g for g in co.members if co.kind[co.gpid[g]] == "live"]
    gscore = {g: sum(a * b for a, b in zip(prof.get(co.dept[co.gpid[g]]) or PRIOR_W, R[g])) for g in live}
    wr(f"{out_dir}/job2.jsonl", [{"src": s, "score": round(gscore[co.group_of[s]], 5)} for s in co.rows1 if co.group_of[s] in gscore])
    pa = estimate_modes(co, features.get("job3") or {}); blind = reader_blind(co) and not features.get("job3"); tm = defaultdict(float); ta = defaultdict(float); lg = defaultdict(list)
    for x in co.logs: lg[x["group"]].append(x)
    time = {g: volume_level(co, sum(x["runs"] for x in v), len(v)) * mean(x["mins"] for x in v) for g, v in lg.items()}  # one step, one weight: volume times minutes
    fill = st.median(time.values()) if time else 1.0
    for g, ss in co.members.items():
        tm[co.gpid[g]] += time.get(g, fill); ta[co.gpid[g]] += time.get(g, fill) * mean(pa[s] for s in ss)
    pids = [p["pid"] for p in co.procs if p["kind"] == "live"]
    weights = {d["id"]: [round(x, 4) for x in (prof.get(d["id"]) or REPORT_W)] for d in co.C["depts"]}
    wr(f"{out_dir}/job2_meta.json", {"weights": weights, "automatable": {p: round(ta[p] / tm[p], 4) if tm[p] and not blind else AUTO_SHARE_PRIOR for p in pids}})
    return gscore


# ======================= Job 7 =======================
def sponsor_appetite(path, arm):
    p = f"{path}/context/approver/sponsor_history.jsonl"
    if has_approver(arm) and os.path.exists(p):
        ok = [x["regulated_processes_started_in_one_month"] for x in rd(p) if x["verdict"] == "approve"]
        if ok: return max(ok)
    return APPETITE_PRIOR


def staffing_risk(staff, request, team):
    """Can a near-tied performer cause an escalation on a certified request?"""
    from team5 import job6
    if request["evidence"] != "certified" or not team: return False
    rid = request["rid"]
    weights = job6.blend(job6.posterior(staff, request["dept"]))
    pool = [p for p in job6.pool(staff, request) if p not in team]
    for incumbent in team:
        rest = [p for p in team if p != incumbent]
        def merit(p):
            return job6.dot(weights, job6.feats(staff, staff["P"][p], request, rest))
        # One logit in the Job 6 pairwise fit still gives the alternate
        # a substantial chance of selection. Test the resulting team.
        cutoff = merit(incumbent) - 1.0
        for alternate in pool:
            if merit(alternate) < cutoff: continue
            if (alternate, rid) in staff["waive"]: return True
            if request["need_reviewer"] and not job6.reviewers(staff, request, rest + [alternate]):
                return True
    return False


def uncertain_steps(co, keep, arm):
    """Allow capacity for steps whose removal depends on conflicting or missing evidence."""
    from team5.job345 import FORWARD
    history = {r["src"]: r for r in hist_rows(co.path, 3)} if has_approver(arm) else {}
    mixed, forwards = set(), set()
    approved_drop = False
    for g, sources in co.members.items():
        rekeys = sum("rekey" in co.rows1[s]["tags"] for s in sources)
        if rekeys:
            # A minority of variants need retyping. The original step may survive.
            if 2 * rekeys < len(sources) and not keep[g][0]: mixed.add(g)
            continue
        if not any(s in co.chk and read_step_key(co.chk[s]["name"]) in FORWARD for s in sources):
            continue
        if any(s in history and not history[s]["keep"] for s in sources):
            approved_drop = True
        if not keep[g][0]: forwards.add(g)
    return mixed if approved_drop else mixed | forwards


def build_P(co, up, *, delivery_arm=None):
    """Build nominal inputs, or projected delivery constraints for a specified arm."""
    rows3 = {r["src"]: r for r in up.get("job3", [])}; live = [p["pid"] for p in co.procs if p["kind"] == "live"]
    keep = {}
    for g, ss in co.members.items():
        rs = [rows3[s] for s in ss if s in rows3]
        keep[g] = (maj([bool(r.get("keep")) for r in rs]) if rs else True, maj([r.get("mode") for r in rs]) if rs else "augment")
    time, runs = defaultdict(float), defaultdict(float)
    for x in co.logs: time[x["group"]] += x["runs"] * x["mins"] / 60; runs[x["group"]] += x["runs"]
    reserved, unmatched, extra = set(), Counter(), set()
    for r in co.rules:
        if r["source"] != "regulation" or not read_rule_reserved(r["text"]): continue
        group = co.locate_note(r["text"])
        if group is not None:
            reserved.add(group)
        elif delivery_arm is not None:
            # A reservation can identify a process even if the reader missed
            # the exact step. Count that obligation only at process level.
            unmatched[co.process_in(r["text"])] += 1
    esc = Counter(q["dept"] for q in co.reqs if q["kind"] == "live" for r in up.get("job6", []) if r["rid"] == q["rid"] and r.get("escalate"))
    if delivery_arm is not None:
        # Earlier jobs supplied by the organizer are already approved.
        if 3 in co.C["score_jobs"]:
            extra = uncertain_steps(co, keep, delivery_arm)
        if 6 in co.C["score_jobs"]:
            from team5 import job6
            staff = job6.load(co.path, delivery_arm)
            for row in up.get("job6", []):
                r = staff["R"][row["rid"]]
                if r["kind"] == "live" and not esc[r["dept"]] and staffing_risk(staff, r, row["performers"]):
                    esc[r["dept"]] = 1
    deps = defaultdict(set)
    for n in co.notes:
        if n["kind"] == "memo":
            d = read_dependency(n["text"], co.names)
            if d and co.kind.get(d[0]) == "live" and co.kind.get(d[1]) == "live": deps[d[1]].add(d[0])
    P = {}
    for pid in live:
        gs = [g for g in co.members if co.gpid[g] == pid and keep[g][0]]
        if not gs: continue
        # Contingency work consumes capacity but earns no extra projected savings.
        workload = gs + [g for g in extra if co.gpid[g] == pid]
        n = len(workload); effort = (n + 3) // 4; e = esc[co.dept[pid]]
        P[pid] = {"value": sum(time[g] * MODE_W.get(keep[g][1], 0.3) for g in gs), "effort": effort, "deps": sorted(deps[pid] & set(live)),
                  "regulated": (sum(g in reserved for g in workload) + unmatched[pid]) * 5 >= n, "earliest": 1 + (0 if e == 0 else 1 if e <= 2 else 2),
                  "volume": int(VOLUME_SCALE * sum(runs[g] for g in gs))}
    for pid, p in P.items(): p["deps"] = [d for d in p["deps"] if d in P and d != pid]
    return P


def decode(P, order, cap, ap):
    """Priority order -> waves, starting each process in the first month it can run without slipping."""
    waves, done, todo = {}, {}, list(order)
    for m in range(1, 13):
        c, regs, left = cap, 0, []
        for pid in todo:
            x = P[pid]
            if m >= x["earliest"] and all(done.get(d, 99) < m for d in x["deps"]) and (x["effort"] <= c or c == cap) and not (x["regulated"] and regs >= ap):
                done[pid] = m + (1 if x["effort"] > 3 else 0); c -= min(c, x["effort"]); regs += x["regulated"]; waves.setdefault(str(m), []).append(pid)
            else: left.append(pid)
        todo = left
    return waves


def pilot_choice(P, waves):
    if not waves: return None
    med = st.median([x["effort"] for x in P.values()]); first = waves[min(waves, key=int)]
    ok = [p for p in first if not P[p]["deps"] and not P[p]["regulated"] and P[p]["effort"] <= med]
    return max(ok, key=lambda p: (P[p]["value"], p)) if ok else None


def search(P, cap, ap, seed=7, iters=6000):
    rnd = random.Random(seed); ids = sorted(P)

    def fit(order):
        w = decode(P, order, cap, ap); v = simulate(P, {"waves": w}, cap, ap)["value"]
        return v - (0 if pilot_choice(P, w) else 0.2 * (sum(x["value"] for x in P.values()) or 1)), w
    cur = sorted(ids, key=lambda p: -(P[p]["value"] / P[p]["effort"])); best, bw = fit(cur); curf = best
    for it in range(iters):
        o = cur[:]; i = rnd.randrange(len(o))
        if rnd.random() < .5: j = rnd.randrange(len(o)); o[i], o[j] = o[j], o[i]
        else: o.insert(rnd.randrange(len(o)), o.pop(i))
        f, w = fit(o)
        if f >= curf or rnd.random() < math.exp((f - curf) / (0.002 * (best or 1) * (1 - it / iters) + 1e-9)):
            cur, curf = o, f
            if f > best: best, bw = f, w
    return bw


def forecast_waves(nominal, delivery, cap, ap):
    """Replay the intended waves under delivery constraints, then try to avoid projected slips."""
    if not nominal: return {}, simulate({}, {}, cap, ap)
    waves = search(nominal, cap, ap)
    sim = simulate(delivery, {"waves": waves}, cap, ap)
    if sim["slips"] or not pilot_choice(delivery, waves):
        revised = search(delivery, cap, ap) if delivery != nominal else waves
        if not pilot_choice(delivery, revised):
            # A large process can crowd the only feasible pilot out of wave one.
            # Move an eligible pilot first and repack the remaining priorities.
            order = [p for ps in revised.values() for p in ps]
            order.extend(sorted(set(delivery) - set(order)))
            first = min(revised, key=int, default="1")
            ready = [p for p in order if delivery[p]["earliest"] <= int(first)]
            pilot = pilot_choice(delivery, {first: ready})
            if pilot:
                revised = decode(delivery, [pilot] + [p for p in order if p != pilot], cap, ap)
        replay = simulate(delivery, {"waves": revised}, cap, ap)
        if pilot_choice(delivery, revised) and replay["slips"] <= sim["slips"]:
            waves, sim = revised, replay
    return waves, sim


def run_job7(company_dir, upstream, out_dir, arm="full"):
    g = lambda n: upstream.get(n) if n in upstream else upstream.get(str(n)) or []
    co = Co(company_dir, g(1)); up = {"job3": g(3), "job6": g(6)}
    P = build_P(co, up); cap = co.C["capacity_per_month"]; ap = sponsor_appetite(company_dir, arm)
    delivery = build_P(co, up, delivery_arm=arm)
    waves, sim = forecast_waves(P, delivery, cap, ap)
    K = {"support": co.C["support_staff"], "front": co.C["front_line"], "base_rework": co.C["current_rework_rate"],
         "total_volume": TOTAL_SCALE * total_runs(co)}
    plan = {"pilot": pilot_choice(delivery, waves), "waves": waves, "forecast": outcome(sim, K)}
    wr(f"{out_dir}/job7.json", plan)
    return plan


def total_runs(co):
    n = 0
    for s in co.C["systems"]:
        fn = f"{co.path}/logs/{s['id']}.jsonl"
        for raw in (rd(fn) if os.path.exists(fn) else []):
            x = read_log_row(raw); n += x["runs"] if x else 0
    return n


# ======================= evaluation on data with answers =======================
def approved_upstream(co_dir):
    """The approved earlier jobs as submission rows (truth + map.json), live processes only. Same shape as given/ in hidden job-alone companies."""
    mp = rd(f"{co_dir}/truth/map.json"); T1, T3, T6 = (rd(f"{co_dir}/truth/job{j}.json") for j in (1, 3, 6))
    live = {p["pid"] for p in rd(f"{co_dir}/processes.jsonl") if p["kind"] == "live"}; exc = set(T3["exceptions"])
    j1 = [{"src": s, "process": v["pid"], "group": v["group"], "owner": v["owner"], "reviewer": v["reviewer"], "system": v["system"], "tags": v["tags"]}
          for s, v in T1.items() if v["real"] and v["pid"] in live]
    j3 = [{"src": s, "keep": T3["rows"][c]["keep"], "mode": T3["rows"][c]["mode"], "exception": s in exc} for s, c in mp["src"].items()
          if c and c in T3["rows"] and mp["cid"][c]["pid"] in live]
    reqs = {q["rid"]: q for q in rd(f"{co_dir}/requests.jsonl")}
    j6 = [{"rid": r, **v} for r, v in T6["rows"].items() if reqs[r]["kind"] == "live"]
    return {1: j1, 3: j3, 6: j6}


def evaluate(data, arm="full", baseline=True, verbose=True):
    from ctr2.score import job2 as score2, job7 as score7
    from baselines import plain_code
    res = []
    for c in sorted(os.listdir(data)):
        co_dir = f"{data}/{c}"
        if not os.path.isdir(co_dir): continue
        mp = rd(f"{co_dir}/truth/map.json"); T2 = rd(f"{co_dir}/truth/job2.json"); T7 = rd(f"{co_dir}/truth/job7.json"); up = approved_upstream(co_dir)
        with tempfile.TemporaryDirectory() as tmp:
            run_job2(co_dir, up[1], f"{tmp}/me", arm, {"job3": {r["src"]: r for r in up[3]}}); run_job7(co_dir, up, f"{tmp}/me", arm)
            row = {"company": c}
            for tag, d in (("me", f"{tmp}/me"), ("base", f"{tmp}/base")):
                if tag == "base":
                    if not baseline: continue
                    plain_code.run(co_dir, d)
                s2, p2 = score2(T2, mp, rd(f"{d}/job2.jsonl"), rd(f"{d}/job2_meta.json"), [])
                s7, p7 = score7(T7, rd(f"{d}/job7.json"), None)
                row[tag] = {"j2": round(s2, 2), "j7": round(s7, 2), "p2": {k: round(v, 3) for k, v in p2.items()},
                            "p7": {k: round(v, 3) if isinstance(v, float) else v for k, v in p7.items() if k in ("value_vs_best_known", "sponsor_checks_passed", "forecast")}}
        res.append(row)
        if verbose: print(c, json.dumps(row), flush=True)
    return res


def summary(res):
    out = {}
    for tag in ("me", "base"):
        rs = [r[tag] for r in res if tag in r]
        if rs: out[tag] = {j: round(mean(r[j] for r in rs), 2) for j in ("j2", "j7")}; out[tag].update({f"p2.{k}": round(mean(r["p2"][k] for r in rs), 3) for k in rs[0]["p2"]}); out[tag].update({f"p7.{k}": round(mean(r["p7"][k] for r in rs), 3) for k in rs[0]["p7"]})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set"); ap.add_argument("--arm", default="full"); ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--company"); ap.add_argument("--out"); ap.add_argument("--job", type=int)
    a = ap.parse_args()
    if a.set:
        res = evaluate(a.set, a.arm, not a.no_baseline)
        print(json.dumps(summary(res), indent=1))
    else:
        co = a.company; g = f"{co}/given"; up = {int(f[3]): rd(f"{g}/{f}") for f in os.listdir(g) if f.startswith("job") and f.endswith(".jsonl")}
        if a.job == 2: run_job2(co, up[1], a.out, a.arm)
        else: run_job7(co, up, a.out, a.arm)
