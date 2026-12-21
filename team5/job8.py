"""Job 8, the continuous context manager. Stdlib inference, no model calls.

    run_job8(company_dir, base, out_dir, arm="full")
    python -m team5.job8 --set data/dev [--arm full]
    python -m team5.job8 --fit-ranker out/labels/v2    (offline, requires numpy and scipy)

`base` maps "3".."6" (and optionally "1") to submission-format rows. Job 1 rows give the step groups, systems and owners.
Without them, groups come from the checklist names and system swaps are skipped.
All event wording lives in read_event(). Everything else works on its closed labels, ids and numbers.
"""
from team5 import job6, reader
import argparse, collections, itertools, json, math, os, re, shutil, statistics

BAD_RATE = 0.12   # a replacement agent must stay at or under this error rate in its log
FAIL_RATE = 0.25  # an agent_log record at or over this rate is a failing agent
SENSITIVE = ("financial", "client_identity")


def rd(path, default=None):
    if not os.path.exists(path): return default
    with open(path) as f: return json.load(f) if path.endswith(".json") else [json.loads(x) for x in f if x.strip()]


def wr(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)


# ---------------------------------------------------------------- the only place that reads event words

def event_rows(company_dir, month, arm):
    """Keep original 1-based event positions for drafts, hiding newcomer profiles in off."""
    records = rd(f"{company_dir}/events/m{month}.jsonl", [])
    return {i: r for i, r in enumerate(records, 1)
            if arm != "off" or r.get("type") != "person_context"}


def read_event(rec, co):
    """One record (an event or a note) to a closed label. `co` is the company lookup from load_company().
    Wording-dependent parts are marked WORDING. Structural cues (record type, ids, numbers, names) carry the rest."""
    t, text = rec.get("type"), rec.get("text", "")
    low = text.lower()
    if t == "agent_log":  # structural: a failing agent has a huge error rate over many runs
        if rec["runs"] and rec["errors"] / rec["runs"] >= FAIL_RATE: return {"kind": "agent_fail", "aid": rec["aid"], "family": rec["family"], "runs": rec["runs"], "errors": rec["errors"]}
        return {"kind": "agent_stat", "aid": rec["aid"], "family": rec["family"], "runs": rec["runs"], "errors": rec["errors"]}
    if t == "agent_update": return {"kind": "agent_gain", "aid": rec["aid"], "system": rec.get("adds_system")}
    if t == "person": return {"kind": "newcomer", "person": rec}
    if t == "person_context": return {"kind": "newcomer_context", "context": rec}
    person = next((pid for n, pid in co["names"] if n in text), None)
    month = re.search(r"month\s+(\d+)", low)
    if t == "hr":
        if "clearance" in low: return {"kind": "clear", "person": person}  # WORDING: "clearance"
        if person and month: return {"kind": "leave", "person": person, "month": int(month.group(1))}  # every hr leaver line names a month
        return {"kind": "none"}
    rid = re.search(r"\bRQ\d+\b", text)
    nums = [int(x) for x in re.findall(r"\b(\d+)\b", re.sub(r"\bRQ\d+\b|\bS\d+\b|\bE\d+\b", "", text))]
    dept = next((d for n, d in co["depts"] if n in text), None)
    if t == "rule":
        if rec.get("source") == "policy":  # WORDING: a written reviewer policy names a family and a reviewer role
            fam = next((f for f in co["families"] if f.replace("_", " ") in low), None)
            role = next((r for n, r in co["roles"] if n in text), None)
            if fam and role and not re.search(r"\d+[- ]hour|hours", low): return {"kind": "policy", "family": fam, "role": role}
            return {"kind": "none"}
        if rec.get("source") == "regulation":
            label = reader.rule(text).split("|", 1)[0]
            if label in ("reserve", "control"):
                pid = next((p for n, p in co["procs"] if n in text), None)
                if pid: return {"kind": label, "pid": pid, "step": reader.pair(text)}
        return {"kind": "none"}
    if rec.get("kind") == "checkin" and rec.get("author"):
        kind, _, val = reader.note(text).partition("|")
        if kind == "capacity" and val.isdigit(): return {"kind": "capacity", "person": rec["author"], "real": int(val)}
        if kind == "refusal" and val in co["families"]: return {"kind": "refusal", "person": rec["author"], "family": val}
    if t == "note":
        sids = re.findall(r"\bS\d+\b", text)
        if rid and rec.get("kind") == "manager" and rid.group() in co.get("reqs", {}):
            old = co["reqs"][rid.group()]["n"]
            # An explicit old/new headcount pair can have unrelated numbers on either side.
            if old in nums and old + 1 in nums:
                return {"kind": "surge", "rid": rid.group(), "n": old + 1}
        if sids:
            old = next((s for n, s in co["systems"] if n in text and s not in sids), None)
            if old: return {"kind": "system", "old": old, "new": sids[-1]}
        if re.search(r"folded|merged into|absorbed", low):  # WORDING: role fold
            hits = sorted(((text.find(n), r) for n, r in co["roles"] if n in text), key=lambda x: x[0])
            ids = []
            for _, r in hits:
                if r not in ids: ids.append(r)
            if len(ids) >= 2: return {"kind": "fold", "old": ids[0], "new": ids[1]}
        if dept and person and re.search(r"staffing|sign-off", low) and re.search(r"approv|sign", low):  # WORDING: new staffing approver
            low = next((text.replace(n, "").lower() for n, d in co["depts"] if d == dept), low)
            style = next((k for k, pat in (("tech", r"certif|proof of skill|evidence|technology"), ("wfm", r"workforce|capacity|hours"),
                                           ("hr", r"people team|growth|development|develop"), ("pm", r"project manager|style|way of working")) if re.search(pat, low)), None)
            return {"kind": "approver", "dept": dept, "style": style, "person": person}
        if re.search(r"joins the group|entity E\d", text): return {"kind": "merger"}  # WORDING; people arrive as person records
        return {"kind": "none"}
    return {"kind": "none"}


# ---------------------------------------------------------------- company lookups

def load_company(cdir, arm):
    co = rd(f"{cdir}/company.json"); procs = rd(f"{cdir}/processes.jsonl", [])
    C = {"dir": cdir, "co": co, "procs_rows": procs, "kind": {p["pid"]: p["kind"] for p in procs}, "chk": rd(f"{cdir}/checklists.jsonl", []),
         "people": {p["id"]: dict(p) for p in rd(f"{cdir}/people.jsonl", [])}, "agents": {a["aid"]: a for a in rd(f"{cdir}/agents.jsonl", [])},
         "reqs": {r["rid"]: r for r in rd(f"{cdir}/requests.jsonl", [])}, "items": rd(f"{cdir}/context_items.jsonl", []), "parse": reader.pair}
    C["alog"] = {(a["aid"], a["family"]): [a["runs"], a["errors"]] for a in rd(f"{cdir}/agent_logs.jsonl", [])}
    C["names"] = sorted(((p["name"], pid) for pid, p in C["people"].items()), key=lambda x: -len(x[0]))
    C["procs"] = sorted(((p["name"], p["pid"]) for p in procs), key=lambda x: -len(x[0]))
    C["depts"] = sorted(((d["name"], d["id"]) for d in co["depts"]), key=lambda x: -len(x[0]))
    C["roles"] = sorted(((r["title"], r["id"]) for r in co["roles"] if r["dept"]), key=lambda x: -len(x[0]))
    C["title"] = {r["id"]: r["title"] for r in co["roles"]}; C["families"] = co["families"]; C["role_ids"] = {r["id"] for r in co["roles"]}
    C["systems"] = [(s["name"], s["id"]) for s in co["systems"]]
    C["policy"] = {}
    for r in rd(f"{cdir}/rules.jsonl", []):
        e = read_event({"type": "rule", **r}, C)
        if e["kind"] == "policy": C["policy"][(e["role"].split("-")[0], e["family"])] = e["role"]
    C["human"] = {}; C["pres"] = []
    if arm in ("on", "full"):
        C["human"] = {r["id"]: r for r in rd(f"{cdir}/context/human/people_context.jsonl", [])}
        C["pres"] = rd(f"{cdir}/context/human/presentation_items.jsonl", [])
    return C


# ---------------------------------------------------------------- staffing (Job 6) helpers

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
    features = dict(zip(job6.FEATURES, job6.feats(staff, p, r, team)))
    years = p["years_in_dept"].get(r["dept"], 0)
    hours = staff["hours"].get(pid, p["free_hours"])
    return tuple(features[k] for k in RANK_FEATURES) + (
        min(years / 5, 1), min(hours / (1.5 * r["hours"]), 1), float(hours >= r["hours"]))


def choices(staff, r, row):
    """Each role has alternative pick orders. At each pick, put the chosen candidate first."""
    team = row["performers"]
    up = [x["person"] for x in row.get("upskill", [])]
    for review in (False, True):
        chosen = [row.get("reviewer")] if review else team
        if not chosen or not chosen[0]: continue
        pool = job6.reviewers(staff, r, team) if review else job6.pool(staff, r)
        if len(pool) < 2 or not set(chosen).issubset(pool): continue
        orders = []
        # Only upskill preserves selection order. Never assume the sorted
        # submission order is the order in which teammates were selected.
        if len(chosen) > 5: continue  # bound factorial work on atypically large teams
        for order in itertools.permutations(chosen):
            if not review and [q for q in order if q in up] != up: continue
            picks = []
            for i, pid in enumerate(order):
                rest = team if review else order[:i]
                candidates = [pid] + [q for q in pool if q != pid and q not in rest]
                if len(candidates) > 1:
                    picks.append([rank_features(staff, q, r, rest) for q in candidates])
            orders.append(picks)
        if orders: yield orders


def infer_styles(staff):
    """Estimate department preferences before departures, demand changes and arrivals."""
    scores = collections.defaultdict(lambda: dict.fromkeys(job6.KINDS, 0.0))
    for row in staff["evidence"]:
        r = staff["R"].get(row["rid"])
        if not r: continue
        ll = scores[r["dept"]]
        for orders in choices(staff, r, row):
            for kind, weights in RANK_WEIGHTS.items():
                probability = 0.0
                for picks in orders:
                    p = 1.0
                    for cand in picks:
                        utilities = [job6.dot(weights, x) for x in cand]
                        p /= sum(math.exp(v - utilities[0]) for v in utilities)
                    probability += p
                ll[kind] += math.log(probability + 0.002)  # tolerate occasional noisy approvals
        if "consult" in row and len(row["performers"]) + bool(row.get("reviewer")) >= 2:
            # Consultation strongly suggests HR. Its absence is weaker evidence.
            ll["hr"] += 5.0 if row["consult"] else math.log(1 - job6.P_CONSULT[True])
    for dept, ll in scores.items():
        peak = max(ll.values())
        prob = {k: math.exp(v - peak) for k, v in ll.items()}
        total = sum(prob.values())
        staff["post"][dept] = {k: v / total for k, v in prob.items()}


class Staffing:
    def __init__(self, C, base6, arm, approved):
        self.C = C
        self.staff = job6.load(C["dir"], arm)
        self.staff["hum"] = C["human"]
        self.staff["R"] = C["reqs"]
        self.gone = set()
        self.approved = approved
        # Job-alone teams carry evidence about the local approver. Never use
        # the chain solver's own predictions as supervision.
        if approved:
            self.staff["evidence"].extend(r for r in base6 if C["reqs"][r["rid"]]["kind"] == "live")
        infer_styles(self.staff)

    def refill(self, prior, fresh, reset):
        """Rebuild a touched request with Job 6 gates, current people and current demand."""
        rid = prior["rid"]
        r = self.C["reqs"][rid]
        post = job6.posterior(self.staff, r["dept"])
        weights = tuple(sum(post[k] * w[i] for k, w in RANK_WEIGHTS.items())
                        for i in range(len(RANK_FEATURES) + 3))

        def merit(pid):
            return job6.dot(weights, rank_features(self.staff, pid, r, team))

        team = []
        pool = job6.pool(self.staff, r)
        eligible = set(pool)
        while pool and len(team) < r["n"]:
            pick = max(pool, key=merit)
            team.append(pick)
            pool.remove(pick)

        # A reviewer loss alone need not displace approved performers. A
        # newcomer can still win either job, subject to the normal gates.
        retain = self.approved and not reset
        old = prior["performers"] if retain else []
        if retain and len(old) == r["n"] and not fresh.intersection(team) and eligible.issuperset(old):
            team, upskill = old, prior["upskill"]
        else:
            upskill = job6.upskill(self.staff, r, team)
        reviewer = None
        if r["need_reviewer"]:
            candidates = job6.reviewers(self.staff, r, team)
            if retain and prior["reviewer"] in candidates:
                candidates = [q for q in candidates if q in fresh or q == prior["reviewer"]]
            reviewer = max(candidates, default=None, key=merit)
        escalate = (len(team) < r["n"] or (r["need_reviewer"] and not reviewer)
                    or any((q, rid) in self.staff["waive"] for q in team))
        return {"rid": rid, "performers": sorted(team), "reviewer": reviewer, "upskill": upskill,
                "escalate": escalate, "consult": post["hr"] > 0.5 and len(team) + bool(reviewer) >= 2}

    def change_approver(self, dept, style):
        if style in job6.KINDS:
            self.staff["post"][dept] = {k: float(k == style) for k in job6.KINDS}


# ---------------------------------------------------------------- the engine

def run_job8(company_dir, base, out_dir, arm="full", *, approved_upstream=None):
    C = load_company(company_dir, arm); out = f"{out_dir}/job8"
    shutil.rmtree(out, ignore_errors=True)
    live = lambda src: C["kind"].get(pid_of.get(src) or src.split("-")[0]) == "live"
    S = {j: {r["src"]: dict(r) for r in base.get(j) or []} for j in "1345"}
    # step groups: job1 groups when given, else checklist canon
    grp = {r["src"]: r.get("group") for r in S["1"].values()}
    if not grp:
        for c in C["chk"]:
            a, o = C["parse"](c["name"]); grp[c["src"]] = f"{c['pid']}|{a}|{o}" if a and o else c["src"]
    members = collections.defaultdict(list)
    for s, g in grp.items(): members[g].append(s)
    sysof = {g: (collections.Counter(S["1"][s]["system"] for s in m if s in S["1"] and S["1"][s].get("system")).most_common(1) or [(None,)])[0][0] for g, m in members.items()}
    owner = {g: (collections.Counter(S["1"][s]["owner"] for s in m if s in S["1"]).most_common(1) or [(None,)])[0][0] for g, m in members.items()}
    pid_of = {s: (S["1"].get(s) or {}).get("process") or s.split("-")[0] for s in grp}
    gcanon = collections.defaultdict(collections.Counter)
    for c in C["chk"]:
        a, o = C["parse"](c["name"])
        if a and o and c["src"] in grp: gcanon[grp[c["src"]]][(a, o)] += 1
    for n in rd(f"{company_dir}/notes.jsonl", []):
        if n["nid"] in grp:
            a, o = C["parse"](n["text"])
            if a and o: gcanon[grp[n["nid"]]][(a, o)] += 1
    if approved_upstream is None:
        approved_upstream = 6 not in C["co"].get("score_jobs", [6])
    st = Staffing(C, base.get("6") or [], arm, approved_upstream)
    alog = dict(C["alog"]); cur = {j: {k: dict(v) for k, v in S[j].items()} for j in "345"}; cur["6"] = {r["rid"]: dict(r) for r in base.get("6") or []}
    skill_of = lambda g: next((cur["4"][s]["skill"] for s in members[g] if s in cur["4"]), None)
    g_rows = lambda g, j: [s for s in members[g] if s in cur[j]]
    emitted = {j: {} for j in "3456"}

    def find_step(pid, step):
        a, o = step
        gs = [g for g in members if g and pid_of.get(members[g][0]) == pid and live(members[g][0])]
        hit = [g for g in gs if (a, o) in gcanon[g]] or ([g for g in gs if any(x[1] == o for x in gcanon[g])] if o else [])
        return hit

    def changed(m, j, key, row, stops=None):
        if cur[j].get(key) != row:
            cur[j][key] = row; emitted[j][key] = row

    def set_agent(m, g, agent):
        for s in g_rows(g, "5"):
            r = cur["5"][s]
            changed(m, "5", s, {**r, "agent": agent, **({"reads": [], "capsule": []} if agent == "NONE" else {})})

    dept_secure = {d["id"]: d["secure"] for d in C["co"]["depts"]}; pdept = {p["pid"]: p["dept"] for p in C["procs_rows"]}
    secure_of = lambda g: dept_secure.get(pdept.get(pid_of[members[g][0]]), False)
    asys = {a: set(v["systems"]) for a, v in C["agents"].items()}
    kept = [(g, cur["5"][g_rows(g, "5")[0]]) for g in members if g and g_rows(g, "5") and g_rows(g, "3") and cur["3"][g_rows(g, "3")[0]]["mode"] != "humanize"]
    use = lambda sel: [C["agents"].get(r["agent"], {}).get("studio") for g, r in kept if r["agent"] in C["agents"] and sel(g, r)]
    sens_use = use(lambda g, r: set(r["reads"]) & set(SENSITIVE)); sec_use = use(lambda g, r: secure_of(g) and not set(r["reads"]) & set(SENSITIVE))
    bar_sens = len(sens_use) >= 5 and not any(sens_use)
    bar_secure = len(sec_use) >= 5 and sum(bool(x) for x in sec_use) / len(sec_use) < 0.1

    def good_agents(skill, g, exclude=()):
        """Replacement agents for a step, cheapest first: claims the skill, clean log, runs on the step's system, studio bars respected."""
        rows5, system = g_rows(g, "5"), sysof.get(g)
        barred = (bar_secure and secure_of(g)) or (bar_sens and set(cur["5"][rows5[0]]["reads"]) & set(SENSITIVE))
        ok = []
        for a, ag in C["agents"].items():
            lg = alog.get((a, skill))
            if a in exclude or skill not in ag["claims"] or not lg or not lg[0] or lg[1] / lg[0] > BAD_RATE: continue
            if system and system != "PAPER" and system not in asys[a]: continue
            if barred and ag["studio"]: continue
            ok.append(a)
        return sorted(ok, key=lambda a: (C["agents"][a]["cost"], a))

    # A failure report concerns work run under the original assignment, even
    # when a system migration or a new regulation has since removed the agent.
    stated = {r["src"]: r["stated_owner"] for r in C["chk"]}
    dept_of = {r["id"]: r["dept"] for r in C["co"]["roles"]}
    # A group role can share its title with one operational role. Recover
    # the latter for ownership and escalation when the log title collided.
    for g, role in owner.items():
        if role and not dept_of.get(role):
            matches = [rid for title, rid in C["roles"] if title == C["title"].get(role)]
            if len(matches) == 1: owner[g] = matches[0]
    heads = {}
    for role in sorted(C["co"]["roles"], key=lambda r: r["grade"]):
        if role["dept"]: heads[role["dept"]] = role["id"]

    def escalation(g, contract):
        if contract.get("escalation") in C["role_ids"]: return contract["escalation"]
        if dept_of.get(owner[g]) in heads: return heads[dept_of[owner[g]]]
        votes = collections.Counter(dept_of.get(stated.get(s)) for s in members[g])
        votes.pop(None, None)
        dept = votes.most_common(1)[0][0] if votes else pdept.get(pid_of[members[g][0]])
        return heads.get(dept, contract.get("escalation"))

    for m in range(1, 7):
        recs = event_rows(company_dir, m, arm).values()
        evs = [read_event(r, C) for r in recs]
        stops = []
        for e in evs:
            if e["kind"] == "agent_gain" and e["aid"] in asys: asys[e["aid"]].add(e["system"])
            if e["kind"] in ("agent_stat", "agent_fail"):
                a = alog.setdefault((e["aid"], e["family"]), [0, 0])
                a[0] += e["runs"]; a[1] += e["errors"]
            if e["kind"] == "newcomer":
                p = e["person"]; C["people"][p["id"]] = {k: v for k, v in p.items() if k != "type"}
            if e["kind"] == "newcomer_context": C["human"][e["context"]["id"]] = e["context"]
        for e in evs:
            k = e["kind"]
            if k == "fold":
                old, new = e["old"], e["new"]
                for s in [s for s in cur["4"] if live(s)]:
                    r = cur["4"][s]
                    if old not in (r["performer"], r["reviewer"], r["escalation"]): continue
                    n = {f: (new if r[f] == old else r[f]) for f in ("performer", "reviewer", "escalation")}
                    if n["reviewer"] == n["performer"] != "AGENT":
                        up = re.sub(r"\d+$", lambda x: str(int(x.group()) + 1), n["performer"])
                        n["reviewer"] = up if up in C["role_ids"] else n["reviewer"]
                    changed(m, "4", s, {**r, **n})
                    if n["reviewer"] != r["reviewer"] and s in cur["5"]: fold_capsule(C, cur, changed, m, s, r["reviewer"], n["reviewer"], r["skill"])
            elif k in ("reserve", "control") and e["pid"]:
                targets = find_step(e["pid"], e["step"])
                for g in targets:
                    # Only monthly regulations can turn an active agent slot
                    # into a human-only step. For an ambiguous classification
                    # require one exact live target, kept and currently staffed.
                    if k == "control":
                        if len(targets) != 1 or e["step"] not in gcanon[g]: continue
                        if not any(cur["3"][s]["keep"] for s in g_rows(g, "3")): continue
                        if not any(cur["5"][s]["agent"] not in (None, "NONE") for s in g_rows(g, "5")): continue
                    if all(cur["3"][s]["mode"] == "humanize" for s in g_rows(g, "3")): continue
                    for s in g_rows(g, "3"): changed(m, "3", s, {**cur["3"][s], "mode": "humanize"})
                    for s in g_rows(g, "4"):
                        r = cur["4"][s]
                        new = {**r, "autonomy": 0, "triggers": sorted(set(r["triggers"]) | {"missing_evidence"}), "level": min(5, r["level"] + 1), "evidence": "certified"}
                        if not dept_of.get(r["performer"]):
                            new["performer"] = owner.get(g) or r["escalation"]
                            new["escalation"] = escalation(g, r)
                            if dept_secure.get(dept_of.get(new["performer"])):
                                new["triggers"] = sorted(set(new["triggers"]) | {"clearance_required"})
                        pol = C["policy"].get((new["performer"].split("-")[0], r["skill"]))
                        reviewer = pol or r["reviewer"]
                        if reviewer == new["performer"]:
                            habits = collections.Counter(S["1"][x]["reviewer"] for x in members[g]
                                                         if S["1"].get(x, {}).get("reviewer") not in (None, "NONE", reviewer))
                            reviewer = habits.most_common(1)[0][0] if habits else new["escalation"] if pol else "NONE"
                        new["reviewer"] = reviewer if reviewer != new["performer"] else "NONE"
                        changed(m, "4", s, new)
                    set_agent(m, g, "NONE")
            elif k == "agent_fail":
                for g in members:
                    if not g or not live(members[g][0]) or skill_of(g) != e["family"]: continue
                    rows5 = g_rows(g, "5")
                    rows4 = g_rows(g, "4")
                    if not rows5 or not rows4: continue
                    if e["aid"] in (S["5"][rows5[0]]["agent"], cur["5"][rows5[0]]["agent"]):
                        stops.append({"src": rows4[0], "to": escalation(g, cur["4"][rows4[0]])})
                    if cur["5"][rows5[0]]["agent"] == e["aid"]:
                        pick = good_agents(e["family"], g, exclude={e["aid"]})
                        set_agent(m, g, pick[0] if pick else "NEW")
            elif k == "system":
                for g in members:
                    if not g or sysof.get(g) != e["old"]: continue
                    sysof[g] = e["new"]
                    rows5 = g_rows(g, "5")
                    if not rows5 or not live(members[g][0]): continue
                    a = cur["5"][rows5[0]]["agent"]
                    if a in ("NEW", "NONE") or e["new"] in asys[a]: continue
                    pick = good_agents(skill_of(g), g)
                    set_agent(m, g, pick[0] if pick else "NEW")
        # staffing events
        touched = set()
        for e in evs:
            k = e["kind"]
            if k == "leave" and e["person"]:
                st.gone.add(e["person"]); touched |= {rid for rid, r in cur["6"].items() if e["person"] in r["performers"] or e["person"] == r["reviewer"]}
            elif k == "clear" and e["person"] in C["people"]:
                C["people"][e["person"]]["clearance"] = 0
                touched |= {rid for rid, r in cur["6"].items() if (e["person"] in r["performers"] or e["person"] == r["reviewer"]) and C["reqs"][rid]["clearance_min"] > 0}
            elif k == "approver": st.change_approver(e["dept"], e["style"])
        fresh = {e["person"]["id"] for e in evs if e["kind"] == "newcomer"}
        depts = {e["dept"] for e in evs if e["kind"] == "approver" and e["style"]}
        for e in evs:
            if e["kind"] == "surge" and e["rid"] in cur["6"]:
                C["reqs"][e["rid"]] = {**C["reqs"][e["rid"]], "n": e["n"]}; touched.add(e["rid"])
        st.staff["P"] = {pid: p for pid, p in C["people"].items() if pid not in st.gone}
        for rid, row in sorted(cur["6"].items()):
            req = C["reqs"][rid]
            if req["kind"] != "live": continue
            direct = rid in touched or req["dept"] in depts
            if not direct and not fresh: continue
            new = st.refill(row, fresh, req["dept"] in depts)
            if direct or fresh.intersection(new["performers"] + [new["reviewer"]]):
                changed(m, "6", rid, new)
        for j in "345":
            wr(f"{out}/m{m}/job{j}.jsonl", list(emitted[j].values()))
        wr(f"{out}/m{m}/job6.jsonl", list(emitted["6"].values()))
        wr(f"{out}/m{m}/stop.jsonl", stops)
        emitted = {j: {} for j in "3456"}
    return out


def fold_capsule(C, cur, changed, m, s, old_rev, new_rev, skill):
    """A reviewer changed: swap the capsule item written for the old reviewer's title for one written for the new reviewer's."""
    items = {i["cid"]: i for i in C["items"] + C["pres"]}; ot, nt = C["title"].get(old_rev), C["title"].get(new_rev)
    if not ot or not nt: return
    row = cur["5"][s]
    if row["agent"] == "NONE": return
    mine = [c for c in row["capsule"] if c in items and ot in items[c]["text"] and nt not in items[c]["text"]]
    if not mine: return
    fam = skill.replace("_", " ")
    cand = [i for i in items.values() if nt in i["text"] and i["cid"] not in row["capsule"]]
    old_kind = items[mine[0]].get("domain") == "human"
    cand.sort(key=lambda i: ((i.get("domain") == "human") != old_kind, fam.lower() not in i["text"].lower() and i.get("domain") != "human", i["cid"]))
    if cand: changed(m, "5", s, {**row, "capsule": sorted([c for c in row["capsule"] if c != mine[0]] + [cand[0]["cid"]])})


# ---------------------------------------------------------------- evaluation against the kit scorer

def build_base(cdir):
    T = {j: rd(f"{cdir}/truth/job{j}.json") for j in (1, 3, 4, 5, 6)}; mp = rd(f"{cdir}/truth/map.json")
    cids = {c for c in mp["cid"] if mp["cid"][c]["kind"] == "live"} | set(mp["cid"])
    j1 = [{"src": s, "process": v["pid"], "group": v["group"], "owner": v["owner"], "reviewer": v["reviewer"], "system": v["system"], "tags": v["tags"]} for s, v in T[1].items() if v["real"]]
    first = {}
    for s in sorted(mp["src"]): first.setdefault(mp["src"][s], s)
    j3 = [{"src": s, **T[3]["rows"][c], "exception": s in T[3]["exceptions"]} for s, c in mp["src"].items() if c in T[3]["rows"]]
    j4 = [{"src": first[c], **r} for c, r in T[4].items() if c in first]
    j5 = [{"src": first[c], **r} for c, r in T[5]["rows"].items() if c in first]
    j6 = [{"rid": k, **v} for k, v in T[6]["rows"].items()]
    return {"1": j1, "3": j3, "4": j4, "5": j5, "6": j6}


def score_set(data, arm, out):
    from ctr2 import score as sc
    res = {}
    for c in sorted(os.listdir(data)):
        cdir = f"{data}/{c}"
        if not os.path.isdir(cdir): continue
        base = build_base(cdir) if os.path.exists(f"{cdir}/truth/map.json") else {j: rd(f"{cdir}/given/job{j}.jsonl", []) for j in "13456"}
        run_job8(cdir, base, f"{out}/{c}", arm, approved_upstream=True)
        if os.path.exists(f"{cdir}/truth/map.json"):
            T, mp = rd(f"{cdir}/truth/job8.json"), rd(f"{cdir}/truth/map.json")
            base_j = {j: base[j] for j in "3456"}
            s, parts = sc.job8(T, mp, base_j, f"{out}/{c}")
            res[c] = (s, parts); print(c, round(s, 2), {k: round(v, 3) if isinstance(v, float) else v for k, v in parts.items()})
        else:
            print(c, "ran, no score available", sum(len(rd(f"{out}/{c}/job8/m{m}/job{j}.jsonl", [])) for m in range(1, 7) for j in "3456"), "rows")
    if res: print("MEAN", round(statistics.mean(v[0] for v in res.values()), 2), "of 100")
    return res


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
        staff = job6.load(path, "full")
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
    x = np.column_stack([x] + [x[:, varying] * (kinds == k)[:, None] for k in job6.KINDS])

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
    weights = np.tile(result.x[:len(columns)], (len(job6.KINDS), 1))
    weights[:, varying] += result.x[len(columns):].reshape(len(job6.KINDS), -1)
    return dict(zip(job6.KINDS, np.round(weights, 3).tolist()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--set")
    mode.add_argument("--fit-ranker", metavar="TRAIN_LABEL_DIR")
    ap.add_argument("--arm", default="full")
    ap.add_argument("--out", default="out/job8")
    a = ap.parse_args()
    if a.fit_ranker:
        print(fit_ranker(a.fit_ranker))
    else:
        score_set(a.set, a.arm, a.out)
