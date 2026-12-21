"""Job 8, the continuous context manager. Stdlib only, no model calls.

    run_job8(company_dir, base, out_dir, arm="full")
    python -m team5.job8 --set data/dev [--arm full]

`base` maps "3".."6" (and optionally "1") to submission-format rows. Job 1 rows give the step groups, systems and owners.
Without them, groups come from the checklist names and system swaps are skipped.
All event wording lives in read_event(). Everything else works on its closed labels, ids and numbers.
"""
import argparse, collections, datetime as dt, json, os, re, shutil, statistics, sys

KINDS = ("wfm", "pm", "hr", "tech")
FEATURES = ("level", "ev", "hours", "track", "years", "ydept", "ready", "fit", "pref", "clear", "grade")
SCALE = (5, 2, 40, 1, 15, 15, 3, 1, 5, 3, 6)
WEIGHTS = {"wfm": (11.2, 4.6, 2.2, 3.2, -1.5, 10.2, -0.9, 8.1, 4.8, 0.4, -1.9), "pm": (12.1, 5.2, 2.1, 0.7, -1.2, 8.4, -0.9, 12.4, 4.7, -0.1, 0.3),
           "hr": (7.7, 2.5, 1.6, 1.0, -0.2, 5.8, 1.0, 5.8, 2.8, -0.1, -1.0), "tech": (16.1, 7.3, 2.8, 3.0, -1.6, 7.2, -0.3, 6.6, 3.7, -0.5, 1.4)}
EVID = {"self": 0, "observed": 1, "certified": 2}
BAD_RATE = 0.12   # a replacement agent must stay at or under this error rate in its log
FAIL_RATE = 0.25  # an agent_log record at or over this rate is a failing agent
SENSITIVE = ("financial", "client_identity")
MARGIN = {"merger": 0.0, "approver": 99.0}  # score lead a candidate needs before it replaces a sitting team member


def rd(path, default=None):
    if not os.path.exists(path): return default
    with open(path) as f: return json.load(f) if path.endswith(".json") else [json.loads(x) for x in f if x.strip()]


def wr(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)


def pdate(s):
    for f in ("%Y-%m-%d", "%d/%m/%Y", "%Y%m%d", "%d %B %Y", "%d %b %Y", "%B %d, %Y"):
        try: return dt.datetime.strptime(str(s).strip(), f).date()
        except ValueError: pass
    return None


# ---------------------------------------------------------------- the only place that reads event words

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
        if rec.get("source") == "regulation" and re.search(r"human|person|machine|software|signature|individual|delegat|accountable|agent|system may", low):  # WORDING
            pid = next((p for n, p in co["procs"] if n in text), None)
            return {"kind": "reserve", "pid": pid, "step": co["parse"](text.replace(next((n for n, p in co["procs"] if p == pid), ""), " ")) if pid else (None, None)}
        return {"kind": "none"}
    if rec.get("kind") == "checkin" and rec.get("author"):
        if re.search(r"hour|\dh\b|capacity", low) and len(nums) >= 2:  # WORDING: recorded vs real hours; the smaller is real
            return {"kind": "capacity", "person": rec["author"], "real": min(nums[:2])}
        fam = next((f for f in co["families"] if f.replace("_", " ") in low), None)
        if fam and re.search(r"not willing|rather not|no more|keep me off|firm no|don't put me|won't|refuse", low):  # WORDING: a stated refusal
            return {"kind": "refusal", "person": rec["author"], "family": fam}
    if t == "note":
        sids = re.findall(r"\bS\d+\b", text)
        if rid and rec.get("kind") == "manager" and len(nums) >= 2 and re.search(r"people|jump|demand|needs", low):  # WORDING: demand surge
            return {"kind": "surge", "rid": rid.group(0), "n": nums[0]}
        if sids and re.search(r"switched off|replac|retire|decommission|runs on", low):  # WORDING: system replaced
            old = next((s for n, s in co["systems"] if n in text and s not in sids), None)
            return {"kind": "system", "old": old, "new": sids[-1]}
        if re.search(r"folded|merged into|absorbed", low):  # WORDING: role fold
            hits = sorted(((text.find(n), r) for n, r in co["roles"] if n in text), key=lambda x: x[0])
            ids = []
            for _, r in hits:
                if r not in ids: ids.append(r)
            if len(ids) >= 2: return {"kind": "fold", "old": ids[0], "new": ids[1]}
        if dept and person and re.search(r"staffing|sign-off", low) and re.search(r"approv|sign", low):  # WORDING: new staffing approver
            style = next((k for k, pat in (("tech", r"certif|proof of skill|evidence|technology"), ("wfm", r"workforce|capacity|hours"),
                                           ("hr", r"people team|growth|development|develop"), ("pm", r"project manager|style|way of working")) if re.search(pat, low)), None)
            return {"kind": "approver", "dept": dept, "style": style, "person": person}
        if re.search(r"joins the group|entity E\d", text): return {"kind": "merger"}  # WORDING; people arrive as person records
        return {"kind": "none"}
    return {"kind": "none"}


# ---------------------------------------------------------------- company lookups

def load_company(cdir, arm):
    co = rd(f"{cdir}/company.json"); procs = rd(f"{cdir}/processes.jsonl", [])
    try:
        from baselines.plain_code import parse
    except Exception:
        parse = lambda s: (None, None)
    C = {"dir": cdir, "co": co, "procs_rows": procs, "kind": {p["pid"]: p["kind"] for p in procs}, "chk": rd(f"{cdir}/checklists.jsonl", []),
         "people": {p["id"]: dict(p) for p in rd(f"{cdir}/people.jsonl", [])}, "agents": {a["aid"]: a for a in rd(f"{cdir}/agents.jsonl", [])},
         "reqs": {r["rid"]: r for r in rd(f"{cdir}/requests.jsonl", [])}, "items": rd(f"{cdir}/context_items.jsonl", []), "parse": parse}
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
    C["human"] = {}; C["fit"] = {}; C["pres"] = []
    if arm in ("on", "full"):
        C["human"] = {r["id"]: r for r in rd(f"{cdir}/context/human/people_context.jsonl", [])}
        C["fit"] = (rd(f"{cdir}/context/human/style_fit.json", {}) or {}).get("task_fit", {})
        C["pres"] = rd(f"{cdir}/context/human/presentation_items.jsonl", [])
    return C


def real_hours_and_refusals(C):
    hours, refuse = {}, set()
    for n in rd(f"{C['dir']}/notes.jsonl", []):
        e = read_event({"type": "hr" if n["kind"] == "hr" else "note", **n}, C)
        if e["kind"] == "capacity": hours[e["person"]] = e["real"]
        if e["kind"] == "refusal": refuse.add((e["person"], e["family"]))
    return hours, refuse


# ---------------------------------------------------------------- staffing (Job 6) helpers

def feats(C, p, r, hours):
    sk = p["skills"][r["family"]]; ps = p["skills"].get(r["preferred_skill"], {}); ws = (C["human"].get(p["id"]) or {}).get("work_style")
    return (sk["level"], EVID[sk["evidence"]], hours.get(p["id"], p["free_hours"]), p["track_record"], sum(p["years_in_dept"].values()), p["years_in_dept"].get(r["dept"], 0),
            p["readiness"], C["fit"].get(ws, {}).get(r["family"], 0) if ws else 0, ps.get("level", 0), p["clearance"], p["grade"])


def score(C, kind, p, r, hours): return sum(w * f / s for w, f, s in zip(WEIGHTS[kind], feats(C, p, r, hours), SCALE))


def gate(p, r, hours, need_level=None):
    sk = p["skills"].get(r["family"]); end = (pdate(r["start"]) or dt.date(2027, 6, 1)) + dt.timedelta(weeks=r["weeks"])
    if not sk or sk["level"] < (need_level or r["level"]): return False
    if r["evidence"] == "observed" and EVID[sk["evidence"]] < 1: return False
    if r["evidence"] == "certified":
        d = pdate(p["certificates"].get(r["family"], ""))
        if sk["evidence"] != "certified" or not d or d < end: return False
    return p["clearance"] >= r["clearance_min"] and (not r["site"] or p["site"] == r["site"]) and hours.get(p["id"], p["free_hours"]) >= r["hours"]


def upskill(p, r, weeks_by_level=(8, 4)):
    lv = p["skills"].get(r["preferred_skill"], {}).get("level", 0)
    return {"person": p["id"], "skill": r["preferred_skill"], "weeks": 8 if lv == 0 else 4} if lv <= 1 else None


class Staffing:
    def __init__(self, C, base6):
        self.C, self.rows = C, {r["rid"]: dict(r) for r in base6}
        self.hours, self.gone, self.refuse = {}, set(), set()
        self.kind = {}

    def pool(self, r):
        return [p for p in self.C["people"].values() if p["dept"] in r["pool"] and p["id"] not in self.gone and (p["id"], r["family"]) not in self.refuse]

    def infer_kind(self, dept):
        best, top = None, -1
        for k in KINDS:
            tot = n = 0
            for rid, row in self.rows.items():
                r = self.C["reqs"].get(rid)
                if not r or r["dept"] != dept or r["kind"] != "live" or not row["performers"]: continue
                cand = [p for p in self.pool(r) if gate(p, r, self.hours)]
                sc = sorted((score(self.C, k, p, r, self.hours) for p in cand), reverse=True)
                for pid in row["performers"]:
                    p = self.C["people"].get(pid)
                    if p and p["skills"].get(r["family"]) and sc:
                        mine = score(self.C, k, p, r, self.hours); tot += sum(s > mine for s in sc) / len(sc); n += 1
            if n and -tot / n > top: best, top = k, -tot / n
        return best or "wfm"

    def kind_of(self, dept):
        if dept not in self.kind: self.kind[dept] = self.infer_kind(dept)
        return self.kind[dept]

    def best(self, r, k, exclude, level=None):
        cand = [p for p in self.pool(r) if p["id"] not in exclude and gate(p, r, self.hours, level)]
        return sorted(cand, key=lambda p: (-score(self.C, k, p, r, self.hours), p["id"]))

    def refill(self, rid, drop=()):
        """Re-solve one request: remove `drop`, fill up to n performers and the reviewer. Returns the new row."""
        r, row = self.C["reqs"][rid], self.rows[rid]; k = self.kind_of(r["dept"]); n = r["n"]
        team = [p for p in row["performers"] if p not in drop and p in self.C["people"]]
        rev = row["reviewer"] if row["reviewer"] not in drop else None
        for p in self.best(r, k, set(team) | {rev}):
            if len(team) >= n: break
            team.append(p["id"])
        if r["need_reviewer"] and not rev:
            c = self.best(r, k, set(team), r["level"] + 1)
            rev = c[0]["id"] if c else None
        added = [self.C["people"][p] for p in team if p not in row["performers"]]
        up = [u for u in row["upskill"] if u["person"] in team] + [u for u in (upskill(p, r) for p in added) if u]
        was_short = len(row["performers"]) < n or (r["need_reviewer"] and not row["reviewer"])
        short = len(team) < n or (r["need_reviewer"] and not rev)
        return {"performers": sorted(team), "reviewer": rev, "escalate": short or (row["escalate"] and not was_short), "consult": row["consult"], "upskill": up}

    def improve(self, rid, margin, only=None):
        """Swap sitting members for candidates that lead them by more than `margin` under the dept's current approver kind."""
        r, row = self.C["reqs"][rid], self.rows[rid]; k = self.kind_of(r["dept"]); people = self.C["people"]
        sc = lambda pid: score(self.C, k, people[pid], r, self.hours) if pid in people and people[pid]["skills"].get(r["family"]) else -9.0
        team, rev, moved = list(row["performers"]), row["reviewer"], False
        for p in self.best(r, k, set(team) | {rev}):
            if only is not None and p["id"] not in only: continue
            if not team: break
            worst = min(team, key=sc)
            if score(self.C, k, p, r, self.hours) - sc(worst) > margin: team[team.index(worst)] = p["id"]; moved = True
        if rev and r["need_reviewer"]:
            for p in self.best(r, k, set(team) | {rev}, r["level"] + 1):
                if only is not None and p["id"] not in only: continue
                if score(self.C, k, p, r, self.hours) - sc(rev) > margin: rev, moved = p["id"], True
                break
        if not moved: return None
        added = [people[p] for p in team if p not in row["performers"]]
        up = [u for u in row["upskill"] if u["person"] in team] + [u for u in (upskill(p, r) for p in added) if u]
        return {**row, "performers": sorted(team), "reviewer": rev, "upskill": up}

    def ok(self, r, pid, level=None):
        p = self.C["people"].get(pid)
        return bool(p) and pid not in self.gone and gate(p, r, self.hours, level)


# ---------------------------------------------------------------- the engine

def run_job8(company_dir, base, out_dir, arm="full"):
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
    hours, refuse = real_hours_and_refusals(C)
    st = Staffing(C, base.get("6") or []); st.hours = hours; st.refuse = refuse
    st.gone = set()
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

    for m in range(1, 7):
        recs = rd(f"{company_dir}/events/m{m}.jsonl", [])
        evs = [read_event(r, C) for r in recs]
        stops, gains = [], collections.defaultdict(list)
        for e in evs:
            if e["kind"] == "agent_gain" and e["aid"] in asys: asys[e["aid"]].add(e["system"])
            if e["kind"] in ("agent_stat", "agent_fail"):
                a = alog.setdefault((e["aid"], e["family"]), [0, 0])
                a[0] += e["runs"]; a[1] += e["errors"]
            if e["kind"] == "newcomer":
                p = e["person"]; C["people"][p["id"]] = {k: v for k, v in p.items() if k != "type"}
            if e["kind"] == "newcomer_context": C["human"][e["context"]["id"]] = e["context"]
        newcomers = any(e["kind"] == "newcomer" for e in evs)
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
            elif k == "reserve" and e["pid"]:
                for g in find_step(e["pid"], e["step"]):
                    if all(cur["3"][s]["mode"] == "humanize" for s in g_rows(g, "3")): continue
                    for s in g_rows(g, "3"): changed(m, "3", s, {**cur["3"][s], "mode": "humanize"})
                    for s in g_rows(g, "4"):
                        r = cur["4"][s]
                        new = {**r, "autonomy": 0, "triggers": sorted(set(r["triggers"]) | {"missing_evidence"}), "level": min(5, r["level"] + 1), "evidence": "certified"}
                        if r["performer"] == "AGENT": new["performer"] = owner.get(g) or r["escalation"]
                        pol = C["policy"].get((new["performer"].split("-")[0], r["skill"]))
                        new["reviewer"] = pol if pol and pol != new["performer"] else (new["reviewer"] if new["reviewer"] != new["performer"] else "NONE")
                        changed(m, "4", s, new)
                    set_agent(m, g, "NONE")
            elif k == "agent_fail":
                for g in members:
                    if not g or not live(members[g][0]) or skill_of(g) != e["family"]: continue
                    rows5 = g_rows(g, "5")
                    if not rows5 or cur["5"][rows5[0]]["agent"] != e["aid"]: continue
                    pick = good_agents(e["family"], g, exclude={e["aid"]})
                    set_agent(m, g, pick[0] if pick else "NEW")
                    r4 = cur["4"][g_rows(g, "4")[0]]
                    stops.append({"src": g_rows(g, "4")[0], "to": r4["escalation"]})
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
        touched, cleared = set(), set()
        for e in evs:
            k = e["kind"]
            if k == "leave" and e["person"]:
                st.gone.add(e["person"]); touched |= {rid for rid, r in cur["6"].items() if e["person"] in r["performers"] or e["person"] == r["reviewer"]}
            elif k == "clear" and e["person"] in C["people"]:
                C["people"][e["person"]]["clearance"] = 0; cleared.add(e["person"])
                touched |= {rid for rid, r in cur["6"].items() if (e["person"] in r["performers"] or e["person"] == r["reviewer"]) and C["reqs"][rid]["clearance_min"] > 0}
            elif k == "approver": st.kind[e["dept"]] = e["style"] or st.kind.get(e["dept"])
        st.rows = cur["6"]
        for e in evs:
            if e["kind"] == "surge" and e["rid"] in cur["6"]:
                C["reqs"][e["rid"]] = {**C["reqs"][e["rid"]], "n": e["n"]}; touched.add(e["rid"])
        if newcomers: touched |= {rid for rid, r in cur["6"].items() if C["reqs"][rid]["kind"] == "live" and (r["escalate"] or len(r["performers"]) < C["reqs"][rid]["n"])}
        fresh = {e["person"]["id"] for e in evs if e["kind"] == "newcomer"}
        for e in evs:
            if e["kind"] == "approver":
                for rid, r in sorted(cur["6"].items()):
                    if C["reqs"][rid]["dept"] == e["dept"] and C["reqs"][rid]["kind"] == "live" and rid not in touched:
                        new = st.improve(rid, MARGIN["approver"])
                        if new: changed(m, "6", rid, {"rid": rid, **{k: v for k, v in new.items() if k != "rid"}}); st.rows = cur["6"]
        if fresh:
            for rid, r in sorted(cur["6"].items()):
                if C["reqs"][rid]["kind"] == "live" and rid not in touched:
                    new = st.improve(rid, MARGIN["merger"], fresh)
                    if new: changed(m, "6", rid, {"rid": rid, **{k: v for k, v in new.items() if k != "rid"}}); st.rows = cur["6"]
        for rid in sorted(touched):
            if C["reqs"][rid]["kind"] != "live": continue
            new = st.refill(rid, drop=st.gone | cleared)
            changed(m, "6", rid, {"rid": rid, **new})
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
        run_job8(cdir, base, f"{out}/{c}", arm)
        if os.path.exists(f"{cdir}/truth/map.json"):
            T, mp = rd(f"{cdir}/truth/job8.json"), rd(f"{cdir}/truth/map.json")
            base_j = {j: base[j] for j in "3456"}
            s, parts = sc.job8(T, mp, base_j, f"{out}/{c}")
            res[c] = (s, parts); print(c, round(s, 2), {k: round(v, 3) if isinstance(v, float) else v for k, v in parts.items()})
        else:
            print(c, "ran, no score available", sum(len(rd(f"{out}/{c}/job8/m{m}/job{j}.jsonl", [])) for m in range(1, 7) for j in "3456"), "rows")
    if res: print("MEAN", round(statistics.mean(v[0] for v in res.values()), 2), "of 100")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--arm", default="full"); ap.add_argument("--out", default="out/job8")
    a = ap.parse_args(); score_set(a.set, a.arm, a.out)
