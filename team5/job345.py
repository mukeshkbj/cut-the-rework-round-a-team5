"""Jobs 3 (unify and sort), 4 (work contract) and 5 (agent slots and capsule) for team 5. Stdlib only, no model calls.

    run_job3(company_dir, job1_rows, out_dir, arm)
    run_job4(company_dir, upstream, out_dir, arm)      upstream = {"1": rows, "3": rows}
    run_job5(company_dir, upstream, out_dir, arm)      upstream = {"1": rows, "3": rows, "4": rows}
    answer3(src), answer4(src), answer5(src)           lookups into the rows of the last run (for approver prediction)
    python -m team5.job345 --set data/dev [--arm full]

All free text goes through team5.reader (step, note, rule, instr, context). The rest works on labels, ids, numbers and the
company's own role, process and family names. Seven unwritten approver preferences are learned per company from its history
(approved_job3-5 and corrections.jsonl) by testing which setting reproduces the approved rows; see FIELD.
"""
import argparse, collections, json, os, re, statistics, tempfile
from baselines.plain_code import rd, wr
from team5 import reader
from team5.job27 import read_log_row

VOC = json.load(open(os.path.join(os.path.dirname(__file__), "..", "baselines", "train_vocab.json")))
FAMILY, DOMAIN, AMOUNT, SENSITIVE = VOC["family"], VOC["domain"], set(VOC["amount"]), set(VOC["sensitive"])
FORWARD = {(a, o) for a in ("send", "notify") for o in ("report", "handover")}  # a "lean" approver drops these hand-offs
PRIVATE_DOMAINS = {"financial", "client_identity"}  # a data-strict approver keeps studio agents away from these (and from secure units)
PRIOR = {"lean": True, "strict": True, "rights": "P", "conservative": False, "deadline": True, "evidence_strict": False, "data_strict": True}
FIELD = {"lean": (3, "keep", (True, False)), "strict": (3, "mode", (True, False)), "rights": (4, "reviewer", ("P", "H")),
         "conservative": (4, "autonomy", (True, False)), "deadline": (4, "triggers", (True, False)),
         "evidence_strict": (4, "evidence", (True, False)), "data_strict": (5, "agent", (True, False))}
RATE_OK, VOLUME_HIGH, DEFAULT_LIMIT, ERR_HIGH, WAIT_HIGH = 0.10, 420, 24, 0.16, 24  # agent error rate ceiling; log runs that separate volume 300 from 800; step error rate that raises the level; logged wait hours that put a deadline at risk
TRIGGER_ORDER = ("amount_over_limit", "missing_evidence", "clearance_required", "deadline_risk", "sensitive_case")
ANS = {3: {}, 4: {}, 5: {}}
UNSURE = {3: {}, 4: {}, 5: {}}  # src -> unsettled preferences that change the row, from the last run


def has_approver(arm): return arm in ("full", "untrained", "card_off") or arm.startswith(("runs", "curve"))
def has_human(arm): return arm != "off"
def curve_n(arm): m = re.search(r"n(\d+)$", arm); return int(m.group(1)) if arm.startswith("curve") and m else None
def mode_of(rows): return collections.Counter(rows).most_common(1)[0][0] if rows else None


# ======================= company facts =======================
class Co:
    def __init__(self, path):
        self.path = path; g = lambda f: rd(f"{path}/{f}")
        self.C = g("company.json"); self.chk = {s["src"]: s for s in g("checklists.jsonl")}; self.notes = {n["nid"]: n for n in g("notes.jsonl")}
        procs = g("processes.jsonl"); self.pkind = {p["pid"]: p["kind"] for p in procs}; self.pdept = {p["pid"]: p["dept"] for p in procs}
        self.pnames = sorted(((p["name"].lower(), p["pid"]) for p in procs), key=lambda x: -len(x[0]))
        roles = [r for r in self.C["roles"] if r["dept"]]; self.dept = {r["id"]: r["dept"] for r in roles}; self.grade = {r["id"]: r["grade"] for r in roles}
        self.rnames = sorted(((r["title"], r["id"]) for r in roles), key=lambda x: -len(x[0]))
        self.secure = {d["id"]: d["secure"] for d in self.C["depts"]}; self.families = self.C["families"]
        self.agents = g("agents.jsonl"); self.alog = {(a["aid"], a["family"]): a["errors"] / max(1, a["runs"]) for a in g("agent_logs.jsonl")}
        self.sendback, self.howto = collections.defaultdict(list), collections.defaultdict(list)
        for i in g("context_items.jsonl"):
            lab = reader.context(i["text"])
            if lab == "sendback": self.sendback[(self.role_in(i["text"]), self.family_in(i["text"]))].append(i["cid"])
            elif lab == "howto": self.howto[i["domain"]].append(i["cid"])
        self.key = {s: reader.pair(x["name"]) for s, x in self.chk.items()}; self.key.update({n: reader.pair(x["text"]) for n, x in self.notes.items()})
        self.ins = {s: reader.instr(x["instruction"]) for s, x in self.chk.items()}
        self.reserved, self.control, self.sla, self.policy = set(), set(), {}, {}
        for r in g("rules.jsonl"):
            kind, *rest = reader.rule(r["text"]).split("|"); pid = self.find_pid(r["text"])
            if kind in ("reserve", "control") and len(rest) == 2 and pid: (self.reserved if kind == "reserve" else self.control).add((pid, *rest))
            elif kind == "sla" and len(rest) == 2: self.sla[(pid, rest[0])] = self.sla[(None, rest[0])] = int(rest[1])
            elif kind == "review" and (role := self.role_in(r["text"])) and (fam := self.family_in(rest[0])): self.policy[(self.dept[role], fam)] = role
        self.legal, self.head_gone = set(), set()
        people = {p["name"]: p for p in g("people.jsonl")}; holders = collections.Counter(p["role"] for p in people.values())
        for n in self.notes.values():
            lab = reader.note(n["text"])
            if lab.startswith("legal|") and lab.count("|") == 2:
                pid, ent = self.find_pid(n["text"]), n.get("entity") or next((e for e in self.C["entities"] if re.search(rf"\b{e}\b", n["text"])), None)
                self.legal |= {s for s, x in self.chk.items() if x["pid"] == pid and x["entity"] == ent and self.key[s] == tuple(lab.split("|")[1:])}
            if lab.startswith("leaving|"):
                for name, p in people.items():
                    if name in n["text"] and p["role"] == self.head(self.dept.get(p["role"])) and holders[p["role"]] == 1: self.head_gone.add(self.dept[p["role"]])
        self.stat = collections.defaultdict(lambda: {"runs": 0, "back": 0, "rows": []})
        for sy in self.C["systems"]:
            for row in rd(f"{path}/logs/{sy['id']}.jsonl"):
                x = read_log_row(row); a, o = reader.pair(x["label"]) if x else (None, None)
                if a: s = self.stat[(x["entity"], x["pid"], a, o)]; s["runs"] += x["runs"]; s["back"] += x["back"]; s["rows"].append({**x, "sys": sy["id"]})

    def find_pid(self, text): t = text.lower(); return next((pid for n, pid in self.pnames if n in t), None)
    def role_in(self, text): return next((i for n, i in self.rnames if n in text), None)
    def family_in(self, text):
        t = text.replace("_", " ").lower(); return next((f for f in sorted(self.families, key=len, reverse=True) if f.replace("_", " ") in t), None)
    def ladder(self, dept): return sorted((r for r in self.dept if self.dept[r] == dept), key=lambda r: -self.grade[r])
    def head(self, dept): return self.ladder(dept)[0] if dept else None
    def escalation(self, dept): l = self.ladder(dept); return (l[1] if dept in self.head_gone and len(l) > 1 else l[0]) if l else "NONE"
    def step_up(self, role):
        l = self.ladder(self.dept[role]); up = [r for r in l if self.grade[r] == self.grade[role] + 1]
        return up[0] if up else l[0] if l[0] != role else l[1]


# ======================= units: one per canonical step =======================
def error_rate(stats):
    """Rows send back floor(runs * rate) with a whole-percent rate, so the rate is a percent that every row with a send-back allows. Rows with none are no evidence."""
    rows = [r for x in stats for r in x["rows"] if r["back"]]; runs, back = sum(x["runs"] for x in stats), sum(x["back"] for x in stats)
    ks = [k for k in range(1, 101) if all(r["back"] * 100 <= r["runs"] * k < (r["back"] + 1) * 100 for r in rows)] if rows else []
    return statistics.mean(ks) / 100 if ks else back / runs if runs else None


def light_rows(co, kinds):
    """Job 1 stand-in for steps without an approved job 1 row: owner, approver and system straight from the logs."""
    title = {t.lower(): i for t, i in co.rnames}; out = []
    for s, x in co.chk.items():
        if co.pkind.get(x["pid"]) not in kinds: continue
        L = co.stat.get((x["entity"], x["pid"], *co.key[s]), {"rows": []})["rows"]
        if not L: continue
        top = max(L, key=lambda r: (r["runs"], r["sys"])); appr = title.get(str(top["appr"]).lower()) if top["appr"] else None
        out.append({"src": s, "process": x["pid"], "group": s, "owner": title.get(top["perf"].lower(), x["stated_owner"]), "reviewer": appr,
                    "system": top["sys"], "tags": ["approval"] if appr else []})
    return out


def make_units(co, rows1):
    order = {s: (co.chk[s]["pid"], co.chk[s]["entity"], co.chk[s]["order"]) for s in co.chk}; dup, seen = set(), collections.defaultdict(set)
    for r in sorted((r for r in rows1 if r["src"] in order), key=lambda r: order[r["src"]]):
        a, o = co.key[r["src"]]; k = order[r["src"]][:2]
        if FAMILY.get(a) == "verification":
            if o in seen[k]: dup.add(r["src"])
            seen[k].add(o)
    groups = collections.defaultdict(list)
    for r in rows1:
        if r["src"] in co.key and r.get("process"): groups[(r["process"], r.get("group") or r["src"])].append(r)
    units = []
    for (pid, gid), rs in groups.items():
        srcs = [r["src"] for r in rs]; pairs = [co.key[s] for s in srcs if co.key[s][0]]; a, o = mode_of(pairs) or (None, None)
        ins = [co.ins[s] for s in srcs if s in co.ins]; stats = [co.stat[(co.chk[s]["entity"], pid, a, o)] for s in srcs if s in co.chk and (co.chk[s]["entity"], pid, a, o) in co.stat]
        runs = sum(x["runs"] for x in stats)
        owner = mode_of([r["owner"] for r in rs if r.get("owner")]); revs = [r["reviewer"] for r in rs if r.get("reviewer")]
        units.append({"pid": pid, "gid": gid, "srcs": srcs, "a": a, "o": o, "owner": owner, "hab": mode_of(revs), "tags": {t for r in rs for t in r.get("tags") or []},
                      "systems": {r.get("system") for r in rs}, "ins": next((i for i in ("judgement", "clear", "ordinary") if i in ins and i == mode_of(ins)), mode_of(ins) or "ordinary"),
                      "dup": any(s in dup for s in srcs), "err": error_rate(stats), "volume": runs, "wait": max((r["wait"] for x in stats for r in x["rows"]), default=0), "legal": [s for s in srcs if s in co.legal]})
    return units


# ======================= the decisions =======================
def decide3(co, u, P):
    a, o = u["a"], u["o"]; key = (u["pid"], a, o); reserved, ctl = key in co.reserved, key in co.control
    if reserved or (P["strict"] and "approval" in u["tags"] and o in AMOUNT): mode = "humanize"
    elif u["ins"] == "clear" and "PAPER" not in u["systems"]: mode = "automate"
    else: mode = "augment"
    drop = "rekey" in u["tags"] or u["dup"] or (P["lean"] and (a, o) in FORWARD)
    return {"keep": ctl or not drop, "mode": mode, "reserved": reserved, "ctl": ctl}


def decide4(co, u, P, d3, mode=None):
    a, o = u["a"], u["o"]; mode = mode or d3["mode"]; fam = FAMILY.get(a); appr = "approval" in u["tags"]
    perf = "AGENT" if mode == "automate" else u["owner"]; dept = co.dept.get(u["owner"]); ctl, reg = d3["ctl"], d3["reserved"]
    if mode == "automate": rev = u["owner"] if (appr or ctl or o in AMOUNT) else "NONE"
    else:
        pol, hab = co.policy.get((dept, fam)), u["hab"]; pick = (pol if (pol and (ctl or mode == "humanize")) else hab) if P["rights"] == "H" else pol or hab
        if pick == perf and perf in co.dept: pick = hab if (P["rights"] == "H" and hab and hab != perf) else co.step_up(perf)
        rev = pick or "NONE"
    trig = {"amount_over_limit": o in AMOUNT, "missing_evidence": ctl or reg, "clearance_required": bool(co.secure.get(dept)), "sensitive_case": o in SENSITIVE,
            "deadline_risk": u["wait"] >= WAIT_HIGH or bool(P["deadline"] and u["volume"] >= VOLUME_HIGH)}
    judge = u["ins"] == "judgement"
    return {"performer": perf, "reviewer": rev, "escalation": co.escalation(dept), "triggers": [t for t in TRIGGER_ORDER if trig[t]],
            "autonomy": 0 if mode == "humanize" else 1 if mode == "augment" else 3 if rev == "NONE" and not P["conservative"] else 2,
            "limit": co.sla.get((u["pid"], o), co.sla.get((None, o), DEFAULT_LIMIT)) if appr else 0, "skill": fam,
            "level": min(5, 2 + judge + reg + (u["err"] is not None and u["err"] > ERR_HIGH)),
            "evidence": "certified" if ctl or reg else (("certified" if P["evidence_strict"] else "observed") if judge else "any")}


def decide5(co, u, P, d4, mode):
    dept = co.dept.get(u["owner"]); dom = DOMAIN.get(u["o"]); fam = d4["skill"]; private = P["data_strict"] and (dom in PRIVATE_DOMAINS or co.secure.get(dept))
    ok = [g for g in co.agents if fam in g["claims"] and co.alog.get((g["aid"], fam), 1) <= RATE_OK and not (private and g["studio"])
          and all(s == "PAPER" or s in g["systems"] for s in u["systems"] if s)]
    return {"agent": min(ok, key=lambda g: (g["cost"], g["aid"]))["aid"] if ok else "NEW", "reads": [dom] if dom else []}


def capsule(co, dom, reviewer, escalation, fam, pres):
    take = lambda role: [c for c, r in pres if r == role]
    sendback = co.sendback[(reviewer, fam)] if reviewer != "NONE" else []
    return sorted(set(co.howto[dom] + sendback + take(escalation) + (take(reviewer) if reviewer != "NONE" else [])))


def presentation(co, arm):
    if not has_human(arm): return []
    return [(i["cid"], co.role_in(i["text"])) for i in rd(f"{co.path}/context/human/presentation_items.jsonl")]


# ======================= learning the unwritten preferences =======================
def examples(co, arm):
    if not has_approver(arm): return {}
    base, n, ex = f"{co.path}/context/approver", curve_n(arm), {}
    if n is None:
        for j in (3, 4, 5):
            for r in rd(f"{base}/approved_job{j}.jsonl"): ex.update({(j, r["src"], f): v for f, v in r.items() if f != "src"})
    corr = sorted(rd(f"{base}/corrections.jsonl"), key=lambda r: r["seq"])
    for r in corr[:n]: ex[(r["job"], r["key"], r["field"])] = r["value"]
    return ex


def answer(co, u, P, job, mode=None):
    """The unit's answer fields for job 3, 4 or 5 under preferences P."""
    d3 = decide3(co, u, P); m = mode or d3["mode"]
    if job == 3: return d3
    d4 = decide4(co, u, P, d3, m)
    return d4 if job == 4 else {**d4, **decide5(co, u, P, d4, m)}


def learn(co, arm):
    P, ex = {**PRIOR, "voted": set()}, examples(co, arm)
    if not ex: return P
    hist = rd(f"{co.path}/context/approver/approved_job1.jsonl") if curve_n(arm) is None else []
    units = make_units(co, hist or light_rows(co, {"history"})); at = {s: u for u in units for s in u["srcs"]}
    same = lambda x, y: sorted(x) == sorted(y) if isinstance(x, list) else x == y
    for _ in range(2):
        for p, (job, field, (va, vb)) in FIELD.items():
            vote = 0
            for (j, src, f), val in ex.items():
                u = at.get(src)
                if j != job or f != field or not u or not u["a"]: continue
                out = [answer(co, u, {**P, p: v}, job, ex.get((3, src, "mode")))[field] for v in (va, vb)]
                if not same(out[0], out[1]): vote += 1 if same(out[0], val) else -1 if same(out[1], val) else 0
            if vote: P[p] = va if vote > 0 else vb; P["voted"].add(p)
    return P


def unsure(co, u, P, job):
    """How many preferences the history never settled would change this unit's answer in `job`: each is a coin flip."""
    return sum(answer(co, u, {**P, p: va}, job)[field] != answer(co, u, {**P, p: vb}, job)[field]
               for p, (j, field, (va, vb)) in FIELD.items() if j == job and p not in P["voted"])


# ======================= the three jobs =======================
def solve(co, rows1, arm, up3=None):
    P = learn(co, arm); res = []
    for u in make_units(co, [r for r in rows1 if co.pkind.get(r.get("process")) in ("live", "review")]):
        d3 = decide3(co, u, P); keep, mode = d3["keep"], d3["mode"]
        if up3 and u["srcs"][0] in up3: keep, mode = up3[u["srcs"][0]]["keep"], up3[u["srcs"][0]]["mode"]
        d4 = decide4(co, u, P, d3, mode); d5 = decide5(co, u, P, d4, mode); res.append((u, P, {"keep": keep, "mode": mode}, d4, d5))
    return res


def majority3(rows3):
    by = collections.defaultdict(list)
    for r in rows3: by[r["src"]].append(r)
    return {s: {"keep": bool(rs[0]["keep"]), "mode": rs[0]["mode"]} for s, rs in by.items()}


def run_job3(company_dir, job1_rows, out_dir, arm="full"):
    co = Co(company_dir); rows = []; UNSURE[3] = {}
    for u, P, d3, d4, d5 in solve(co, job1_rows, arm):
        UNSURE[3][u["srcs"][0]] = unsure(co, u, P, 3)
        rows += [{"src": s, "keep": d3["keep"], "mode": d3["mode"], "exception": s in u["legal"]} for s in u["srcs"]]
    ANS[3] = {r["src"]: {k: r[k] for k in ("keep", "mode", "exception")} for r in rows}; wr(f"{out_dir}/job3.jsonl", rows); return rows


def run_job4(company_dir, upstream, out_dir, arm="full"):
    co = Co(company_dir); up3 = majority3(upstream.get("3") or []); rows = []; UNSURE[4] = {}
    for u, P, d3, d4, d5 in solve(co, upstream["1"], arm, up3):
        if d3["keep"]: UNSURE[4][u["srcs"][0]] = unsure(co, u, P, 4)
        if d3["keep"]: rows.append({"src": u["srcs"][0], **{k: d4[k] for k in ("performer", "reviewer", "escalation", "autonomy", "triggers", "limit", "skill", "level", "evidence")}})
    ANS[4] = {r["src"]: {k: v for k, v in r.items() if k != "src"} for r in rows}; wr(f"{out_dir}/job4.jsonl", rows); return rows


def run_job5(company_dir, upstream, out_dir, arm="full"):
    co = Co(company_dir); up3 = majority3(upstream.get("3") or []); up4 = {r["src"]: r for r in upstream.get("4") or []}; pres = presentation(co, arm); rows = []; UNSURE[5] = {}
    for u, P, d3, d4, d5 in solve(co, upstream["1"], arm, up3):
        if not d3["keep"] or d3["mode"] == "humanize": continue
        UNSURE[5][u["srcs"][0]] = unsure(co, u, P, 5)
        c4 = next((up4[s] for s in u["srcs"] if s in up4), d4)
        rows.append({"src": u["srcs"][0], "agent": d5["agent"], "reads": d5["reads"], "capsule": capsule(co, DOMAIN.get(u["o"]), c4["reviewer"], c4["escalation"], c4["skill"], pres)})
    ANS[5] = {r["src"]: {k: v for k, v in r.items() if k != "src"} for r in rows}; wr(f"{out_dir}/job5.jsonl", rows); return rows


def answer3(src): return ANS[3].get(src)
def answer4(src): return ANS[4].get(src)
def answer5(src): return ANS[5].get(src)


# ======================= evaluation against the answer key (train and dev only) =======================
def approved_upstream(company):
    """The approved job 1, 3 and 4 answers in submission format, built from truth/ for scoring. Never used at inference."""
    T = {j: rd(f"{company}/truth/job{j}.json") for j in (1, 3, 4)}; mp = rd(f"{company}/truth/map.json"); kinds = {p["pid"]: p["kind"] for p in rd(f"{company}/processes.jsonl")}
    r1 = [{"src": s, "process": x["pid"], "group": x["group"], "owner": x["owner"], "reviewer": x["reviewer"], "system": x["system"], "tags": x["tags"]}
          for s, x in T[1].items() if x["real"] and kinds[x["pid"]] != "history"]
    r3 = [{"src": r["src"], **T[3]["rows"][mp["src"][r["src"]]]} for r in r1 if mp["src"].get(r["src"]) in T[3]["rows"]]
    r4 = [{"src": r["src"], **T[4][mp["src"][r["src"]]]} for r in r1 if mp["src"].get(r["src"]) in T[4]]
    return {"1": r1, "3": r3, "4": r4}


def evaluate(data, arm):
    from ctr2 import score as S
    from baselines import plain_code
    names = sorted(c for c in os.listdir(data) if os.path.isdir(f"{data}/{c}")); tot = collections.defaultdict(list)
    for c in names:
        company = f"{data}/{c}"; mp = rd(f"{company}/truth/map.json"); T = {j: rd(f"{company}/truth/job{j}.json") for j in (3, 4, 5)}; up = approved_upstream(company)
        with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as base:
            mine = {3: run_job3(company, up["1"], out, arm), 4: run_job4(company, up, out, arm), 5: run_job5(company, {**up}, out, arm)}
            plain_code.run(company, base); theirs = {j: rd(f"{base}/job{j}.jsonl") for j in (3, 4, 5)}
        line = [c]
        for j, f in ((3, S.job3), (4, S.job4), (5, S.job5)):
            m, mparts = f(T[j], mp, mine[j], []); b, bparts = f(T[j], mp, theirs[j], [])
            tot[j].append((m, b)); line.append(f"J{j} {m:5.1f} (base {b:5.1f})")
            if j == 3: line.append(f"[reset {mparts['reset']:.2f} lost {mparts['controls_lost']} mode {mparts['mode']:.2f} exc {mparts['exceptions']:.2f}]")
            if j == 4: line.append(f"[signed {mparts['signed_first_time']:.2f}]")
            if j == 5: line.append(f"[agent {mparts['agent']:.2f} reads {mparts['reads']:.2f} capsule {mparts['capsule']:.2f} leaks {mparts['leaks']}]")
        print(" ".join(line))
    print("mean " + "  ".join(f"J{j} {statistics.mean(m for m, _ in v):.1f} (base {statistics.mean(b for _, b in v):.1f})" for j, v in tot.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--arm", default="full"); a = ap.parse_args()
    evaluate(a.set, a.arm)
