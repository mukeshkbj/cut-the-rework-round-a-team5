"""Job 1, the scan: the baseline's rules with the shared reader and any log layout."""
import json, os
from team5 import reader

FIELDS = ["activity", "performer", "approver", "manual", "runs", "sent_back", "amended", "wait_hours", "minutes"]


def rd(p):
    if not os.path.exists(p): return []
    with open(p) as f: return json.load(f) if p.endswith(".json") else [json.loads(x) for x in f if x.strip()]


def log_rows(co, C):
    """Log rows in one layout. Every system lists the nine fields in the same order after entity and process."""
    for s in C["systems"]:
        for r in rd(f"{co}/logs/{s['id']}.jsonl"):
            v = [r[k] for k in r if k not in ("entity", "process")]
            if len(v) == 9: yield s["id"], r["entity"], r["process"], dict(zip(FIELDS, v))


def repair(chk, logs):
    """A misread step name loses its logs and looks dead. In the same entity and process its logs then sit under a label no
    checklist step claims. Pair each step without logs to such an orphan label that shares its action or object; when one of
    the two labels is used by the process's other entities, keep that one."""
    key = {s["src"]: reader.pair(s["name"]) for s in chk}; by = {}; votes = {}
    for s in chk: by.setdefault((s["entity"], s["pid"]), []).append(s)
    used = {}
    for (e, pid), ss in by.items():
        for s in ss: used.setdefault(pid, {}).setdefault(key[s["src"]], set()).add(e)
    for (e, pid), ss in by.items():
        mine = {key[s["src"]] for s in ss}
        orphans = [c for (le, lp, c), L in logs.items() if le == e and lp == pid and c not in mine and sum(x["runs"] for x in L) > 0]
        lost = [s for s in ss if not logs.get((e, pid, key[s["src"]]))]
        for s in lost:
            c = key[s["src"]]
            near = [o for o in orphans if None in c or o[0] == c[0] or o[1] == c[1]]
            if len(near) == 1 or (len(lost) == 1 and len(orphans) == 1 and not near and (near := orphans)):
                o = near[0]; orphans.remove(o)
                if None in c or len(used[pid].get(o, ())) >= len(used[pid].get(c, ())): votes.setdefault(("STEP", s["name"]), set()).add(o)
                else:
                    for t in logs[(e, pid, o)]: votes.setdefault(("STEP", t["text"]), set()).add(c)
    for k, v in votes.items():
        if len(v) == 1: reader.CACHE[k] = "|".join(v.pop())


def repair_cache(co):
    """Fix misread step labels in the reader cache for one company, using its checklists and logs."""
    C = rd(f"{co}/company.json"); logs = {}
    for sid, ent, pid, v in log_rows(co, C):
        c = reader.pair(str(v["activity"]))
        if None not in c: logs.setdefault((ent, pid, c), []).append({"runs": v["runs"] or 0, "text": str(v["activity"])})
    repair(rd(f"{co}/checklists.jsonl"), logs)


def run_job1(co):
    C = rd(f"{co}/company.json"); procs = rd(f"{co}/processes.jsonl"); chk = rd(f"{co}/checklists.jsonl"); notes = rd(f"{co}/notes.jsonl")
    # A group role may share a title with the department role that owns the work.
    # Keep group-only titles as fallbacks regardless of the input order.
    tid = {r["title"].lower(): r["id"] for r in C["roles"]}
    tid.update({r["title"].lower(): r["id"] for r in C["roles"] if r["dept"]})
    dept = {r["id"]: r["dept"] for r in C["roles"]}
    pname = sorted(((p["name"].lower(), p["pid"]) for p in procs), key=lambda x: -len(x[0]))
    find_pid = lambda t: next((pid for n, pid in pname if n in t.lower()), None)
    role_in = lambda t: next((i for n, i in sorted(tid.items(), key=lambda x: -len(x[0])) if n in t.lower()), None)
    logs = {}
    for sid, ent, pid, v in log_rows(co, C):
        c = reader.pair(str(v["activity"]))
        if None in c: continue
        logs.setdefault((ent, pid, c), []).append({"sys": sid, "perf": tid.get(str(v["performer"]).lower()), "appr": tid.get(str(v["approver"]).lower()) if v["approver"] else None,
                                                  "manual": v["manual"] in (True, "Y", 1, "yes"), "runs": v["runs"] or 0})
    j1, prev = [], {}
    for s in sorted(chk, key=lambda r: (r["pid"], r["entity"], r["order"])):
        c = reader.pair(s["name"]); L = logs.get((s["entity"], s["pid"], c), []) if None not in c else []
        if None not in c and sum(x["runs"] for x in L) == 0: continue
        top = max(L, key=lambda x: (not x["manual"], x["runs"])) if L else None
        own = (top and top["perf"]) or s["stated_owner"]
        tags = (["approval"] if top and top["appr"] else []) + (["rekey"] if len({x["sys"] for x in L}) > 1 else [])
        pk = (s["pid"], s["entity"])
        if pk in prev and dept.get(prev[pk]) != dept.get(own): tags.append("handoff")
        prev[pk] = own
        j1.append({"src": s["src"], "process": s["pid"], "group": f"{s['pid']}|{c[0]}|{c[1]}" if None not in c else s["src"], "owner": own,
                   "reviewer": top["appr"] if top else None, "system": top["sys"] if top else "PAPER", "tags": sorted(tags)})
    for n in notes:
        kind, _, step = reader.note(n["text"]).partition("|")
        pid = find_pid(n["text"]) if kind == "noteonly" else None
        if pid and "none" not in step.split("|"):
            j1.append({"src": n["nid"], "process": pid, "group": f"{pid}|{step}", "owner": role_in(n["text"]), "reviewer": None, "system": "PAPER", "tags": []})
    return j1
