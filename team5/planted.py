"""Predicting the approver: answer each draft's question ourselves, approve when the draft agrees, else send it back with our answer.
Drafts are about `review` items, so the jobs are rerun on a view where review processes and requests count as live."""
import json, os, statistics, tempfile
from team5 import job27, job8
from team5.job1 import rd


def wr(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)


def review_view(cv, tmp):
    v = f"{tmp}/{os.path.basename(cv)}"; os.makedirs(v)
    for x in os.listdir(cv):
        if x not in ("processes.jsonl", "requests.jsonl"): os.symlink(os.path.realpath(f"{cv}/{x}"), f"{v}/{x}")
    for x in ("processes.jsonl", "requests.jsonl"):
        wr(f"{v}/{x}", [{**r, "kind": "live" if r.get("kind") == "review" else r.get("kind")} for r in rd(f"{cv}/{x}")])
    return v


def answers(cv, up):
    """Our rows for jobs 1-6 on review items, keyed like the drafts."""
    from team5.job1 import run_job1
    A = {}
    with tempfile.TemporaryDirectory() as tmp:
        v = review_view(cv, tmp); o = f"{tmp}/out"; j1 = run_job1(v); A[1] = {r["src"]: r for r in j1}; U = {1: j1}
        steps = []
        for j in (3, 4, 5):
            steps.append((j, (lambda j: lambda: getattr(__import__("team5.job345", fromlist=["x"]), f"run_job{j}")(v, j1 if j == 3 else {**U, **{str(k): x for k, x in U.items()}}, o, "full"))(j)))
        steps.insert(1, (2, lambda: __import__("team5.job27", fromlist=["x"]).run_job2(v, j1, o, "full", {"job3": {r["src"]: r for r in U.get(3) or []}})))
        steps.append((6, lambda: __import__("team5.job6", fromlist=["x"]).run_job6(v, {**U, **{str(k): x for k, x in U.items()}}, o, "full")))
        for j, fn in steps:
            try: fn()
            except Exception as e:
                if os.getenv("TEAM5_STRICT") == "1": raise
                print(f"  planted: job {j} failed: {type(e).__name__}: {e}")
            U[j] = rd(f"{o}/job{j}.jsonl")
            A[j] = {r.get("src", r.get("rid")): r for r in U[j]}
    return A


def same(a, b): return sorted(map(str, a)) == sorted(map(str, b)) if isinstance(a, list) and isinstance(b, list) else a == b


def plan_answers(cv, rows, arm):
    """Pilot eligibility depends on the original live population, not the review view."""
    co = job27.Co(cv, list(rows[1].values()))
    plan = job27.build_P(co, {"job3": rows[3].values(), "job6": rows[6].values()})
    median = statistics.median(p["effort"] for p in plan.values()) if plan else 0
    eligible = {pid: not p["deps"] and not p["regulated"] and p["effort"] <= median
                for pid, p in plan.items()}
    return eligible, job27.sponsor_appetite(cv, arm)


def event_answers(cv, drafts, arm):
    """Map month#line draft keys to whether that record changes the work."""
    co = job8.load_company(cv, arm)
    months, changes = {}, {}
    for d in drafts:
        if d["job"] != 8: continue
        key = d["key"]
        month, line = key.split("#")
        if month not in months:
            months[month] = job8.event_rows(cv, int(month.removeprefix("m")), arm)
        record = months[month].get(int(line))
        if record is not None:
            event = job8.read_event(record, co)
            changes[key] = event["kind"] not in ("none", "agent_stat")
    return changes


def run_planted(cv, out, up, arm="full"):
    drafts = rd(f"{cv}/planted/drafts.jsonl")
    if not drafts: return
    A = answers(cv, up); res = []
    pilots, appetite = plan_answers(cv, A, arm)
    changes = event_answers(cv, drafts, arm)
    for d in drafts:
        j, k, f, v = d["job"], d["key"], d["field"], d["value"]; mine = None
        if j == 1:
            r = A[1].get(k); mine = (r is not None) if f == "real" else (r or {}).get(f)
        elif j == 2:
            s = {src: r.get("score") for src, r in A[2].items()}
            if all(x in s for x in k): mine = max(k, key=lambda x: s[x])
        elif j in (3, 4, 5):
            r = A[j].get(k); mine = r.get(f) if r else None
        elif j == 6:
            r = A[6].get(k); mine = r.get(f) if r else None
            if mine is not None and not same(mine, v):
                try:
                    from team5.job6 import gate_failures
                    bad = [g for p in set(v) - set(mine) for g in gate_failures(cv, p, k)]
                    res.append({"did": d["did"], "verdict": "send_back", "corrected": bad[0] if bad else "better_fit"}); continue
                except Exception:
                    if os.getenv("TEAM5_STRICT") == "1": raise
        elif j == 7:
            if f == "can_be_pilot": mine = pilots.get(k)
            elif f == "regulated_starts_in_one_month": mine = min(v, appetite)
        elif j == 8 and f == "changes_what_is_correct":
            mine = changes.get(k)
        if mine is None: res.append({"did": d["did"], "verdict": "approve", "corrected": None})
        elif same(mine, v): res.append({"did": d["did"], "verdict": "approve", "corrected": None})
        else: res.append({"did": d["did"], "verdict": "send_back", "corrected": mine if j != 6 else "better_fit"})
    wr(f"{out}/planted.jsonl", res)
