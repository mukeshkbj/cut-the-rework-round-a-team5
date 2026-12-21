"""Predicting the approver: answer each draft's question ourselves, approve when the draft agrees, else send it back with our answer.
Drafts are about `review` items, so the jobs are rerun on a view where review processes and requests count as live."""
import json, os, statistics, tempfile
from team5 import job27, job345, job6, job8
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
    """Reuse upstream rows including given/ approvals. Fill missing jobs on a review view."""
    from team5.job1 import run_job1
    rows = {str(j): rs for j, rs in up.items() if rs}
    with tempfile.TemporaryDirectory() as tmp:
        v = review_view(cv, tmp)
        out = f"{tmp}/out"
        if "1" not in rows: rows["1"] = run_job1(v)
        if "3" not in rows: rows["3"] = job345.run_job3(v, rows["1"], out)
        # A normal Job 2 run only writes live scores. Given scores also cover review.
        if "2" not in rows:
            job27.run_job2(v, rows["1"], out, features={"job3": {r["src"]: r for r in rows["3"]}})
            rows["2"] = rd(f"{out}/job2.jsonl")
        if "4" not in rows: rows["4"] = job345.run_job4(v, rows, out)
        if "5" not in rows: rows["5"] = job345.run_job5(v, rows, out)
        # Chain staffing excludes review requests. Never replace an approved team.
        teams = {r["rid"]: r for r in rows.get("6", [])}
        missing = [r for r in rd(f"{cv}/requests.jsonl") if r["kind"] == "review" and r["rid"] not in teams]
        if missing:
            company = job6.load(v)
            for r in missing:
                teams[r["rid"]] = job6.row_for(company, r, job6.posterior(company, r["dept"]))
    answers = {j: {r["src"]: r for r in rows[str(j)]} for j in range(1, 6)}
    answers[6] = teams
    return answers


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
    scores = {src: r["score"] for src, r in A[2].items()}
    staffing = None
    for d in drafts:
        j, k, f, v = d["job"], d["key"], d["field"], d["value"]; mine = None
        if j == 1:
            r = A[1].get(k); mine = (r is not None) if f == "real" else (r or {}).get(f)
        elif j == 2:
            if all(x in scores for x in k): mine = max(k, key=scores.get)
        elif j in (3, 4, 5):
            r = A[j].get(k); mine = r.get(f) if r else None
        elif j == 6:
            r = A[6].get(k); mine = r.get(f) if r else None
            if mine is not None and not same(mine, v):
                if staffing is None: staffing = job6.load(cv, arm)
                bad = [g for p in v if p not in mine for g in job6.gate_failures(staffing, p, k)]
                res.append({"did": d["did"], "verdict": "send_back", "corrected": bad[0] if bad else "better_fit"})
                continue
        elif j == 7:
            if f == "can_be_pilot": mine = pilots.get(k)
            elif f == "regulated_starts_in_one_month": mine = min(v, appetite)
        elif j == 8 and f == "changes_what_is_correct":
            mine = changes.get(k)
        if mine is None: res.append({"did": d["did"], "verdict": "approve", "corrected": None})
        elif same(mine, v): res.append({"did": d["did"], "verdict": "approve", "corrected": None})
        else: res.append({"did": d["did"], "verdict": "send_back", "corrected": mine if j != 6 else "better_fit"})
    wr(f"{out}/planted.jsonl", res)
