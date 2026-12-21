"""Run every job for one company and one arm. Each arm sees a filtered view of the company folder, so the job modules have one code path.

python -m team5.solve --set data/dev --arm full --labels out/labels/q1.5b --out out/sub
"""
import argparse, glob, json, os, shutil, tempfile
from team5 import alias, lexicon, reader
from team5.job1 import run_job1, rd

ARMS = ["full", "on", "off", "card_off", "untrained"] + [f"curve/n{n}" for n in (0, 1, 3, 6, 12)] + [f"runs/{i}" for i in range(1, 6)]


def wr(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        if isinstance(rows, dict): json.dump(rows, f)
        else: f.writelines(json.dumps(r) + "\n" for r in rows)


def view(co, arm, root):
    """A folder of symlinks showing only what the arm may read."""
    v = f"{root}/{os.path.basename(co)}"; os.makedirs(v)
    for x in os.listdir(co):
        if x in ("context", "truth") or (x == "company_card.md" and arm == "card_off"): continue
        os.symlink(os.path.abspath(f"{co}/{x}"), f"{v}/{x}")
    if arm == "off" or not os.path.isdir(f"{co}/context"): return v
    os.makedirs(f"{v}/context")
    os.symlink(os.path.abspath(f"{co}/context/human"), f"{v}/context/human")
    if arm == "on": return v
    os.makedirs(f"{v}/context/approver")
    for f in os.listdir(f"{co}/context/approver"):
        src = os.path.abspath(f"{co}/context/approver/{f}")
        if arm.startswith("curve/"):
            if f.startswith("approved_job"): continue
            if f == "corrections.jsonl":
                n = int(arm.split("/n")[1]); rows = sorted(rd(src), key=lambda r: r.get("seq", 0))[:n]; wr(f"{v}/context/approver/{f}", rows); continue
        os.symlink(src, f"{v}/context/approver/{f}")
    return v


def job(n, fn):
    try: return fn()
    except Exception as e:
        print(f"  job {n} failed: {type(e).__name__}: {e}")
        if os.getenv("TEAM5_STRICT") == "1": raise
        return None


def solve(co, out, arm="full", labels=None):
    reader.CACHE.clear(); reader.load(f"{labels}/{os.path.basename(co)}.jsonl" if labels else None)
    from team5.job1 import repair_cache
    with tempfile.TemporaryDirectory() as tmp:
        v = view(co, arm, tmp)
        if not lexicon.adapt(v): alias.adapt(v); repair_cache(co); repair_cache(co)
    from team5 import questions
    questions.reset()
    C = rd(f"{co}/company.json"); jobs = set(C["score_jobs"]); given = {int(f[3]) for f in os.listdir(f"{co}/given") if f.startswith("job")} if os.path.isdir(f"{co}/given") else set()
    up = {j: rd(f"{co}/given/job{j}.jsonl") for j in given if j != 7}
    os.makedirs(out, exist_ok=True); shutil.rmtree(f"{out}/job8", ignore_errors=True)
    with tempfile.TemporaryDirectory() as tmp:
        cv = view(co, arm, tmp); need = lambda j: j in jobs or (j < max(jobs) and j not in given)
        if need(1): up[1] = run_job1(cv); wr(f"{out}/job1.jsonl", up[1])
        U = lambda: {**up, **{str(k): v for k, v in up.items()}}
        import team5.job345 as J
        if need(3) or need(2):
            r = job(3, lambda: J.run_job3(cv, up[1], out, "full")); up[3] = r if isinstance(r, list) else rd(f"{out}/job3.jsonl")
        if need(2):
            from team5.job27 import run_job2
            job(2, lambda: run_job2(cv, up[1], out, "full", {"job3": {r["src"]: r for r in up.get(3) or []}}))
        for j, fn in ((4, J.run_job4), (5, J.run_job5)):
            if need(j):
                r = job(j, lambda: fn(cv, U(), out, "full")); up[j] = r if isinstance(r, list) else rd(f"{out}/job{j}.jsonl")
        if need(6):
            from team5.job6 import run_job6
            r = job(6, lambda: run_job6(cv, U(), out, "full")); up[6] = r if isinstance(r, list) else rd(f"{out}/job6.jsonl")
        if need(7):
            from team5.job27 import run_job7
            job(7, lambda: run_job7(cv, U(), out, "full"))
        if 8 in jobs:
            from team5.job8 import run_job8
            job(8, lambda: run_job8(cv, {str(j): up.get(j, []) for j in (1, 3, 4, 5, 6)}, out, "off" if arm == "off" else "full"))
        from team5.planted import run_planted
        job("planted", lambda: run_planted(cv, out, up, arm))
    wr(f"{out}/questions.jsonl", questions.questions(jobs))
    for j in range(1, 8):
        if j not in jobs:
            for f in (f"{out}/job{j}.jsonl", f"{out}/job{j}.json", f"{out}/job2_meta.json" if j == 2 else ""):
                if f and os.path.exists(f): os.remove(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set"); ap.add_argument("--company"); ap.add_argument("--arm", default="full")
    ap.add_argument("--labels"); ap.add_argument("--out", required=True); a = ap.parse_args()
    for co in sorted(glob.glob(f"{a.set}/*")) if a.set else [a.company]:
        print(os.path.basename(co), a.arm, flush=True); solve(co, f"{a.out}/{a.arm}/{os.path.basename(co)}", a.arm, a.labels)
