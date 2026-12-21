"""Build submission/<arm>/<company> for a set, from reader labels, plus cost.json.

python -m team5.submit --set data/round_a --labels out/labels/final --untrained out/labels/untrained --out submission
"""
import argparse, glob, json, os, shutil, time
from team5.solve import ARMS, solve


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--untrained", required=True); ap.add_argument("--out", default="submission"); a = ap.parse_args()
    shutil.rmtree(a.out, ignore_errors=True); secs = {}
    for arm in ARMS:
        for co in sorted(glob.glob(f"{a.set}/*")):
            name = os.path.basename(co); t0 = time.time()
            solve(co, f"{a.out}/{arm}/{name}", "full" if arm in ("untrained",) or arm.startswith("runs/") else arm, a.untrained if arm == "untrained" else a.labels)
            if arm == "full": secs[name] = round(time.time() - t0, 2)
        print(arm, flush=True)
    cost = json.load(open(f"{a.labels}/cost.json"))
    rows = {c: {**cost[c], "python_secs": secs.get(c)} for c in secs if c in cost}
    n = len(rows)
    keep = json.load(open("cost.json")) if os.path.exists("cost.json") else {}
    json.dump({**{k: v for k, v in keep.items() if k in ("training_gpu_hours", "data_prep")}, "gpu": "NVIDIA L4 (HF Jobs l4x1), vLLM 0.11.0, bf16, greedy", "model": "Qwen2.5-1.5B-Instruct + LoRA (merged)",
               "per_company": rows,
               "mean_tokens_in": round(sum(r["tokens_in"] for r in rows.values()) / n), "mean_tokens_out": round(sum(r["tokens_out"] for r in rows.values()) / n),
               "mean_reader_secs_on_l4": round(sum(r["secs"] for r in rows.values()) / n, 1),
               "mean_python_secs_cpu": round(sum(r["python_secs"] for r in rows.values()) / n, 2)},
              open("cost.json", "w"), indent=1)


if __name__ == "__main__":
    main()
