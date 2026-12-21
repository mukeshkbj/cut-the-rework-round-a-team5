"""Every distinct text a company asks the reader about, as {"task", "text"} rows.

python -m team5.texts --sets data/train data/dev data/round_a --out out/texts
"""
import argparse, glob, json, os
from team5.dataset import PROMPT, rd


def company_texts(c):
    out = set()
    for s in rd(f"{c}/checklists.jsonl"): out |= {("STEP", s["name"]), ("INSTR", s["instruction"])}
    for f in glob.glob(f"{c}/logs/*.jsonl"):
        for r in rd(f):
            out.add(("STEP", str(next(v for k, v in r.items() if k not in ("entity", "process")))))
    notes = rd(f"{c}/notes.jsonl") + [r for f in glob.glob(f"{c}/events/m*.jsonl") for r in rd(f) if r.get("type") in ("note", "hr")]
    rules = rd(f"{c}/rules.jsonl") + [r for f in glob.glob(f"{c}/events/m*.jsonl") for r in rd(f) if r.get("type") == "rule"]
    out |= {("NOTE", n["text"]) for n in notes if n.get("text")} | {("RULE", r["text"]) for r in rules if r.get("text")}
    out |= {("CTX", x["text"]) for x in rd(f"{c}/context_items.jsonl")}
    return sorted(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+"); ap.add_argument("--out", default="out/texts"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); total = 0
    for s in a.sets:
        for c in sorted(glob.glob(f"{s}/*")):
            rows = company_texts(c); total += len(rows)
            with open(f"{a.out}/{os.path.basename(c)}.jsonl", "w") as f:
                for t, x in rows: f.write(json.dumps({"task": t, "text": x, "prompt": PROMPT[t]}) + "\n")
    print("texts", total)
