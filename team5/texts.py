"""Every distinct text a company asks the reader model about, as {"task", "text"} rows. Step names, instructions and context
items that the training-template parser reads are left out; the reader falls back to that parser for them.

python -m team5.texts --sets data/train data/dev data/round_a --out out/texts
"""
import argparse, glob, json, os
from team5 import gold, patterns
from team5.dataset import PROMPT, rd
from team5.lexicon import Lexicon, pattern

PER_PATTERN = 5
TEMPLATE = {"STEP": gold.step, "INSTR": gold.instr, "CTX": gold.context}


def template_reads(task, text):
    """True when the training-template parser gives a definite label, so the reader falls back to it without a model call."""
    return task in TEMPLATE and TEMPLATE[task](text) not in ("none", "ordinary", "irrelevant")


def all_texts(c):
    """Every distinct (task, text) of a company."""
    out = set()
    for s in rd(f"{c}/checklists.jsonl"): out |= {("STEP", s["name"]), ("INSTR", s["instruction"])}
    for f in glob.glob(f"{c}/logs/*.jsonl"):
        for r in rd(f):
            out.add(("STEP", str(next(v for k, v in r.items() if k not in ("entity", "process")))))
    notes = rd(f"{c}/notes.jsonl") + [r for f in glob.glob(f"{c}/events/m*.jsonl") for r in rd(f) if r.get("type") in ("note", "hr")]
    rules = rd(f"{c}/rules.jsonl") + [r for f in glob.glob(f"{c}/events/m*.jsonl") for r in rd(f) if r.get("type") == "rule"]
    out |= {("NOTE", n["text"]) for n in notes if n.get("text")} | {("RULE", r["text"]) for r in rules if r.get("text")}
    return out | {("CTX", x["text"]) for x in rd(f"{c}/context_items.jsonl")}


def company_texts(c):
    """The texts the reader model must read. With a full company dictionary only step words of unnamed groups need the model, and PER_PATTERN
    texts are enough for each sentence pattern that can have more than one kind or that holds a value."""
    rows = sorted(o for o in all_texts(c) if not template_reads(*o)); lex = Lexicon(c)
    if not lex.ok: return rows
    asked = set()
    for (task, shape), texts in patterns.groups(c, lex):
        kinds = patterns.allowed(task, shape)
        if len(kinds) != 1 or kinds[0] in patterns.VALUED: asked |= {(task, t) for t in texts[:PER_PATTERN]}
    for w in lex.unnamed: asked |= {("STEP", t) for t in [t for t in sorted(lex.step) if pattern([w]).search(t)][:PER_PATTERN]}
    return [r for r in rows if r[0] == "CTX" or r in asked]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+"); ap.add_argument("--out", default="out/texts"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); total = 0
    for s in a.sets:
        for c in sorted(glob.glob(f"{s}/*")):
            rows = company_texts(c); total += len(rows)
            with open(f"{a.out}/{os.path.basename(c)}.jsonl", "w") as f:
                for t, x in rows: f.write(json.dumps({"task": t, "text": x, "prompt": PROMPT[t]}) + "\n")
    print("texts", total)
