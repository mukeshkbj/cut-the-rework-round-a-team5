"""Build reader SFT data from training companies, with held-out companies, phrasings and synonyms as validation.

python -m team5.dataset --out out/reader_data
"""
import argparse, glob, json, os, random, re
from collections import Counter, defaultdict
from team5 import gold

V = json.load(open("baselines/train_vocab.json"))
HOLD_COMPANIES = {"T13", "T14"}
PROMPT = {"STEP": "Label the action|object of this work step.", "NOTE": "Label the fact in this staff note.",
          "RULE": "Label this company rule.", "INSTR": "Is this step instruction clear, judgement or ordinary?",
          "CTX": "Label this context item.", "EVENT": "Label what this record changes."}
FAMILIES = {"capacity": gold.CAPACITY, "leaving": gold.LEAVING, "refusal": gold.REFUSAL, "waiver": gold.WAIVER, "legal": gold.LEGAL,
            "habit": gold.HABIT, "stuck": gold.STUCK, "complaint": gold.COMPLAINT, "noteonly": gold.NOTEONLY, "dep": gold.DEPENDS}


def rd(p): return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def family(label, text):
    pats = FAMILIES.get(label.split("|")[0])
    return next((i for i, p in enumerate(pats) if re.search(p, text, re.I)), -1) if pats else -1


def held_surfaces(seed=0):
    """A third of the training synonyms per canonical action and object never appear in training rows."""
    rnd, out = random.Random(seed), set()
    for kind in ("act", "obj"):
        by = defaultdict(list)
        for surf, canon in V[kind].items(): by[canon].append(surf)
        for canon, surfs in by.items():
            surfs = sorted(s for s in surfs if s != canon)
            out |= set(rnd.sample(surfs, len(surfs) // 3))
    return out


def texts(company):
    for s in rd(f"{company}/checklists.jsonl"):
        yield "STEP", s["name"], gold.step(s["name"])
        yield "INSTR", s["instruction"], gold.instr(s["instruction"])
    for f in glob.glob(f"{company}/logs/*.jsonl"):
        for r in rd(f):
            label = str(next(v for k, v in r.items() if k not in ("entity", "process")))
            yield "STEP", label, gold.step(label)
    for n in rd(f"{company}/notes.jsonl"): yield "NOTE", n["text"], gold.note(n["text"])
    for r in rd(f"{company}/rules.jsonl"): yield "RULE", r["text"], gold.rule(r["text"])
    for x in rd(f"{company}/context_items.jsonl"): yield "CTX", x["text"], gold.context(x["text"])


def split_of(company, task, text, label, hold, held_fams):
    if os.path.basename(company) in HOLD_COMPANIES: return "val_company"
    words = " " + re.sub(r"[^a-z\- ]", " ", text.lower()) + " "
    if task == "STEP" and any(f" {h} " in words for h in hold): return "val_synonym"
    if task == "NOTE" and (label.split("|")[0], family(label, text)) in held_fams: return "val_phrasing"
    return "train"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out/reader_data"); ap.add_argument("--cap", type=int, default=60)
    ap.add_argument("--all", action="store_true", help="final model: nothing held out")
    a = ap.parse_args(); rnd = random.Random(0); hold = set() if a.all else held_surfaces()
    held_fams = set() if a.all else {(k, i) for k, pats in FAMILIES.items() for i in range(len(pats)) if len(pats) >= 3 and i % 3 == 2}
    if a.all: HOLD_COMPANIES.clear()
    rows, seen = defaultdict(list), set()
    for c in sorted(glob.glob("data/train/*")):
        for task, text, label in texts(c):
            if (task, text) in seen: continue
            seen.add((task, text)); rows[split_of(c, task, text, label, hold, held_fams)].append({"task": task, "text": text, "label": label})
    os.makedirs(a.out, exist_ok=True)
    for split, rs in rows.items():
        if split == "train":
            by = defaultdict(list)
            for r in rs: by[(r["task"], r["label"])].append(r)
            rs = [x for k in sorted(by) for x in rnd.sample(by[k], min(a.cap, len(by[k])))]
        rnd.shuffle(rs)
        with open(f"{a.out}/{split}.jsonl", "w") as f:
            for r in rs: f.write(json.dumps({**r, "prompt": PROMPT[r["task"]]}) + "\n")
        print(split, len(rs), Counter(r["task"] for r in rs).most_common())
    json.dump(sorted(held_fams), open(f"{a.out}/held_families.json", "w")); json.dump(sorted(hold), open(f"{a.out}/held_surfaces.json", "w"))


if __name__ == "__main__":
    main()
