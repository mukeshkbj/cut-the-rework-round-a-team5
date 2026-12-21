"""Test on new wording with known answers: copies of practice companies whose step words are swapped for unseen ones.

Each old word is swapped, with probability `share`, for one new word of the same class from step_words.json, the same way in
every file of the company. The answers do not change. Notes and rules keep their sentence patterns, so this tests the
company dictionary and the jobs behind it, with no reader model.

    python -m team5.reword --share 0.5 --out out/reworded
"""
import argparse, collections, glob, json, os, random, re, shutil
from ctr2.score import score_set
from team5 import lexicon, reader, solve
from team5.job1 import rd

NEW = json.load(open(os.path.join(os.path.dirname(__file__), "step_words.json")))
FILES = {"checklists.jsonl": ("name", "instruction"), "notes.jsonl": ("text",), "rules.jsonl": ("text",), "m*.jsonl": ("text",)}


def swaps(company, share):
    """{old word: new word} for one company; a verb brings its -ing form along."""
    rnd = random.Random(os.path.basename(company)); out = {}
    for kind in ("act", "obj"):
        by = collections.defaultdict(list); words = list(reader.V[kind])
        for w in words[::2] if kind == "act" else words: by[reader.V[kind][w]].append(w)
        for c, olds in by.items():
            fresh = rnd.sample(NEW[kind][c], len(NEW[kind][c]))
            for w in olds:
                if not fresh or rnd.random() >= share: continue
                n = fresh.pop()
                if kind == "act": out[w], out[words[words.index(w) + 1]] = n
                else: out[w] = n
    return out


def reword(company, dst, share):
    new = swaps(company, share); shutil.rmtree(dst, ignore_errors=True); shutil.copytree(company, dst)
    if not new: return
    find, procs = lexicon.pattern({*reader.V["act"], *reader.V["obj"]}), lexicon.pattern(p["name"] for p in rd(f"{company}/processes.jsonl"))

    def swap(text):
        put = lambda m: (n[0].upper() + n[1:] if m[0][0].isupper() else n) if (n := new.get(m[0].lower())) else m[0]
        return "".join(part if i % 2 else find.sub(put, part) for i, part in enumerate(procs.split(text)))
    for f in glob.glob(f"{dst}/*.jsonl") + glob.glob(f"{dst}/logs/*.jsonl") + glob.glob(f"{dst}/events/m*.jsonl"):
        rows = rd(f); name = re.sub(r"^m\d+", "m*", os.path.basename(f))
        for r in rows:
            keys = [next(k for k in r if k not in ("entity", "process"))] if "/logs/" in f else FILES.get(name, ())
            for k in keys:
                if r.get(k): r[k] = swap(r[k])
        solve.wr(f, rows)


def score(data, out):
    for co in sorted(glob.glob(f"{data}/*")): solve.solve(co, f"{out}/{os.path.basename(co)}")
    return score_set(data, out)["total_out_of_90"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="data/dev"); ap.add_argument("--share", type=float, default=.5); ap.add_argument("--out", default="out/reworded"); a = ap.parse_args()
    for co in sorted(glob.glob(f"{a.set}/*")): reword(co, f"{a.out}/data/{os.path.basename(co)}", a.share)
    reader.CACHE.clear(); full = [lexicon.Lexicon(c).ok for c in sorted(glob.glob(f"{a.out}/data/*"))]
    new, adapt = score(f"{a.out}/data", f"{a.out}/dictionary"), lexicon.adapt
    lexicon.adapt = lambda view: False
    try: old = score(f"{a.out}/data", f"{a.out}/alias")
    finally: lexicon.adapt = adapt
    print(f"{a.set}, {a.share:.0%} of step words new, no reader: dictionaries full {sum(full)}/{len(full)}; total {new} with the dictionary, {old} with the alias pass only, {score(a.set, a.out + '/known')} on the original words")
