"""Hard-reader harness: the training companies, read by a reader that does not know part of the vocabulary.

Dev and train use the training wording, so they cannot rank a change for new wording. Here a share of the action and object
surfaces is unknown (a verb together with its -ing form). A step name, log label, note or rule that holds an unknown surface
is misread half the time: mostly as one fixed wrong label per surface, sometimes at random. Every other text is read by the
training-template parser. At the default share, Job 1 scores near our estimate for the hidden companies.

The company dictionary is switched off here, because it needs no reader. Prints the chain score per job with the alias pass off and on:

    python -m team5.hard_reader [--arm full] [--share 0.2] [--set data/train] [--out out/hard]
"""
import argparse, glob, os, random, re, zlib
from ctr2.score import score_set
from team5 import alias, lexicon, reader, solve
from team5.dataset import texts

P_WRONG, P_FIXED = 0.5, 0.7


def misread(company, share):
    """{(task, text): wrong label} for one company. The same company and share always give the same misreadings."""
    rnd = random.Random(zlib.crc32(os.path.basename(company).encode())); acts, objs = sorted(reader.ACTS), sorted(reader.OBJS)
    unknown, verbs = {}, list(reader.V["act"])
    for i in range(0, len(verbs), 2):
        if rnd.random() < share:
            wrong = rnd.choice([c for c in acts if c != reader.V["act"][verbs[i]]])
            for surface in verbs[i:i + 2]: unknown[surface] = ("act", wrong)
    for surface in sorted(reader.V["obj"]):
        if rnd.random() < share: unknown[surface] = ("obj", rnd.choice([c for c in objs if c != reader.V["obj"][surface]]))
    if not unknown: return {}
    surfaces = re.compile(r"\b(" + "|".join(sorted(map(re.escape, unknown), key=len, reverse=True)) + r")\b"); out = {}
    for task, text, label in texts(company):
        head, *step = label.split("|")
        if task == "STEP": head, step = None, label.split("|")
        elif task not in ("NOTE", "RULE") or head not in reader.STEP_HEADS: continue
        if len(step) != 2 or "none" in step: continue
        a, o = step; a0, o0 = a, o
        for m in surfaces.finditer(text.lower()):
            kind, wrong = unknown[m.group(1)]
            if reader.V[kind][m.group(1)] != (a0 if kind == "act" else o0) or rnd.random() >= P_WRONG: continue
            seen = wrong if rnd.random() < P_FIXED else rnd.choice(acts if kind == "act" else objs)
            if kind == "act": a = seen
            else: o = seen
        if (a, o) != (a0, o0): out[(task, text)] = "|".join(filter(None, (head, a, o)))
    return out


def run(data, arm, share, out, use_alias):
    """Solve every company of the set with the hard reader and return the scorer's table."""
    adapt, full = alias.adapt, lexicon.adapt

    def hard_adapt(view):
        reader.CACHE.update(misread(view, share))
        if use_alias: adapt(view)
    alias.adapt, lexicon.adapt = hard_adapt, lambda view: False
    try:
        for co in sorted(glob.glob(f"{data}/*")): solve.solve(co, f"{out}/{arm}/{os.path.basename(co)}", arm)
    finally: alias.adapt, lexicon.adapt = adapt, full
    return score_set(data, f"{out}/{arm}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="data/train"); ap.add_argument("--arm", default="full")
    ap.add_argument("--share", type=float, default=0.2); ap.add_argument("--out", default="out/hard"); a = ap.parse_args()
    res = {v: run(a.set, a.arm, a.share, f"{a.out}/{v}", v == "alias") for v in ("base", "alias")}
    print(f"hard reader, {a.set}, arm {a.arm}, unknown share {a.share}")
    print(f"{'job':<9}{'base':>8}{'alias':>8}")
    for j in res["base"]["jobs"]: print(f"{j:<9}{res['base']['jobs'][j]['score']:>8}{res['alias']['jobs'][j]['score']:>8}")
    print(f"{'total':<9}{res['base']['total_out_of_90']:>8}{res['alias']['total_out_of_90']:>8}")
