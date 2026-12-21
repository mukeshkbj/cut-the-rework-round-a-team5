"""Company-local aliases for step words the reader does not know.

Some step texts carry a label that the company's own records confirm. With approver context, every name in one approved
history group is the same step, so the group's majority label is taken as right. Without it, a label that three entities of
one process agree on is taken as right. A word that always carries one action (or one object) across the confirmed texts
becomes an alias, and the alias overrides the reader on every other step name and log label of the company. The label swaps
this makes are then tried on notes and rules that name a process but point at none of its steps.

The pass runs only where the reader struggles (SPLIT_MIN, ORPHAN_MIN): a reader that knows the wording is left alone.

    adapt(view)    view: the arm's folder for one company, as built by team5.solve.view
    python -m team5.alias    self-check
"""
import collections, re
from team5 import reader
from team5.job1 import rd, log_rows, repair_cache

MIN_TEXTS, PURITY, ENTITIES = 2, 0.9, 3
SPLIT_MIN = 0.15   # approved history groups whose names the reader labels in more than one way: 0 to 0.08 with known wording
ORPHAN_MIN = 0.10  # log labels with runs that no checklist step of their entity and process claims: 0 to 0.03 with known wording


def grams(text):
    w = re.findall(r"[a-z][a-z\-']*", text.lower())
    return {" ".join(w[i:i + n]) for n in (1, 2, 3) for i in range(len(w) - n + 1)}


def history_groups(view, chk):
    """Checklist names per approved history group. Empty when the arm has no approver context."""
    by = {s["src"]: s["name"] for s in chk}; groups = collections.defaultdict(list)
    for r in rd(f"{view}/context/approver/approved_job1.jsonl"):
        if r["src"] in by: groups[r["group"]].append(by[r["src"]])
    return list(groups.values())


def logged(view):
    """Runs per (entity, process, label) over every system's log."""
    runs = collections.Counter()
    for _, ent, pid, v in log_rows(view, rd(f"{view}/company.json")): runs[(ent, pid, reader.pair(str(v["activity"])))] += v["runs"] or 0
    return runs


def struggling(view, chk, groups):
    """True when this company's wording is new to the reader."""
    if groups: return sum(len({reader.pair(n) for n in names}) > 1 for names in groups) / len(groups) >= SPLIT_MIN
    claimed = collections.defaultdict(set)
    for s in chk: claimed[(s["entity"], s["pid"])].add(reader.pair(s["name"]))
    live = [k for k, n in logged(view).items() if n > 0 and None not in k[2]]
    return bool(live) and sum(k[2] not in claimed[k[:2]] for k in live) / len(live) >= ORPHAN_MIN


def confirmed(view, chk, groups):
    """{step text: (action, object)} for the texts whose label the company's records confirm."""
    conf, steps = {}, collections.defaultdict(set)
    for names in groups:
        votes = collections.Counter(p for n in names if None not in (p := reader.pair(n))).most_common(2)
        if not votes or (len(votes) > 1 and votes[0][1] == votes[1][1]) or (votes[0][1] < 2 and len(names) > 1): continue
        for n in names: conf[n] = votes[0][0]
    if not groups:
        agree = collections.defaultdict(set)
        for s in chk: agree[(s["pid"], reader.pair(s["name"]))].add(s["entity"])
        conf = {s["name"]: p for s in chk if None not in (p := reader.pair(s["name"])) and len(agree[(s["pid"], p)]) >= ENTITIES}
    for s in chk:
        if s["name"] in conf: steps[(s["entity"], s["pid"])].add(conf[s["name"]])
    for _, ent, pid, v in log_rows(view, rd(f"{view}/company.json")):
        p = reader.pair(str(v["activity"]))
        if p in steps[(ent, pid)]: conf.setdefault(str(v["activity"]), p)
    return conf


def learn(conf):
    """Aliases from confirmed texts: ({words: action}, {words: object}). An alias always carries its label, in at least
    MIN_TEXTS texts, next to more than one label of the other kind."""
    act, obj = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for text, (a, o) in conf.items():
        for g in grams(text): act[g][a] += 1; obj[g][o] += 1
    A, O = {}, {}
    for g in act:
        n = sum(act[g].values()); (a, na), (o, no) = act[g].most_common(1)[0], obj[g].most_common(1)[0]
        if n < MIN_TEXTS: continue
        if na / n >= PURITY and len(obj[g]) >= 2 and no / n < PURITY: A[g] = a
        if no / n >= PURITY and len(act[g]) >= 2 and na / n < PURITY: O[g] = o
    return A, O


def apply(A, O, texts):
    """Relabel each step text that holds aliases for exactly one action or one object."""
    for text in texts:
        a, o = reader.pair(text); gs = grams(text)
        acts, objs = {A[g] for g in gs if g in A}, {O[g] for g in gs if g in O}
        a2, o2 = acts.pop() if len(acts) == 1 else a, objs.pop() if len(objs) == 1 else o
        if (a2, o2) != (a, o) and a2 and o2: reader.CACHE[("STEP", text)] = f"{a2}|{o2}"


def relabel_steps(view, chk, groups, texts):
    for _ in range(2):
        conf = confirmed(view, chk, groups)
        for t, p in conf.items(): reader.CACHE[("STEP", t)] = "|".join(p)
        apply(*learn(conf), texts - set(conf))


def relabel_notes(view, chk, swaps_a, swaps_o):
    """A note or rule that names a process but none of its steps: try the swaps the step texts needed, and take the
    swapped label when exactly one is a step of that process."""
    names = sorted(((p["name"].lower(), p["pid"]) for p in rd(f"{view}/processes.jsonl")), key=lambda x: -len(x[0]))
    steps = collections.defaultdict(set)
    for s in chk: steps[s["pid"]].add(reader.pair(s["name"]))
    for (task, text), label in list(reader.CACHE.items()):
        head, *step = label.split("|")
        if task not in ("NOTE", "RULE") or head not in reader.STEP_HEADS or head == "noteonly" or len(step) != 2: continue
        pid = next((pid for n, pid in names if n in text.lower()), None); a, o = step
        if not pid or (a, o) in steps[pid]: continue
        swapped = {(x, y) for x in {a} | swaps_a[a] for y in {o} | swaps_o[o]} & steps[pid]
        if len(swapped) == 1: reader.CACHE[(task, text)] = "|".join((head, *swapped.pop()))


def adapt(view):
    """Rewrite the reader cache for one company where its own records show the reader does not know the wording."""
    chk = rd(f"{view}/checklists.jsonl"); groups = history_groups(view, chk)
    if not struggling(view, chk, groups): return
    texts = {s["name"] for s in chk} | {str(v["activity"]) for *_, v in log_rows(view, rd(f"{view}/company.json"))}
    before = {t: reader.pair(t) for t in texts}
    relabel_steps(view, chk, groups, texts); repair_cache(view); repair_cache(view); relabel_steps(view, chk, groups, texts); repair_cache(view)
    swaps_a, swaps_o = collections.defaultdict(set), collections.defaultdict(set)
    for t, (a, o) in before.items():
        a2, o2 = reader.pair(t)
        if a and a2 and a != a2: swaps_a[a].add(a2)
        if o and o2 and o != o2: swaps_o[o].add(o2)
    relabel_notes(view, chk, swaps_a, swaps_o)


if __name__ == "__main__":
    A, O = learn({"zorb the invoice": ("verify", "invoice"), "zorb the contract": ("verify", "contract"),
                  "log the invoice": ("record", "invoice"), "log each contract": ("record", "contract")})
    assert A["zorb"] == "verify" and O["invoice"] == "invoice" and "the" not in {**A, **O}, (A, O)
    reader.CACHE[("STEP", "zorb the payment")] = "assess|payment"
    apply(A, O, ["zorb the payment"])
    assert reader.CACHE[("STEP", "zorb the payment")] == "verify|payment"
    print("ok")
