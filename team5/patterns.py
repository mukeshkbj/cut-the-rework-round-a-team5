"""One kind per sentence pattern: notes and rules that differ only in names, steps and numbers say the same kind of thing.

The reader labels each text alone. Here a company's texts are grouped by pattern (process, step, person, role and number
masked, filler sentences dropped) and every text of a pattern takes the pattern's most common kind. KINDS lists the kinds that
go with each set of masks in the training companies, so the reader only chooses where there is more than one.

    settle(view, lex)    rewrite the note and rule labels in the reader cache; lex is the company's Lexicon
"""
import collections, re
from team5 import reader
from team5.job1 import rd
from team5.lexicon import pattern

KINDS = {"NOTE": {"#": "capacity none", "#&^": "none", "#@": "leaving", "#^": "none", "#^§¶": "legal", "%": "none", "%&@": "none", "%§¶": "noteonly",
                  "&@": "none", "&@^~": "waiver", "@": "rumour none", "@^~": "waiver", "^": "none", "^§¶": "habit", "~": "refusal",
                  "§¶": "stuck complaint none", "¶": "dep"},
         "RULE": {"#": "sla", "#~": "sla", "#§": "sla", "#§¶": "reserve control", "%&~": "review"}}
VALUED = {"capacity", "leaving", "sla", "dep"}
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def masks(view, lex):
    C = rd(f"{view}/company.json"); fams = {f.replace("_", " ") for f in reader.FAMS} | reader.FAMS
    return [(pattern(p["name"] for p in rd(f"{view}/processes.jsonl")), "¶"), (lex.near, "§"), (pattern(p["name"] for p in rd(f"{view}/people.jsonl")), "@"),
            (pattern(r["title"] for r in C["roles"]), "%"), (pattern(d["name"] for d in C["depts"]), "&"), (pattern(fams), "~"),
            (re.compile(r"\b(RQ|E|D)\d+\b"), "^"), (re.compile(r"\b\w+ Rule\b"), "Rule"), (NUMBER, "#")]


def shapes(texts, hide):
    """{text: (pattern, the text without filler)}. A sentence is filler when notes with a step and notes without one both use it."""
    cut, seen = {}, collections.defaultdict(set)
    for t in texts:
        cut[t] = []
        for raw in re.split(r"(?<=[.!?])\s+", t):
            x = raw
            for p, mark in hide: x = p.sub(mark, x)
            cut[t].append((x.strip().lower(), raw))
        for s, _ in cut[t]: seen[s].add(any("§" in x for x, _ in cut[t]))
    kept = {t: [(s, raw) for s, raw in ss if len(seen[s]) == 1 or "§" in s or "¶" in s] for t, ss in cut.items()}
    return {t: (" ".join(s for s, _ in ss), " ".join(raw for _, raw in ss)) for t, ss in kept.items()}


def general(label, text):
    """The label with its number replaced by the number's place in the text, so that texts of one pattern can vote."""
    parts = label.split("|")
    if parts[0] in reader.STEP_HEADS or parts[0] in ("refusal", "waiver", "review"): return parts[0]
    nums = NUMBER.findall(text)
    if parts[0] in ("capacity", "leaving", "sla"): return f"{parts[0]}|{nums.index(parts[-1])}" if parts[-1] in nums else parts[0]
    return label


def specific(kind, text, label, step, thing):
    """A text's own label for its pattern's kind; its old label when the text does not give the needed value."""
    head, _, at = kind.partition("|"); nums = NUMBER.findall(text)
    if head in reader.STEP_HEADS: return "|".join((head, *step)) if step else label
    if head in ("refusal", "waiver", "review"):
        fam = {f for f in reader.FAMS if re.search(rf"\b{f.replace('_', '[ _]')}\b", text, re.I)}
        return f"{head}|{fam.pop()}" if len(fam) == 1 else label
    if head in ("capacity", "leaving", "sla"):
        if not at or int(at) >= len(nums) or (head == "sla" and not thing): return label
        return "|".join((head, *([thing] if head == "sla" else []), nums[int(at)]))
    return kind


def groups(view, lex):
    """Yield ((task, pattern), texts) for the company's notes, rules and instructions."""
    from team5.texts import all_texts
    texts = collections.defaultdict(list); hide = masks(view, lex)
    for task, t in sorted(all_texts(view)): texts[task].append(t)
    for task in ("NOTE", "RULE"):
        by = collections.defaultdict(list)
        for t, (shape, _) in shapes(texts[task], hide).items(): by[shape].append(t)
        for shape, ts in by.items(): yield (task, shape), ts
    by = collections.defaultdict(list)
    for t in texts["INSTR"]: by[lex.find_thing.sub("§", t)].append(t)
    for shape, ts in by.items(): yield ("INSTR", shape), ts


def allowed(task, shape):
    """The kinds a pattern can have by its masks; empty for a set of masks the training companies do not hold."""
    return KINDS[task].get("".join(sorted(set(shape) & set("§¶@#~%&^"))), "").split() if task in KINDS else []


def settle(view, lex):
    listed = collections.defaultdict(set); hide = masks(view, lex)
    for s in rd(f"{view}/checklists.jsonl"): listed[s["pid"]].add(lex.step.get(s["name"]))
    procs = {p["name"].lower(): p["pid"] for p in rd(f"{view}/processes.jsonl")}; by = list(groups(view, lex)); core = {}
    for task in KINDS: core.update({t: raw for t, (_, raw) in shapes([t for (k, _), ts in by if k == task for t in ts], hide).items()})
    for (task, shape), texts in by:
        labels = {t: reader.CACHE[(task, t)] for t in texts if (task, t) in reader.CACHE}
        if task == "INSTR":
            if votes := collections.Counter(labels.values()): reader.CACHE.update({(task, t): max(sorted(votes), key=votes.get) for t in texts})
            continue
        kinds = allowed(task, shape); plain = {t: hide[0][0].sub("¶", t) for t in texts}; step = {t: lex.read(x) for t, x in plain.items()}
        if "none" in kinds and "stuck" in kinds and labels:
            off = sum(step[t] not in listed[procs[hide[0][0].search(t)[1].lower()]] for t in texts) / len(texts)
            kinds = ["none"] if off > .5 else ["stuck", "complaint"]
        votes = collections.Counter(k for t, l in labels.items() if (k := general(l, core[t])).split("|")[0] in kinds or not kinds)
        if not votes and len(kinds) == 1 and kinds[0] not in VALUED: votes[kinds[0]] = 1
        if not votes: continue
        kind = max(sorted(votes), key=votes.get)
        for t in texts:
            things = {lex.obj[w.lower()] for w in lex.find_thing.findall(plain[t])}
            if label := specific(kind, core[t], labels.get(t), step[t], things.pop() if len(things) == 1 else None): reader.CACHE[(task, t)] = label
