"""A company's own dictionary of step words, worked out from its checklists and logs alone.

Objects: a step's instruction names the same thing as its name, often in another word, so the two words mean one object.
Actions: with the object known, two verbs that stand for the only step on that object in one entity and process, in the
checklist and in the log or in the checklists of two entities, usually mean one action. The verbs are merged by the
strength of these links until one group per action of the closed set is left. Objects are merged the same way. Each group
takes the class most of its known words have; the reader names a group the training vocabulary does not know.

    adapt(view)    write the dictionary's labels to the reader cache; False when the records do not give a full dictionary
    python -m team5.lexicon --sets data/train data/dev    compare the dictionary with the training-template parser
"""
import argparse, collections, glob, itertools, math, re
from team5 import reader
from team5.gold import INSTRUCTIONS
from team5.job1 import rd, log_rows

SLOT = [re.compile("(.+?)".join(map(re.escape, t.split("{}")))) for t in INSTRUCTIONS]
MIN_READ = 0.99   # share of step names and log labels the dictionary must read before it replaces the reader
either = lambda words: "|".join(sorted(map(re.escape, words), key=len, reverse=True))
pattern = lambda words: re.compile(rf"(?<!\w)({either(words)})(?!\w)", re.I)


def thing_links(chk):
    """How often two words name the object of one step, one in its name and one in its instruction."""
    slots = {s["src"]: m[1].lower() for s in chk for p in SLOT if (m := p.fullmatch(s["instruction"]))}
    if not slots: return set(), {}
    find, link = pattern(set(slots.values())), collections.Counter()
    for s in chk:
        for w in (found := {m[1].lower() for m in find.finditer(s["name"])}) if s["src"] in slots else ():
            if w != slots[s["src"]]: link[frozenset((w, slots[s["src"]]))] += 1 / len(found)
    return set(slots.values()), link


def verb_links(names, logs):
    """How often two verbs stand for the same step, over the entities and processes where an object has a single step."""
    step, log, link = collections.defaultdict(list), collections.defaultdict(set), collections.Counter()
    for e, p, v, o in names: step[(e, p, o)].append(v)
    for e, p, v, o in logs: log[(e, p, o)].add(v)
    peers = collections.defaultdict(list)
    for (e, p, o), vs in step.items():
        if len(vs) > 1: continue
        peers[(p, o)].append(vs[0])
        for l in log[(e, p, o)] - {vs[0]}: link[frozenset((vs[0], l))] += 1 / len(log[(e, p, o)])
    for vs in peers.values():
        for x, y in itertools.combinations(vs, 2):
            if x != y: link[frozenset((x, y))] += 1 / len(vs)
    return link


def merge(words, link, k):
    """Average-link merging down to k groups."""
    degree = collections.Counter()
    for pair, w in link.items():
        for v in pair: degree[v] += w
    sim = {pair: w / math.sqrt(math.prod(degree[v] for v in pair)) for pair, w in link.items()}
    groups = [{w} for w in sorted(words)]
    near = lambda ij: sum(sim.get(frozenset((u, v)), 0) for u in groups[ij[0]] for v in groups[ij[1]]) / (len(groups[ij[0]]) * len(groups[ij[1]]))
    while len(groups) > k:
        i, j = max(itertools.combinations(range(len(groups)), 2), key=near)
        groups[i] |= groups.pop(j)
    return groups


def name_groups(groups, known, votes, classes):
    """{word: class}, one class per group: the strongest claim first, by known words and then by the reader's votes. A
    group nobody claims takes a class that is left, so its words still stand for one thing."""
    claim = {}
    for i, g in enumerate(groups):
        for w in g:
            if w in known: claim.setdefault((i, known[w]), [0, 0])[0] += 1
            for c, n in votes[w].items(): claim.setdefault((i, c), [0, 0])[1] += n
    out, used = {}, set()
    for (i, c), _ in sorted(claim.items(), key=lambda x: (-x[1][0], -x[1][1], x[0])):
        if i in out or c in used: continue
        out[i] = c; used.add(c)
    left = iter(sorted(classes - used))
    return {w: out[i] for i, g in enumerate(groups) if i in out or out.setdefault(i, next(left)) for w in g}


def ing(verb):
    """The -ing forms a verb can have; a phrasal verb changes its first word."""
    v, _, rest = verb.partition(" "); rest = rest and " " + rest
    forms = {v + "ing", v + v[-1] + "ing"} | ({v[:-1] + "ing"} if v.endswith("e") else set()) | ({v[:-2] + "ying"} if v.endswith("ie") else set())
    return {f + rest for f in forms}


class Lexicon:
    def __init__(self, view):
        chk, C = rd(f"{view}/checklists.jsonl"), rd(f"{view}/company.json")
        logs = [(e, p, str(r["activity"])) for _, e, p, r in log_rows(view, C)]
        self.names, self.labels, self.ok = {s["name"] for s in chk}, {t for *_, t in logs}, False
        words, link = thing_links(chk)
        if not words: return
        things = merge(words, link, len(reader.OBJS))
        self.thing = {w: i for i, g in enumerate(things) for w in g}; self.find_thing = pattern(self.thing)
        verb_of = {t: self.rest(t) for t in self.labels}
        verbs = {v for v in verb_of.values() if v}
        if not verbs: return
        self.find_verb = pattern(verbs)
        place = lambda t: ((m := self.find_verb.search(self.rest(t) or "")) and m[1], (m := self.object_in(t)) and self.thing[m[1].lower()])
        at = {t: place(t) for t in self.names | self.labels}
        rows = lambda it: [(e, p, *at[t]) for e, p, t in it if None not in at[t]]
        groups = merge(verbs, verb_links(rows((s["entity"], s["pid"], s["name"]) for s in chk), rows(logs)), len(reader.ACTS))
        va, vo = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
        for t in at:
            a, o = reader.pair(t); m = self.object_in(t)
            if a and at[t][0] and m: va[at[t][0]][a] += 1; vo[m[1].lower()][o] += 1
        self.act, self.obj = name_groups(groups, reader.V["act"], va, reader.ACTS), name_groups(things, reader.V["obj"], vo, reader.OBJS)
        self.unnamed = {w for g, known in [(g, reader.V["act"]) for g in groups] + [(g, reader.V["obj"]) for g in things] if not g & set(known) for w in g}
        self.step = {t: (self.act[v], self.obj[self.object_in(t)[1].lower()]) for t, (v, o) in at.items() if v and o is not None}
        self.ok = len(self.step) >= MIN_READ * len(at)
        forms = {f: a for v, a in self.act.items() for f in {v} | ing(v)}; self.form = forms
        V, T = either(forms), either(self.obj)
        self.near = re.compile(rf"(?<!\w)(?:(?P<v>{V}) (?:(?:the|each|an?) )?(?P<t>{T})|(?P<t2>{T}): (?P<v2>{V}))(?!\w)", re.I)

    def object_in(self, text):
        """The match for the object of a step text: first when punctuation follows it, as in 'invoice: check', else last."""
        found = list(self.find_thing.finditer(text))
        return found and (found[0] if found[0].start() == 0 and re.match(r"\s?[^\w\s]", text[found[0].end():]) else found[-1]) or None

    def rest(self, text):
        """The text without its object, punctuation and trailing article: the verb of a log label."""
        m = self.object_in(text)
        if not m: return None
        left = re.sub(r"[^a-z\-' ]", " ", (text[:m.start()] + " " + text[m.end():]).lower())
        return re.sub(r"\s+", " ", re.sub(r"\b(the|each|an?)\s*$", "", left.strip())).strip() or None

    def read(self, text):
        """(action, object) of the step a note or rule names, or None."""
        m = self.near.search(text)
        return m and (self.form[(m["v"] or m["v2"]).lower()], self.obj[(m["t"] or m["t2"]).lower()])


def adapt(view):
    from team5 import patterns
    lex = Lexicon(view)
    if not lex.ok: return False
    for t, p in lex.step.items(): reader.CACHE[("STEP", t)] = "|".join(p)
    patterns.settle(view, lex)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+", required=True)
    for co in sorted(c for s in ap.parse_args().sets for c in glob.glob(f"{s}/*")):
        reader.CACHE.clear(); lex = Lexicon(co)
        same = sum(p == reader.pair(t) for t, p in lex.step.items()) if lex.ok else 0
        notes = [r["text"] for f in ("notes", "rules") for r in rd(f"{co}/{f}.jsonl")]
        near = [(reader.pair(t), lex.read(t)) for t in notes] if lex.ok else []
        print(co, "full" if lex.ok else "none", "steps", len(lex.names | lex.labels), "same as parser", same, "| notes and rules read", sum(b is not None for _, b in near), "same", sum(a == b for a, b in near if b), flush=True)
