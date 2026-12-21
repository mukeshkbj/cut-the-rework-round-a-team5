"""New words for the reader's 18 actions and 20 objects, from two local open models that see only the training words.

One model suggests words for a class. A second model, shown the word and every class, must pick the same class. A word that
is suggested for two classes, or that the training vocabulary already holds, is dropped.

python -m team5.step_words --out team5/step_words.json
"""
import argparse, json, random, re, urllib.request
from collections import defaultdict

V = json.load(open("baselines/train_vocab.json"))
STYLES = ("plain office English", "informal British workplace speech, including phrasal verbs", "formal or back-office jargon",
          "the words staff in hospitals, banks, insurers and public offices use")
THING = {"act": "verb or short phrasal verb", "obj": "noun or short noun phrase, singular"}


def ask(url, model, prompt, schema, think):
    body = {"model": model, "stream": False, "think": think, "format": schema, "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0.7 if think else 0, "num_predict": 6000, "seed": 1}}
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(json.load(urllib.request.urlopen(req, timeout=600))["message"]["content"])


def seeds(kind):
    by = defaultdict(list)
    for w, c in V[kind].items(): by[c].append(w)
    return {c: ws[::2] if kind == "act" else ws for c, ws in by.items()}


def suggest(a, kind, words, style):
    item = {"type": "object", "properties": {"word": {"type": "string"}, "ing": {"type": "string"}}, "required": ["word", "ing"]}
    prompt = (f"A work step is named with a verb and a thing, such as 'check the invoice'. These all mean the same {'action' if kind == 'act' else 'thing'}: "
              f"{', '.join(words)}. List 12 different other ways to say it in {style}. Each is a {THING[kind]}, at most three words, with no article. ")
    prompt += "The verb must read naturally right before a thing. Give its -ing form too." if kind == "act" else "Repeat the word in the ing field."
    out = ask(a.url, a.proposer, prompt, {"type": "object", "properties": {"items": {"type": "array", "items": item}}, "required": ["items"]}, "low")
    return [tuple(x[k].strip().lower().replace("\u2011", "-") for k in ("word", "ing")) for x in out["items"]]


def clean(kind, word, ing):
    ok = lambda w: re.fullmatch(r"[a-z][a-z\-]*( [a-z\-]+){0,2}", w) and not re.search(r"\b(the|a|an)\b", w)
    return ok(word) and word not in V[kind] and (kind == "obj" or (ok(ing) and ing.split()[0].endswith("ing") and ing != word))


def check(a, kind, word, classes):
    order = sorted(classes); random.Random(word).shuffle(order)
    lines = "\n".join(f"- {c}: {', '.join(classes[c])}" for c in order)
    prompt = (f"In a work-step name, the {'action' if kind == 'act' else 'thing'} is '{word}'. Which one group does it belong to?\n{lines}\n"
              "Answer 'unclear' if it fits none of them, or fits two of them about equally well.")
    return ask(a.url, a.checker, prompt, {"type": "object", "properties": {"group": {"enum": order + ["unclear"]}}, "required": ["group"]}, False)["group"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://localhost:11434"); ap.add_argument("--out", default="team5/step_words.json")
    ap.add_argument("--proposer", default="gpt-oss:20b"); ap.add_argument("--checker", default="qwen3.5:9b")
    a = ap.parse_args(); out = {}; raw = {k: defaultdict(dict) for k in ("act", "obj")}
    for kind in raw:
        for c, words in seeds(kind).items():
            for style in STYLES:
                try: got = suggest(a, kind, words, style)
                except Exception as e: print("skip", c, style, type(e).__name__, flush=True); continue
                raw[kind][c].update((w, i) for w, i in got if clean(kind, w, i))
            print(kind, c, len(raw[kind][c]), flush=True)
    for kind, by in raw.items():
        classes = seeds(kind); owners = defaultdict(set)
        for c, ws in by.items():
            for w in ws: owners[w].add(c)
        out[kind] = {c: [[w, i] if kind == "act" else w for w, i in sorted(ws.items()) if len(owners[w]) == 1 and check(a, kind, w, classes) == c] for c, ws in by.items()}
        print(kind, "suggested", len(owners), "kept", sum(map(len, out[kind].values())), {c: len(ws) for c, ws in out[kind].items()}, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
