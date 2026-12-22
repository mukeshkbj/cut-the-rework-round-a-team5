"""Choose between readers on reworded practice texts, with no hidden data.

Practice texts share the training wording, so every reader scores the same on them. Here two local models that wrote none of the
training paraphrases reword the practice texts the reader is asked about, and each reader labels the same rewordings under the
task grammar. Only the kind and value count: the company dictionary sets the step.

    python -m team5.reread write                              reword data/dev (Ollama)
    uv run --with mlx-lm --with regex python -m team5.reread read v2=<model path> v3=<model path>:short
    python -m team5.reread compare v2 v3
"""
import collections, glob, json, math, os, random, sys, urllib.request
from team5 import patterns
from team5.dataset import PROMPT, texts
from team5.lexicon import Lexicon
from team5.paraphrase import ASK, keeps
from team5.reader import STEP_HEADS, grammar
from team5.texts import company_texts

FILE, OUT, WRITERS, PER = "team5/reworded_texts.jsonl", "out/reread", ("gpt-oss:20b", "qwen3.5:9b"), 3


def fact(label):
    parts = label.split("|")
    return parts[0] if parts[0] in STEP_HEADS else "|".join(parts[::2] if parts[0] == "sla" else parts)


def reworded(model, task, text):
    body = {"model": model, "stream": False, "think": "low" if model.startswith("gpt-oss") else False, "options": {"temperature": 0.9, "seed": 1},
            "messages": [{"role": "system", "content": ASK[task] + " Reply with the rewrite only."}, {"role": "user", "content": text}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["message"]["content"].replace("**", "").strip().strip('"')


def write():
    by = collections.defaultdict(list)
    for co in sorted(glob.glob("data/dev/*")):
        truth = {(t, x): label for t, x, label in texts(co)}; asked = {(r[0], r[1]) for r in company_texts(co)}
        shape = {(t, x): s for (t, s), xs in patterns.groups(co, Lexicon(co)) for x in xs}
        for k in sorted(asked & set(truth)): by[(k[0], shape.get(k, k[1]), fact(truth[k]).split("|")[0])].append((*k, truth[k]))
    rnd = random.Random(1); pick = [x for k in sorted(by) for x in rnd.sample(by[k], min(PER, len(by[k])))]; kept = 0
    with open(FILE, "w") as f:
        for model in WRITERS:
            for task, text, label in pick:
                new = reworded(model, task, text)
                if keeps(text, new): kept += 1; f.write(json.dumps({"task": task, "text": new, "label": label, "source": text, "writer": model}) + "\n"); f.flush()
    print(f"{len(by)} patterns, {len(pick)} texts, {kept} rewordings kept of {len(pick) * len(WRITERS)}")


def read(readers):
    import regex, mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    rows = [json.loads(l) for l in open(FILE)]; rules = {t: regex.compile(g) for t, g in grammar().items()}; os.makedirs(OUT, exist_ok=True)
    for spec in readers:
        name, path = spec.split("=", 1); short = path.endswith(":short"); model, tok = load(path.removesuffix(":short"))
        with open(f"{OUT}/{name}.jsonl", "w") as f:
            for r in rows:
                chat = [{"role": "system", "content": PROMPT[r["task"]]}, {"role": "user", "content": r["text"]}]
                ids = tok.encode(f"{r['task'][0]} {r['text']}\n") if short else tok.apply_chat_template(chat, add_generation_prompt=True)
                cache, done, step, rule = make_prompt_cache(model), [], mx.array([ids]), rules[r["task"]]
                while len(done) < 24:
                    logits = model(step, cache=cache)[0, -1]
                    for t in mx.argsort(-logits)[:2000].tolist():
                        if t in tok.eos_token_ids:
                            if rule.fullmatch(tok.decode(done)): break
                        elif rule.fullmatch(tok.decode(done + [t]), partial=True): break
                    if t in tok.eos_token_ids: break
                    done.append(t); step = mx.array([[t]])
                f.write(json.dumps({**r, "read": tok.decode(done)}) + "\n")
        print(name, len(rows), flush=True)


def compare(names):
    got = {n: [json.loads(l) for l in open(f"{OUT}/{n}.jsonl")] for n in names}
    right = {n: [fact(r["read"]) == fact(r["label"]) for r in rs] for n, rs in got.items()}; rows = got[names[0]]
    for n in names:
        by = collections.defaultdict(list)
        for r, ok in zip(rows, right[n]): by[r["task"]].append(ok); by[r["writer"]].append(ok)
        print(f"{n:8} {sum(right[n])}/{len(rows)} {sum(right[n]) / len(rows):.1%}  " + "  ".join(f"{k} {sum(v)}/{len(v)}" for k, v in sorted(by.items())))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = sum(p > q for p, q in zip(right[a], right[b])), sum(q > p for p, q in zip(right[a], right[b])); n = x + y
            p = min(1, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)
            print(f"{a} right where {b} is wrong: {x}; the reverse: {y}; sign test p = {p:.4f}")


if __name__ == "__main__": write() if sys.argv[1] == "write" else read(sys.argv[2:]) if sys.argv[1] == "read" else compare(sys.argv[2:])
