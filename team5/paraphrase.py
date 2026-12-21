"""Paraphrase training rows with a local open model so the reader sees wording beyond the training templates.
Labels are copied from the source row; a paraphrase is kept only if every number and capitalised name survives.

python -m team5.paraphrase --n 3000
"""
import argparse, json, random, re, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ASK = {"STEP": "Rewrite this short work-step name with different everyday words for the verb and the thing (synonyms, idioms or British phrasing). Keep it short.",
       "NOTE": "Rewrite this workplace message in a very different way: new words, a different sentence order (for example put the second fact first), casual or formal tone. Keep every name, number, month and request id exactly. Keep the meaning.",
       "RULE": "Rewrite this company rule in different wording. Keep rule numbers, names and the meaning exactly.",
       "INSTR": "Rewrite this work instruction in different wording with the same meaning.",
       "CTX": "Rewrite this note in different wording with the same meaning. Keep names exactly."}


def chat(url, model, system, text):
    body = json.dumps({"model": model, "temperature": 0.9, "max_tokens": 120,
                       "messages": [{"role": "system", "content": system + " Reply with the rewrite only."}, {"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(url + "/chat/completions", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"].strip().strip('"')


def keeps(src, out):
    must = set(re.findall(r"\d+(?:\.\d+)?|RQ\d+|\bE\d\b|\([a-z][a-z\- ]+\)", src)) | set(re.findall(r"(?<![.!?] )(?<!^)\b[A-Z][a-z]+ [A-Z][a-z]+\b", src))
    return out and out != src and "\n" not in out and all(m in out for m in must)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=3000); ap.add_argument("--data", default="out/reader_data")
    ap.add_argument("--url", default="http://localhost:11434/v1"); ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--heads", default="", help="only these note/rule label heads, comma-separated"); ap.add_argument("--out", default="para.jsonl")
    a = ap.parse_args(); rnd = random.Random(1)
    rows = [json.loads(l) for l in open(f"{a.data}/train.jsonl")]
    by = defaultdict(list)
    heads = set(filter(None, a.heads.split(",")))
    for r in rows:
        if not heads or r["label"].split("|")[0] in heads: by[(r["task"], r["label"].split("|")[0])].append(r)
    per = max(1, a.n // len(by)); pick = [x for k in sorted(by) for x in rnd.sample(by[k], min(per, len(by[k])))]
    def one(r):
        try: return r, chat(a.url, a.model, ASK[r["task"]], r["text"])
        except Exception: return r, None
    kept = 0
    with ThreadPoolExecutor(4) as ex, open(f"{a.data}/{a.out}", "w") as f:
        for i, (r, out) in enumerate(ex.map(one, pick)):
            if keeps(r["text"], out): kept += 1; f.write(json.dumps({**r, "text": out, "src_text": r["text"]}) + "\n"); f.flush()
            if i % 200 == 0: print(i, len(pick), kept, flush=True)
    print("done", len(pick), kept)


if __name__ == "__main__":
    main()
