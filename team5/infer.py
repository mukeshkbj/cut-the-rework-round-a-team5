"""Read every company's texts with the trained reader on the local GPU (vLLM), then write labels/<company>.jsonl and cost.json.
Each label is constrained to its task's grammar.

python -m team5.infer --model mukeshkbj/ctr2-reader-1.5b-v2 --sets data/round_a --out out/labels/v2
"""
import argparse, glob, json, os, time
from team5.texts import company_texts
from team5.reader import grammar
from team5.dataset import PROMPT


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--sets", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, dtype="bfloat16", max_model_len=512, gpu_memory_utilization=0.85, enable_prefix_caching=True); tok = llm.get_tokenizer()
    try:
        from vllm.sampling_params import StructuredOutputsParams
        constrained = lambda g: SamplingParams(temperature=0, max_tokens=24, structured_outputs=StructuredOutputsParams(regex=g))
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        constrained = lambda g: SamplingParams(temperature=0, max_tokens=24, guided_decoding=GuidedDecodingParams(regex=g))
    sp = {t: constrained(g) for t, g in grammar().items()}; os.makedirs(a.out, exist_ok=True); cost = {}
    for co in sorted(c for s in a.sets for c in glob.glob(f"{s}/*")):
        rows = company_texts(co); name = os.path.basename(co)
        t0 = time.time(); outs = llm.generate([tok.apply_chat_template([{"role": "system", "content": PROMPT[t]}, {"role": "user", "content": x}], tokenize=False, add_generation_prompt=True) for t, x in rows], [sp[t] for t, _ in rows]); secs = time.time() - t0
        with open(f"{a.out}/{name}.jsonl", "w") as f:
            for (t, x), o in zip(rows, outs): f.write(json.dumps({"task": t, "text": x, "label": o.outputs[0].text.strip()}) + "\n")
        cost[name] = {"texts": len(rows), "secs": round(secs, 1), "tokens_in": sum(len(o.prompt_token_ids) for o in outs), "tokens_out": sum(len(o.outputs[0].token_ids) for o in outs)}
        print(name, cost[name], flush=True)
    json.dump(cost, open(f"{a.out}/cost.json", "w"), indent=1)


if __name__ == "__main__":
    main()
