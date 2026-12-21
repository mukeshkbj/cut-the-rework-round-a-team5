# /// script
# dependencies = ["vllm==0.11.0", "transformers==4.57.1", "huggingface_hub"]
# ///
"""Read every company's texts with the trained reader on an L4 (vLLM, greedy). Writes labels plus token and time counts.

Env: MODEL (HF repo of the merged reader), DATA_REPO (dataset with texts/<company>.jsonl), TAG, FORMAT (chat or short), TEXTS (folder in DATA_REPO, default texts), GRAMMAR (set: constrain each label to
the task's grammar.json regex).
Output: DATA_REPO/labels/<TAG>/<company>.jsonl and labels/<TAG>/cost.json
"""
import json, os, time
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from vllm import LLM, SamplingParams

MODEL, DATA, TAG, TEXTS = os.environ["MODEL"], os.environ["DATA_REPO"], os.environ["TAG"], os.getenv("TEXTS", "texts")
api = HfApi(); src = snapshot_download(DATA, repo_type="dataset", allow_patterns=[f"{TEXTS}/*.jsonl"])
llm = LLM(MODEL, dtype="bfloat16", max_model_len=512, gpu_memory_utilization=0.85, enable_prefix_caching=True)
tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0, max_tokens=16)
if os.getenv("GRAMMAR"):
    try:
        from vllm.sampling_params import StructuredOutputsParams
        constrained = lambda g: SamplingParams(temperature=0, max_tokens=24, structured_outputs=StructuredOutputsParams(regex=g))
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        constrained = lambda g: SamplingParams(temperature=0, max_tokens=24, guided_decoding=GuidedDecodingParams(regex=g))
    SP = {t: constrained(g) for t, g in json.load(open(hf_hub_download(DATA, "grammar.json", repo_type="dataset"))).items()}
os.makedirs("labels", exist_ok=True); cost = {}
for f in sorted(os.listdir(f"{src}/{TEXTS}")):
    rows = [json.loads(l) for l in open(f"{src}/{TEXTS}/{f}")]
    prompts = [f"{r['task'][0]} {r['text']}\n" if os.getenv("FORMAT") == "short" else tok.apply_chat_template([{"role": "system", "content": r["prompt"]}, {"role": "user", "content": r["text"]}], tokenize=False, add_generation_prompt=True) for r in rows]
    t0 = time.time(); outs = llm.generate(prompts, [SP[r["task"]] for r in rows] if os.getenv("GRAMMAR") else sp); secs = time.time() - t0
    with open(f"labels/{f}", "w") as g:
        for r, o in zip(rows, outs): g.write(json.dumps({"task": r["task"], "text": r["text"], "label": o.outputs[0].text.strip()}) + "\n")
    cost[f[:-6]] = {"texts": len(rows), "secs": round(secs, 1), "tokens_in": sum(len(o.prompt_token_ids) for o in outs),
                    "tokens_out": sum(len(o.outputs[0].token_ids) for o in outs)}
    print(f, cost[f[:-6]], flush=True)
json.dump(cost, open("labels/cost.json", "w"), indent=1)
api.upload_folder(folder_path="labels", path_in_repo=f"labels/{TAG}", repo_id=DATA, repo_type="dataset")
