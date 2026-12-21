# /// script
# dependencies = ["trl==0.24.0", "peft==0.17.1", "transformers==4.57.1", "datasets==4.2.0", "accelerate==1.10.1", "huggingface_hub"]
# ///
"""LoRA-train the reader on an HF Jobs L4, then score it and the untrained base on the held-out sets.

Env: BASE (e.g. Qwen/Qwen2.5-1.5B-Instruct), DATA_REPO (private dataset with train/val jsonl), OUT_REPO (private model repo),
EPOCHS, RANK, LR, EVAL_N, FORMAT (chat or short: '<task letter> <text>\n' with no chat template). Results go to DATA_REPO/results/<tag>.json.
"""
import json, os, random, time, torch
from collections import defaultdict
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE, DATA, OUT = os.environ["BASE"], os.environ["DATA_REPO"], os.environ["OUT_REPO"]
EPOCHS, RANK, LR, EVAL_N = float(os.getenv("EPOCHS", 1)), int(os.getenv("RANK", 16)), float(os.getenv("LR", 1e-4)), int(os.getenv("EVAL_N", 1500))
TAG = os.getenv("TAG", OUT.split("/")[-1]); api = HfApi(); SHORT = os.getenv("FORMAT") == "short"


def load(name):
    try: p = hf_hub_download(DATA, name, repo_type="dataset")
    except Exception: return []
    return [json.loads(l) for l in open(p)]


def msgs(r): return [{"role": "system", "content": r["prompt"]}, {"role": "user", "content": r["text"]}]
def short(r): return f"{r['task'][0]} {r['text']}\n"
def prompt_text(r): return short(r) if SHORT else tok.apply_chat_template(msgs(r), tokenize=False, add_generation_prompt=True)


tok = AutoTokenizer.from_pretrained(BASE); tok.padding_side = "left"
rows = load(os.getenv("TRAIN_FILE", "train.jsonl")) + [r for f in os.getenv("EXTRA", "para.jsonl").split(",") for r in load(f)]; random.Random(0).shuffle(rows)
ds = Dataset.from_list([{"prompt": short(r), "completion": r["label"] + tok.eos_token} if SHORT else {"prompt": msgs(r), "completion": [{"role": "assistant", "content": r["label"]}]} for r in rows])
val = {s: random.Random(1).sample(v, min(EVAL_N, len(v))) for s in ("val_synonym", "val_phrasing", "val_company") if (v := load(f"{s}.jsonl"))}


@torch.no_grad()
def evaluate(model, tag):
    model.eval(); out = {}
    for split, rs in val.items():
        hits, by = 0, defaultdict(lambda: [0, 0]); t0 = time.time()
        for i in range(0, len(rs), 64):
            b = rs[i:i + 64]
            enc = tok([prompt_text(r) for r in b], return_tensors="pt", padding=True).to(model.device)
            gen = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
            for r, g in zip(b, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                ok = g.strip() == r["label"]; hits += ok; k = f"{r['task']}:{r['label'].split('|')[0]}"; by[k][0] += ok; by[k][1] += 1
        out[split] = {"acc": hits / len(rs), "n": len(rs), "secs": round(time.time() - t0), "by": {k: round(a / n, 3) for k, (a, n) in sorted(by.items())}}
        print(tag, split, out[split]["acc"], flush=True)
    return out


res = {"format": "short" if SHORT else "chat", "base": BASE, "epochs": EPOCHS, "rank": RANK, "lr": LR, "n_train": len(rows)}
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda")
res["untrained"] = evaluate(base, "untrained")
t0 = time.time()
cfg = SFTConfig(output_dir="ckpt", num_train_epochs=EPOCHS, per_device_train_batch_size=16, gradient_accumulation_steps=2, learning_rate=LR,
                lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=True, logging_steps=50, save_strategy="no", report_to=[], max_length=320)
tr = SFTTrainer(model=base, args=cfg, train_dataset=ds, processing_class=tok,
                peft_config=LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))
tr.train(); res["train_secs"] = round(time.time() - t0)
model = tr.model.merge_and_unload()
res["trained"] = evaluate(model, "trained")
api.create_repo(OUT, private=True, exist_ok=True); model.save_pretrained("merged"); tok.save_pretrained("merged")
api.upload_folder(folder_path="merged", repo_id=OUT)
open("res.json", "w").write(json.dumps(res, indent=1)); api.upload_file(path_or_fileobj="res.json", path_in_repo=f"results/{TAG}.json", repo_id=DATA, repo_type="dataset")
print(json.dumps({k: v for k, v in res.items() if k not in ("untrained", "trained")}), json.dumps({s: res["trained"][s]["acc"] for s in res["trained"]}))
