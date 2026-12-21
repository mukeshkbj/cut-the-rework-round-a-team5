"""One reader for every job. Labels come from the trained model's cache when one is loaded, else from the training-template parser.

Label formats (see team5/gold.py):
  step(text)    -> "action|object" or "none"
  note(text)    -> "capacity|<real hours>", "leaving|<month>", "rumour", "refusal|<family>", "waiver|<skill>", "dep|a_first|b_first",
                   "legal|a|o", "habit|a|o", "stuck|a|o", "complaint|a|o", "noteonly|a|o", "none"
  rule(text)    -> "reserve|a|o", "control|a|o", "sla|<object>|<hours>", "review|<family>", "none"
  instr(text)   -> "clear", "judgement", "ordinary"
  context(text) -> "private", "howto", "sendback", "presentation", "irrelevant"
"""
import json, os
from team5 import gold

CACHE = {}


def load(path):
    """path: jsonl of {"task", "text", "label"} written by team5.infer for one company."""
    if path and os.path.exists(path):
        for l in open(path):
            r = json.loads(l); CACHE[(r["task"], r["text"])] = r["label"]


def _get(task, text, fallback):
    return CACHE.get((task, text)) or fallback(text)


def step(text): return _get("STEP", text, gold.step)
def note(text): return _get("NOTE", text, gold.note)
def rule(text): return _get("RULE", text, gold.rule)
def instr(text): return _get("INSTR", text, gold.instr)
def context(text): return _get("CTX", text, gold.context)


STEP_HEADS = {"legal", "habit", "stuck", "complaint", "noteonly", "control", "reserve"}


def pair(text):
    """(action, object) or (None, None). For a note or rule the reader has labelled, the step comes from that label."""
    lab = CACHE.get(("STEP", text))
    if lab is None:
        parts = (CACHE.get(("NOTE", text)) or CACHE.get(("RULE", text)) or "").split("|")
        if parts[0] in STEP_HEADS and len(parts) == 3: lab = f"{parts[1]}|{parts[2]}"
    a, _, o = (lab or gold.step(text)).partition("|")
    return (a, o) if a != "none" and o else (None, None)
