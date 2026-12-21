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


V = json.load(open(os.path.join(os.path.dirname(__file__), "..", "baselines", "train_vocab.json")))
ACTS, OBJS = set(V["act"].values()), set(V["obj"].values())
FAMS = {"intake", "verification", "data_entry", "calculation", "approval", "communication", "reconciliation", "scheduling", "exception_handling"}
RULE_HEADS, NOTE_HEADS = {"control", "reserve"}, {"legal", "habit", "stuck", "complaint", "noteonly"}
STEP_HEADS = RULE_HEADS | NOTE_HEADS


def grammar():
    """One regular expression per task that matches exactly the labels valid() accepts, for constrained decoding."""
    ao = f"(({'|'.join(sorted(ACTS))})\\|({'|'.join(sorted(OBJS))})|none\\|)"
    head = lambda hs: f"({'|'.join(hs)})\\|({ao}|none)"
    return {"STEP": f"none|{ao}", "INSTR": "clear|judgement|ordinary", "CTX": "private|howto|sendback|presentation|irrelevant",
            "NOTE": f"(capacity|leaving)\\|[0-9]+|rumour|none|dep\\|(a_first|b_first)|(refusal|waiver)\\|({'|'.join(sorted(FAMS))})|{head(sorted(NOTE_HEADS))}",
            "RULE": f"none|sla\\|({'|'.join(sorted(OBJS))})\\|[0-9]+|review\\|[a-z_ ]+|{head(sorted(RULE_HEADS))}"}


def valid(task, label):
    """True when a model label has its task's format; anything else falls back to the template parser."""
    p = label.split("|"); ao = lambda a, o: (a in ACTS and o in OBJS) or (a == "none" and o == "")
    if task == "STEP": return label == "none" or (len(p) == 2 and ao(*p))
    if task == "INSTR": return label in ("clear", "judgement", "ordinary")
    if task == "CTX": return label in ("private", "howto", "sendback", "presentation", "irrelevant")
    if p[0] in (NOTE_HEADS if task == "NOTE" else RULE_HEADS): return len(p) == 3 and ao(p[1], p[2]) or p[1:] == ["none"]
    if task == "NOTE":
        return (p[0] in ("capacity", "leaving") and len(p) == 2 and p[1].isdigit()) or label in ("rumour", "none", "dep|a_first", "dep|b_first") \
            or (p[0] in ("refusal", "waiver") and len(p) == 2 and bool(p[1]))
    return label == "none" or (p[0] == "sla" and len(p) == 3 and p[2].isdigit()) or (p[0] == "review" and len(p) == 2)


def load(path):
    """path: jsonl of {"task", "text", "label"} written by team5.infer for one company. Labels of the wrong shape are dropped."""
    if path and os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if valid(r["task"], r["label"]): CACHE[(r["task"], r["text"])] = r["label"]


def _get(task, text, fallback):
    return CACHE.get((task, text)) or fallback(text)


def step(text): return _get("STEP", text, gold.step)
def note(text): return _get("NOTE", text, gold.note)
def rule(text): return _get("RULE", text, gold.rule)
def instr(text): return _get("INSTR", text, gold.instr)
def context(text): return _get("CTX", text, gold.context)


def pair(text):
    """(action, object) or (None, None). For a note or rule the reader has labelled, the step comes from that label."""
    lab = CACHE.get(("STEP", text))
    if lab is None:
        parts = (CACHE.get(("NOTE", text)) or CACHE.get(("RULE", text)) or "").split("|")
        if parts[0] in STEP_HEADS and len(parts) == 3: lab = f"{parts[1]}|{parts[2]}"
    a, _, o = (lab or gold.step(text)).partition("|")
    return (a, o) if a != "none" and o else (None, None)
