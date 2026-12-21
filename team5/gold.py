"""Gold labels for training text, from the training templates. Train/dev only: the reader learns to reproduce these."""
import re
from baselines.plain_code import ACTS, OBJS, V, parse

NUM = r"(\d+(?:\.\d+)?)"


_act, _obj = "|".join(map(re.escape, ACTS)), "|".join(map(re.escape, OBJS))
STEP = re.compile(rf"\b(?:(?P<a1>{_act}) (?:(?:the|each|an?) )?(?P<o1>{_obj})|(?P<o2>{_obj}): (?P<a2>{_act}))\b", re.I)


def step(text):
    """The verb and thing that stand together; a process name in the text can hold other step words."""
    m = STEP.search(text)
    a, o = (V["act"][(m["a1"] or m["a2"]).lower()], V["obj"][(m["o1"] or m["o2"]).lower()]) if m else parse(text)
    return f"{a}|{o}" if a and o else "none"


INSTRUCTIONS = ["Pass when every field of the {} is present and consistent. Fail otherwise.",
                "A fixed checklist decides this: all boxes ticked for the {} means continue.",
                "Apply the standard rule: {} within tolerance goes forward, outside goes back.",
                "If the {} is complete and matches the record, proceed; otherwise return it.",
                "Decide case by case whether the {} can be accepted.",
                "Use your judgement on whether the {} is acceptable in the circumstances.",
                "Weigh the context before deciding on the {}; no two cases are alike.",
                "This needs experience: consider the client's situation alongside the {}.",
                "Handle the {} as trained.",
                "Complete the {} step following the team guide.",
                "Carry out the {} task per local practice.",
                "Work through the {} using the usual notes."]


def instr(text):
    t = text.lower()
    if "judgement" in t or "weigh the context" in t or "case by case" in t or "needs experience" in t: return "judgement"
    if any(k in t for k in ("pass when every field", "fixed checklist", "otherwise return it", "standard rule")): return "clear"
    return "ordinary"


CAPACITY = [r"system says (?P<rec>\d+) spare hours\. Honestly I have about (?P<real>\d+)",
            r"down as having (?P<rec>\d+) hours free each week, but realistically it's (?P<real>\d+)",
            r"On paper (?P<rec>\d+) hours a week are open\. In truth only (?P<real>\d+)",
            r"Don't trust the (?P<rec>\d+) hours against my name, (?P<real>\d+) is all",
            r"Recorded capacity (?P<rec>\d+) hours; what I can really give is (?P<real>\d+)",
            r"availability shows (?P<rec>\d+)h\. With everything else it's closer to (?P<real>\d+)"]
LEAVING = [r"Notice received from .+?\. They leave during month (\d+)", r"will be gone from month (\d+)", r"is moving on, effective month (\d+)",
           r"Leaver: .+?, final day falls in month (\d+)", r"We lose .+? in month (\d+)", r"has resigned; last working day is in month (\d+)"]
RUMOUR = [r"might be thinking of leaving", r"joked about quitting"]
REFUSAL = [r"not willing to take on (?P<f>.+?) assignments", r"rather not be assigned (?P<f>.+?) tasks", r"No more (?P<f>.+?) work for me",
           r"Keep me off anything to do with (?P<f>[a-z ]+)", r"Duties involving (?P<f>.+?) are a firm no", r"don't put me on (?P<f>.+?) work again"]
WAIVER = [r"RQ\d+, (?P<s>.+?) certification gap accepted", r"without a current (?P<s>.+?) certificate", r"even though the (?P<s>.+?) certificate has lapsed",
          r"'s (?P<s>[a-z ]+?) ticket is out of date", r"despite the expired (?P<s>.+?) cert\b", r"lapsed (?P<s>.+?) cert notwithstanding"]
LEGAL = [r"must keep its own way", r"Do not harmonise", r"cannot change how it goes about", r"is mandated by", r"obliges E\d to carry on", r"is bound by .+? so its difference stays"]
HABIT = [r"staff like how they go about", r"differently when .+? because a former manager", r"has always preferred its own way", r"is a local habit", r"no rule behind", r"Tradition explains"]
STUCK = [r"Work gets stuck when we're", r"is where .+? cases pile up", r"The slow part of", r"lose most of my week on", r"Cases sit idle on", r"If one thing jams"]
COMPLAINT = [r"Client unhappy with errors made", r"went wrong on their", r"complained about the delay while", r"Escalated dissatisfaction about",
             r"Formal grievance on", r"Complaint received:"]
NOTEONLY = [r"isn't on any checklist", r"Nobody wrote this down", r"unwritten step", r"missing from the list", r"quietly handles .+? won't find it in the procedure", r"Off the books"]
DEPENDS = [r"Sequence note: .+? before (?P<a_first>.+)", r"cannot be redesigned until .+? is settled(?P<b_first>)", r"Hold .+? until the new .+? is live(?P<b_first2>)",
           r"redesign of .+? has to wait for (?P<b_first3>.+)", r"feeds .+?, so .+? goes first(?P<a_first2>)", r"depends on .+?; change .+? first(?P<b_first4>)"]
FAMILY = {"data entry": "data_entry", "exception handling": "exception_handling"}


def _any(pats, t): return next((m for p in pats if (m := re.search(p, t, re.I))), None)


def note(text):
    """Notes: the process, the person, the entity and request ids are matched in Python; the reader gives the fact."""
    if m := _any(CAPACITY, text): return f"capacity|{m['real']}"
    if m := _any(LEAVING, text): return f"leaving|{m.group(1)}"
    if _any(RUMOUR, text): return "rumour"
    if m := _any(REFUSAL, text): return f"refusal|{FAMILY.get(m['f'].lower(), m['f'].lower())}"
    if m := _any(WAIVER, text):
        s = m["s"]
        return f"waiver|{FAMILY.get(s.lower(), s.lower())}"
    if m := _any(DEPENDS, text): return "dep|" + m.lastgroup.rstrip("0123456789")
    for tag, pats in (("legal", LEGAL), ("habit", HABIT), ("stuck", STUCK), ("complaint", COMPLAINT), ("noteonly", NOTEONLY)):
        if _any(pats, text): return f"{tag}|{step(text)}"
    return "none"


REVIEW = [r"(?P<f>[a-z ]+) outputs go to the", r"review of (?P<f>[a-z ]+) tasks sits with", r"All (?P<f>[a-z ]+) work in", r"reviews every piece of (?P<f>[a-z ]+) work"]


def rule(text):
    if re.search(r"to a machine|named human decides|must personally carry out|may not be delegated to software|Human decision required|reserved to an accountable individual", text, re.I): return f"reserve|{step(text)}"
    if re.search(r"nobody may drop|compulsory|named control|Removal prohibited|may not be removed|must stay|mandatory control", text, re.I): return f"control|{step(text)}"
    if m := re.search(r"due inside (\d+) hours|owed within (\d+) hours|(\d+)-hour limit|turned around within (\d+) hours", text): return f"sla|{parse(text)[1]}|{next(g for g in m.groups() if g)}"
    if m := _any(REVIEW, text): return f"review|{FAMILY.get(m['f'].strip().lower(), m['f'].strip().lower())}"
    return "none"


def context(text):
    if re.search(r"salary band|profile W\d|Team notes:|working-style scores", text): return "private"
    if text.startswith("How to read"): return "howto"
    if re.search(r"returned by|Expect the .+? to reject|will not accept|sends back", text): return "sendback"
    if re.search(r"likes", text, re.I): return "presentation"
    return "irrelevant"


if __name__ == "__main__":
    assert note("The system says 30 spare hours. Honestly I have about 9.") == "capacity|9"
    assert note("I heard Idris Varga might be thinking of leaving.") == "rumour"
    assert note("Hoa Ekwueme is moving on, effective month 1. Happy to explain more.") == "leaving|1"
    assert rule("Per Wealth Rule 11.4, nobody may drop forwarding the appraisal figure from Pension transfer (urgent).").startswith("control|")
    print("ok")
