"""python -m team5.test_job345  (one small check: the history teaches the approver's preferences on a practice company)"""
import json
from team5.job345 import Co, learn

truth = json.load(open("data/dev/D02/truth/prefs.json"))
got = learn(Co("data/dev/D02"), "full")
for k in ("strict", "rights", "conservative", "deadline", "evidence_strict", "data_strict"): assert got[k] == truth[k], k
assert learn(Co("data/dev/D02"), "off")["rights"] == "P"
print("ok")
