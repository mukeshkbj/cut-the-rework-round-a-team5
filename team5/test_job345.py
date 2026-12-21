"""python -m team5.test_job345  (one small check: the history teaches the approver's preferences on a practice company)"""
import json
from team5.job345 import Co, error_rate, learn

truth = json.load(open("data/dev/D02/truth/prefs.json"))
got = learn(Co("data/dev/D02"), "full")
for k in ("strict", "rights", "conservative", "deadline", "evidence_strict", "data_strict"): assert got[k] == truth[k], k
assert learn(Co("data/dev/D02"), "off")["rights"] == "P"
rows = [{"runs": 100, "back": 16}, {"runs": 50, "back": 8}, {"runs": 9, "back": 0}]
assert error_rate([{"rows": rows, "runs": 159, "back": 24}]) == 0.16
co = Co("data/dev/D01"); group = next(r["id"] for r in co.C["roles"] if not r["dept"])
assert co.dept[co.own_role(group, "PR21")] and co.own_role("D1-R1", "PR21") == "D1-R1"
print("ok")
