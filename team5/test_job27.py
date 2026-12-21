"""python -m team5.test_job27  (one small check: dependency reader and the four sponsor vectors)"""
import glob, json
from team5.job27 import PROFILES, read_dependency

names = [("fee billing (bulk)", "PR1"), ("pension transfer", "PR2")]
cases = {"Fee billing (bulk) depends on Pension transfer; change Pension transfer first.": ("PR2", "PR1"),
         "Pension transfer feeds Fee billing (bulk), so Pension transfer goes first.": ("PR2", "PR1"),
         "Sequence note: Fee billing (bulk) before Pension transfer.": ("PR1", "PR2"),
         "Hold Fee billing (bulk) until the new Pension transfer is live.": ("PR2", "PR1"),
         "Fee billing (bulk) relies on what Pension transfer produces, so it comes second.": ("PR2", "PR1"),
         "Pension transfer is upstream of Fee billing (bulk). Fix the upstream one first.": ("PR2", "PR1"),
         "E3 must keep its own way of storing the fee in Pension transfer; Wealth Rule 1.1 requires it.": None}
for text, want in cases.items(): assert read_dependency(text, names) == want, text
seen = {tuple(w) for f in glob.glob("data/*/*/truth/job2.json") for w in json.load(open(f))["weights"].values()}
assert seen <= set(PROFILES), seen - set(PROFILES)
print("ok")
