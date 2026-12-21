"""python -m team5.test_job27"""
import glob, json
from types import SimpleNamespace
from unittest.mock import patch
from team5 import job27, job6
from team5.job27 import PROFILES, PRIOR_W, REPORT_W, read_dependency

names = [("fee billing (bulk)", "PR1"), ("pension transfer", "PR2")]
cases = {"Fee billing (bulk) depends on Pension transfer; change Pension transfer first.": ("PR2", "PR1"),
         "Pension transfer feeds Fee billing (bulk), so Pension transfer goes first.": ("PR2", "PR1"),
         "Sequence note: Fee billing (bulk) before Pension transfer.": ("PR1", "PR2"),
         "Hold Fee billing (bulk) until the new Pension transfer is live.": ("PR2", "PR1"),
         "Fee billing (bulk) cannot be redesigned until Pension transfer is settled.": ("PR2", "PR1"),
         "Any redesign of Fee billing (bulk) has to wait for Pension transfer.": ("PR2", "PR1"),
         "E3 must keep its own way of storing the fee in Pension transfer; Wealth Rule 1.1 requires it.": None}
for text, want in cases.items(): assert read_dependency(text, names) == want, text
seen = {tuple(w) for split in ("train", "dev") for f in glob.glob(f"data/{split}/*/truth/job2.json") for w in json.load(open(f))["weights"].values()}
assert seen <= set(PROFILES), seen - set(PROFILES)

def test_hotspot_features():
    owners = {"a": "r1", "b": "r2", "c": "r1", "d": "r1", "e": "r1"}
    co = SimpleNamespace(C={"entities": list("12345")}, notes=[], locate_note=lambda text: None,
                         members={"x": ["a", "b"], "small": ["c"], "big": ["d"], "none": ["e"]},
                         rows1={s: {"tags": [], "system": "S", "owner": o} for s, o in owners.items()},
                         logs=[{"group": "x", "runs": 400, "back": 40, "amend": 0, "wait": 4, "sys": "S"},
                               {"group": "x", "runs": 400, "back": 40, "amend": 0, "wait": 4, "sys": "S"},
                               {"group": "small", "runs": 1, "back": 1, "amend": 0, "wait": 0, "sys": "S"},
                               {"group": "big", "runs": 1000, "back": 300, "amend": 0, "wait": 0, "sys": "S"}])
    F = job27.group_features(co)
    assert job27.volume_level(co, 800, 2) == 2000 and job27.volume_level(co, 8, 2) == 40
    assert F["x"]["variation"] == 1.5 and F["small"]["variation"] == 2
    assert F["x"]["volume"] == 2000 and F["x"]["rework"] == 10
    assert F["big"]["rework"] == 30 and F["big"]["amend"] == 0
    assert job27.scaled_features(F["none"]) == [0.5, 14/29, 0, 0, 2, 0, 19/39, 0]
    assert job27.scaled_features(F["small"])[1] == 1  # cap an extreme rate at the scale maximum
    co.logs = [{"group": "none", "runs": 0, "back": 0, "amend": 0, "wait": 30}]
    assert job27.group_features(co)["none"] == F["none"]


def test_rate_percent():
    # 1 of 12 gives 9..16%, 2 of 17 gives 12..17%, together 12..16%.
    rows = [{"runs": 12, "back": 1}, {"runs": 17, "back": 2}]
    assert job27.rate_percent(rows, "back") == 14
    assert job27.rate_percent(rows + [{"runs": 8, "back": 0}], "back") == 12
    # Incompatible intervals fall back to the pooled rate.
    assert job27.rate_percent([{"runs": 100, "back": 10}, {"runs": 300, "back": 90}], "back") == 25


def test_fixed_scales():
    f = dict(volume=800, rework=1, complaints=9, rekey=0.5, variation=1.5, approval=12, amend=40, signal=2)
    scaled = dict(zip(job27.CRITERIA, job27.scaled_features(f), strict=True))
    assert scaled == dict(volume=0.75, rework=0, complaints=1, rekey=0.5, variation=1.5, approval=0.6, amend=1, signal=2/3)
    assert job27.scaled_features(dict(f, approval=28, signal=10))[5:] == [0.8, 1, 1]
    assert job27.scaled_features(dict(f, approval=120))[5] == 1


def test_reported_weights():
    score = lambda w: sum(1 - sum(abs(a - b) for a, b in zip(w, p)) for p in PROFILES) / len(PROFILES)
    assert abs(sum(REPORT_W) - 1) < 1e-9 and score(REPORT_W) > score(PRIOR_W)


def test_staffing_risk():
    staff = {"P": {"a": (4,), "b": (3.5,), "c": (1,)}, "waive": {("c", "r")}}
    request = {"evidence": "certified", "rid": "r", "dept": "d", "need_reviewer": True}
    with (patch.object(job6, "pool", return_value=["a", "b", "c"]),
          patch.object(job6, "posterior", return_value={}),
          patch.object(job6, "blend", return_value=(1,)),
          patch.object(job6, "feats", side_effect=lambda c, p, r, team: p),
          patch.object(job6, "reviewers", return_value=["q"]) as reviewers):
        assert not job27.staffing_risk(staff, request, ["a"])
        reviewers.return_value = []
        assert job27.staffing_risk(staff, request, ["a"])
        request["need_reviewer"] = False
        assert not job27.staffing_risk(staff, request, ["a"])
        staff["waive"].add(("b", "r"))
        assert job27.staffing_risk(staff, request, ["a"])


def test_capacity_and_reservations():
    # One contested removal takes four retained steps past a capacity boundary.
    sources = {str(i): [str(i)] for i in range(4)}
    sources["mixed"] = ["a", "b", "c"]
    rows = {s: {"tags": ["rekey"] if s == "a" else []} for group in sources.values() for s in group}
    co = SimpleNamespace(C={"score_jobs": [3, 7]}, procs=[{"pid": "p", "kind": "live"}],
                         members=sources, rows1=rows, chk={}, dept={"p": "d"}, reqs=[], logs=[], notes=[],
                         gpid={g: "p" for g in sources}, rules=[{"source": "regulation", "text": "rule"}],
                         process_in=lambda text: "p", locate_note=lambda text: None)
    up = {"job3": [{"src": s, "keep": s.isdigit(), "mode": "augment"} for s in rows]}
    with patch.object(job27, "read_rule_reserved", return_value=True):
        original = job27.build_P(co, up)["p"]
        projected = job27.build_P(co, up, delivery_arm="off")["p"]
        assert original["effort"] == 1 and projected["effort"] == 2
        assert projected["regulated"] and projected["value"] == original["value"]
        co.C["score_jobs"] = [7]
        assert job27.build_P(co, up, delivery_arm="off")["p"]["effort"] == 1


def test_handoff_history():
    co = SimpleNamespace(path="example", members={"old": ["a"], "live": ["b"]},
                         rows1={s: {"tags": []} for s in "ab"}, chk={s: {"name": "step"} for s in "ab"})
    keep = {g: (False, "augment") for g in co.members}
    with (patch.object(job27, "read_step_key", return_value=("notify", "report")),
          patch.object(job27, "hist_rows", return_value=[{"src": "a", "keep": False}]) as history):
        assert "live" in job27.uncertain_steps(co, keep, "off")
        history.assert_not_called()
        assert "live" not in job27.uncertain_steps(co, keep, "full")


def test_forecast_replay():
    step = {"effort": 1, "regulated": False, "deps": [], "earliest": 1, "value": 10, "volume": 10}
    nominal = {"a": step, "b": step}
    delayed = {"a": dict(step, earliest=2), "b": step}
    # A hold propagates through the queue. Preserve the simulated slips when
    # the proposed revision cannot supply an eligible pilot.
    regulated = {p: dict(x, regulated=True) for p, x in delayed.items()}
    with patch.object(job27, "search", side_effect=[{"1": ["a"], "2": ["b"]}, {"2": ["a"], "3": ["b"]}]):
        _, sim = job27.forecast_waves(nominal, regulated, 1, 1)
        assert sim["slips"] == 2 and sim["started"] == {"a": 2, "b": 3}
    with patch.object(job27, "search", side_effect=[{"1": ["a"], "2": ["b"]}, {"1": ["b"], "2": ["a"]}]):
        waves, sim = job27.forecast_waves(nominal, delayed, 1, 1)
        assert waves["1"] == ["b"] and sim["slips"] == 0
    crowded = {"a": dict(step, effort=5), "b": step}
    with patch.object(job27, "search", return_value={"1": ["a"], "2": ["b"]}):
        waves, sim = job27.forecast_waves(crowded, crowded, 2, 1)
        assert job27.pilot_choice(crowded, waves) == "b" and sim["slips"] == 0


if __name__ == "__main__":
    test_hotspot_features()
    test_rate_percent()
    test_fixed_scales()
    test_reported_weights()
    test_staffing_risk()
    test_capacity_and_reservations()
    test_handoff_history()
    test_forecast_replay()
    print("ok")
