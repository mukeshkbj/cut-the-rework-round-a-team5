import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from team5 import job6, job8, reader
from team5.job8 import Staffing, load_company, read_event, rd, run_job8, wr


def test_rumour_and_leave():
    co = load_company("data/dev/D01", "full")
    rumour = {"type": "note", "kind": "manager", "text": "Someone might be thinking of leaving next year."}
    assert read_event(rumour, co)["kind"] == "none"
    fail = {"type": "agent_log", "aid": "A1", "family": "F", "runs": 4000, "errors": 2400}
    assert read_event(fail, co)["kind"] == "agent_fail"


def test_surge_and_approver():
    co = {"reqs": {"RQ1": {"n": 2}}, "names": [("Ali", "P1")], "depts": [("Technology", "D1")]}
    surge = {"type": "note", "kind": "manager", "text": "After 12 years, RQ1 needs 3 people instead of 2."}
    assert read_event(surge, co) == {"kind": "surge", "rid": "RQ1", "n": 3}
    approver = {"type": "note", "text": "Ali approves staffing for Technology and prioritizes development."}
    assert read_event(approver, co)["style"] == "hr"


def test_reviewer_swap_never_adds_a_private_item():
    items = [{"cid": "CX1", "domain": "operational", "text": "Raw working-style scores for Finance Officer staff, including Ali: W2, S7."},
             {"cid": "CX2", "domain": "operational", "text": "Summary is returned by the Records Officer when figures are missing."},
             {"cid": "CX3", "domain": "operational", "text": "Summary is returned by the Finance Officer when figures are missing."}]
    company = {"items": items, "pres": [], "title": {"R1": "Records Officer", "R2": "Finance Officer"}}
    row = {"src": "S1", "agent": "A1", "reads": [], "capsule": ["CX2"]}

    def swap(company):
        out = []
        job8.fold_capsule(company, {"5": {"S1": row}}, lambda m, j, s, r: out.append(r["capsule"]), 1, "S1", "R1", "R2", "data_entry")
        return out

    assert swap(company) == [["CX3"]]
    assert swap({**company, "items": items[:2]}) == []


def test_approved_team_survives_reviewer_departure():
    request = {"dept": "D", "rid": "RQ1", "kind": "live", "n": 1, "need_reviewer": True}
    company = {"dir": "", "reqs": {"RQ1": request}, "human": {}}
    prior = {"rid": "RQ1", "performers": ["P1"], "reviewer": "gone", "upskill": []}
    staff = {"P": {"P1": {}, "P2": {}, "P3": {}}, "evidence": [], "waive": set(), "post": {}}
    with (patch.object(job6, "load", return_value=staff),
          patch.object(job6, "pool", side_effect=lambda *_: ["P2", "P1"]),
          patch.object(job6, "upskill", return_value=[]),
          patch.object(job6, "reviewers", return_value=["P3"]),
          patch.object(job8, "rank_features", side_effect=lambda _, pid, *args: (float(pid == "P2"),))):
        st = Staffing(company, [prior], "full", approved=True)
        assert staff["evidence"] == [prior]
        result = st.refill(prior, set(), reset=False)
        assert result["performers"] == ["P1"] and result["reviewer"] == "P3"
        assert st.refill(prior, {"P2"}, reset=False)["performers"] == ["P2"]
        assert st.refill(prior, set(), reset=True)["performers"] == ["P2"]
        staff["evidence"].clear()
        Staffing(company, [prior], "full", approved=False)
        assert staff["evidence"] == []


def test_style_inference_and_order():
    request = {"dept": "D", "rid": "R"}
    # A high task fit can outweigh a skill lead for a PM, but not for tech.
    def features(staff, pid, r, team):
        return (float(pid == "A"), float(pid == "A"), 0, 0, float(pid == "B"), 0, 0, 0, 0, 0, 0, 0)

    chosen = {"rid": "R", "performers": ["B"], "reviewer": None}
    staff = {"R": {"R": request}, "evidence": [chosen], "post": {}}
    with (patch.object(job6, "pool", return_value=["A", "B", "C"]),
          patch.object(job8, "rank_features", side_effect=features)):
        job8.infer_styles(staff)
        post = staff["post"]["D"]
        assert post["pm"] > post["tech"] and abs(sum(post.values()) - 1.0) < 1e-9
        pair = {**chosen, "performers": ["A", "B"]}
        assert len(next(job8.choices(staff, request, pair))) == 2
        pair["upskill"] = [{"person": "B"}, {"person": "A"}]
        orders = next(job8.choices(staff, request, pair))
        assert len(orders) == 1 and orders[0][0][0] == features(staff, "B", request, [])
        # A mismatched historical pool cannot justify an inferred preference.
        assert not list(job8.choices(staff, request, {**chosen, "performers": ["absent"]}))


def test_rank_saturation():
    request = {"dept": "D", "hours": 8}
    staff = {"P": {"A": {"free_hours": 24, "years_in_dept": {"D": 8}}}, "hours": {}}
    with patch.object(job6, "feats", return_value=(0,) * len(job6.FEATURES)):
        assert job8.rank_features(staff, "A", request, [])[-3:] == (1, 1, 1)
        staff["hours"]["A"] = 6
        assert job8.rank_features(staff, "A", request, [])[-3:] == (1, 0.5, 0)


def test_sequential_refill():
    request = {"dept": "D", "rid": "R", "n": 2, "kind": "live", "need_reviewer": True}
    company = {"dir": "", "reqs": {"R": request}, "human": {}}
    prior = {"rid": "R", "performers": ["gone"], "reviewer": None, "upskill": []}
    staff = {"evidence": [], "waive": set(), "post": {}}

    def features(staff, pid, r, team):
        # The first choice changes the team fit of the next candidate.
        return (0, 0, {"A": 0.7, "B": 0.6, "C": 0.5}[pid], 0, 0, float(pid == "C" and "A" in team)) + (0,) * 6

    with (patch.object(job6, "load", return_value=staff),
          patch.object(job6, "pool", return_value=["A", "B", "C"]),
          patch.object(job6, "reviewers", return_value=["B"]) as reviewers,
          patch.object(job6, "upskill", return_value=[]),
          patch.object(job8, "rank_features", side_effect=features)):
        st = Staffing(company, [prior], "off", approved=False)
        st.change_approver("D", "hr")
        result = st.refill(prior, set(), reset=True)
        assert result["performers"] == ["A", "C"] and result["reviewer"] == "B"
        reviewers.assert_called_once_with(staff, request, ["A", "C"])
        assert result["consult"] and not result["escalate"]


def test_monthly_control_and_failure():
    # A group-wide title collides with a local role. Only the latter owns work.
    roles = [{"title": "Officer", "dept": None, "id": "G", "grade": 6},
             {"title": "Officer", "dept": "D", "id": "D-R1", "grade": 1},
             {"title": "Head", "dept": "D", "id": "D-R2", "grade": 2}]
    company = {"score_jobs": [8], "roles": roles, "depts": [{"name": "Unit", "id": "D", "secure": True}],
               "families": ["verification"], "systems": []}
    base = {"1": [{"src": "s", "owner": "G", "process": "P", "group": "step", "system": "PAPER"}],
            "3": [{"src": "s", "mode": "automate", "keep": True}],
            "4": [{"src": "s", "performer": "AGENT", "reviewer": "NONE", "escalation": "NONE",
                   "skill": "verification", "level": 2, "triggers": [], "autonomy": 2, "evidence": "any"}],
            "5": [{"src": "s", "agent": "A", "reads": [], "capsule": []}]}
    rule = {"type": "rule", "source": "regulation", "text": "Intake process"}
    fail = {"type": "agent_log", "aid": "A", "family": "verification", "runs": 100, "errors": 50}
    with tempfile.TemporaryDirectory() as d, patch.dict(reader.CACHE, {("STEP", "task"): "check|form"}):
        Path(d, "company.json").write_text(json.dumps(company))
        wr(f"{d}/processes.jsonl", [{"name": "Intake process", "pid": "P", "kind": "live", "dept": "D"}])
        wr(f"{d}/checklists.jsonl", [{"name": "task", "src": "s", "pid": "P", "stated_owner": "D-R1"}])
        wr(f"{d}/events/m1.jsonl", [rule])
        wr(f"{d}/events/m2.jsonl", [fail])
        reader.CACHE["RULE", rule["text"]] = "control|check|form"
        out = run_job8(d, base, d, "off")
        assert rd(f"{out}/m1/job3.jsonl")[0]["mode"] == "humanize"
        contract = rd(f"{out}/m1/job4.jsonl")[0]
        assert contract["performer"] == "D-R1" and contract["escalation"] == "D-R2"
        assert "clearance_required" in contract["triggers"]
        assert rd(f"{out}/m1/job5.jsonl")[0]["agent"] == "NONE"
        assert rd(f"{out}/m2/stop.jsonl") == [{"src": "s", "to": "D-R2"}]
        assert rd(f"{out}/m2/job5.jsonl") == []
        # A shared object alone is insufficient, as is an exact but dropped step.
        for label, keep in [("control|send|form", True), ("control|check|form", False)]:
            reader.CACHE["RULE", rule["text"]] = label
            base["3"][0]["keep"] = keep
            out = run_job8(d, base, d, "off")
            assert all(rd(f"{out}/m1/job{j}.jsonl") == [] for j in "345")


if __name__ == "__main__":
    test_rumour_and_leave()
    test_surge_and_approver()
    test_reviewer_swap_never_adds_a_private_item()
    test_approved_team_survives_reviewer_departure()
    test_style_inference_and_order()
    test_rank_saturation()
    test_sequential_refill()
    test_monthly_control_and_failure()
    print("ok")
