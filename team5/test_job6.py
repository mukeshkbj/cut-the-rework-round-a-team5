import datetime as dt
import tempfile
from unittest.mock import patch
from team5 import job6, questions
from team5.job6 import AGREE, FEATURES, run_job6, GATES, REVIEW_WEIGHTS, WEIGHTS, feats, gate_failures, load, pdate, pool, reviewer_features


def test_agreement_and_questions():
    with tempfile.TemporaryDirectory() as out: rows = run_job6("data/dev/D01", None, out, "off")
    assert len(AGREE) == len(rows) and all(0 <= a <= 1 for a in AGREE.values())
    assert {q["key"] for q in questions.questions({6})} == {k for k, a in AGREE.items() if a < questions.AGREE_MAX}
    questions.reset(); assert questions.questions({4, 6}) == []


def test_weighted_team_vote():
    # Two styles support the same performers in different orders. A third
    # chooses a different reviewer, so that style must count separately.
    first = {"performers": ["A", "B"], "reviewer": "R"}
    second = {"performers": ["B", "A"], "reviewer": "R"}
    other = {"performers": ["A", "B"], "reviewer": "S"}
    blend = {"performers": ["C", "D"], "reviewer": "S"}
    post = dict(zip(job6.KINDS, (0.2, 0.25, 0.35, 0.2)))
    with patch.object(job6, "ranked_row", side_effect=[blend, first, second, other, blend]):
        row, confidence = job6.vote({}, {}, post)
        assert row == first and abs(confidence - 0.45) < 1e-9
    with patch.object(job6, "ranked_row", side_effect=[other, first, second, other, other]):
        row, confidence = job6.vote({}, {}, dict.fromkeys(job6.KINDS, 0.25))
        assert row == other and confidence == 0.5


def test_contextual_questions():
    # Four different choices are uncertain. A unanimous decision should
    # clear the previous run's question, including when the request changes.
    C = {"fit": True, "R": {"a": {"kind": "live", "dept": "D", "rid": "a"}},
         "evidence": [], "post": {}}
    def row(pid):
        return {"rid": "a", "performers": [pid], "reviewer": None}

    with tempfile.TemporaryDirectory() as out, patch.object(job6, "load", return_value=C):
        with patch.object(job6, "ranked_row", side_effect=[row(p) for p in "CABCD"]):
            assert run_job6("", None, out) == [row("C")]
            assert AGREE == {"a": 0.25}
            assert questions.questions({6}) == [{"job": 6, "key": "a"}]
            assert not questions.questions({4})
        C["R"] = {"b": {"kind": "live", "dept": "D", "rid": "b"}}
        with patch.object(job6, "ranked_row", return_value={**row("C"), "rid": "b"}):
            run_job6("", None, out)
            assert AGREE == {"b": 1.0} and not questions.questions({6})
    questions.reset()


def test_dates_and_gates():
    d = dt.date(2028, 5, 27)
    assert all(pdate(s) == d for s in ("2028-05-27", "27/05/2028", "20280527", "27 May 2028", "May 27, 2028"))
    C = load("data/dev/D01", "off")
    r = next(r for r in C["R"].values() if r["kind"] == "live")
    assert all(g in GATES for p in C["P"] for g in gate_failures(C, p, r["rid"]))
    q = pool(C, r)[0]
    assert len(feats(C, C["P"][q], r, [])) == len(FEATURES) == len(WEIGHTS["pm"])
    assert len(reviewer_features(C, q, r, [])) == len(REVIEW_WEIGHTS)


if __name__ == "__main__":
    test_dates_and_gates(); test_agreement_and_questions()
    test_weighted_team_vote(); test_contextual_questions()
    print("ok")
