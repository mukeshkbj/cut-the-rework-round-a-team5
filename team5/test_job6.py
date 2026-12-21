import datetime as dt
from team5.job6 import FEATURES, GATES, REVIEW_WEIGHTS, WEIGHTS, feats, gate_failures, load, pdate, pool, reviewer_features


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
    test_dates_and_gates()
    print("ok")
