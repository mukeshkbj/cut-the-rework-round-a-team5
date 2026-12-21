import datetime as dt
from team5.job6 import GATES, gate_failures, load, pdate


def test_dates_and_gates():
    d = dt.date(2028, 5, 27)
    assert all(pdate(s) == d for s in ("2028-05-27", "27/05/2028", "20280527", "27 May 2028", "May 27, 2028"))
    C = load("data/dev/D01", "off")
    r = next(r for r in C["R"].values() if r["kind"] == "live")
    assert all(g in GATES for p in C["P"] for g in gate_failures(C, p, r["rid"]))


if __name__ == "__main__":
    test_dates_and_gates()
    print("ok")
