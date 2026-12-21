import json
from team5.job8 import load_company, read_event


def test_rumour_and_leave():
    co = load_company("data/dev/D01", "full")
    rumour = {"type": "note", "kind": "manager", "text": "Someone might be thinking of leaving next year."}
    assert read_event(rumour, co)["kind"] == "none"
    fail = {"type": "agent_log", "aid": "A1", "family": "F", "runs": 4000, "errors": 2400}
    assert read_event(fail, co)["kind"] == "agent_fail"


if __name__ == "__main__":
    test_rumour_and_leave()
    print("ok")
