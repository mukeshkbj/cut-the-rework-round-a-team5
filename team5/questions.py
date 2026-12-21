"""Rows to ask the approver about (questions.jsonl). An asked row earns the approved answer and costs half a row's credit, so only rows that are
likely wrong are worth it. Thresholds were set on data/train and kept only where dev rose too.

    reset()                    before a company's jobs run
    questions(jobs) -> rows    after them: [{"job": 4, "key": src}, {"job": 6, "key": rid}]
"""
from team5 import job345, job6

UNSURE_MIN = 3   # job 4: unsettled approver preferences that would each change the row
AGREE_MAX = 0.3  # job 6: posterior chance that the approver picks my team


def reset():
    for j in job345.UNSURE: job345.UNSURE[j] = {}
    job6.AGREE.clear()


def questions(jobs):
    rows = [{"job": 4, "key": src} for src, n in job345.UNSURE[4].items() if n >= UNSURE_MIN] if 4 in jobs else []
    return rows + ([{"job": 6, "key": rid} for rid, a in job6.AGREE.items() if a < AGREE_MAX] if 6 in jobs else [])
