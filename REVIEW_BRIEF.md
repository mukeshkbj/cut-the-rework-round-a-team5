# Review brief: Team 5 Round A entry (pre-submission)

Repo (read-only for you): /Users/mukeshagrawal/Hackathon/round-a-team5 (git main, also github mukeshkbj/cut-the-rework-round-a-team5, private).
Write nothing inside the repo; use your own temp dir for experiments. Deadline Wed 23 Dec 2026 15:00 UK; about 1.5 working days left, solo.

Read first: README.md, BRIEF.md, FORMATS.md, JUDGING.md (kit docs), then WRITEUP.md, run.json, cost.json, progress.md,
docs/plans/2026-12-21-reader-training-design.md, and the code in team5/ (solve.py orchestrator; reader.py + gold.py reader;
job1.py, job27.py, job345.py, job6.py, job8.py, planted.py; dataset.py/train_hf.py/infer_hf.py training+inference).
Scorer: ctr2/score.py. Data: data/train (truth/), data/dev (truth/), data/round_a (hidden, inputs only).
Reader labels from the trained model: out/labels/final/<company>.jsonl. Our hidden submission: submission/<arm>/<company>.

How to run (stdlib Python 3.10+):
  python -m team5.solve --set data/dev --arm full --labels out/labels/final --out /tmp/x && python -m ctr2.score --set data/dev --subs /tmp/x/full
Dev chain (full arm, trained reader): 77.0/90; per job J1 98, J2 85, J3 98, J4 86, J5 98, J6 77, J7 88, J8 69, planted 85.
Plain code baseline: 47.0 dev, 27.6 hidden (organisers). Organisers' "perfect reading + written rules" = 44.8 hidden; answer key w/o context 63.5.

HARD RULES: open models only, final model on one L4; no hosted model at inference; do NOT hand-label hidden companies
(no cue words/regex/vocab taken from data/round_a text; generic structure-based methods are fine); tools generic and model-invoked.

Please report (under 900 words), each claim marked VERIFIED (you ran/checked it) or GUESS:
1. Correctness bugs or crash risks on hidden inputs (job-alone companies R05-R18 use given/; chain R01-R04). Check the
   submission files for anything odd (empty files, missing rows, wrong keys, non-live rows, Job 8 behaviour on R17/R18).
2. The top 5 improvements by expected HIDDEN points per hour of work, with evidence. Note that dev wording = train wording,
   so dev overstates; reason about the hidden set (new wording, logistics industry, unseen log layout, job-alone mode).
   Biggest suspected gaps: Job 6 (77), Job 8 (69), Job 4 (86), reader misses on hidden notes (e.g. capacity notes labelled
   "stuck|update|<n>" by the model, ~1,300 invalid labels), questions.jsonl (asking the approver: half credit) not used.
3. Any rule-compliance risk (hand-labelling, hidden-derived wording, tools, run.json/cost.json claims, WRITEUP claims that are wrong).
4. Cost score: anything cheap that cuts tokens/seconds per company without losing accuracy.
