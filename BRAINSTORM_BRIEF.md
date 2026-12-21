# Brainstorm brief: Cut the Rework, Round A (solo entrant, Team 5)

Goal: ideas and a ranked plan to maximise the Round A score by Wed 23 Dec 2026, 15:00 UK.
About 2.5 working days, one person, shared with other commitments. You are brainstorming, not building.

## Read these (read-only; do NOT edit anything in them)
- Round A kit, unpacked: /Users/mukeshagrawal/Hackathon/round-a-team5
  (README.md, BRIEF.md, FORMATS.md, JUDGING.md, ctr2/score.py, baselines/plain_code.py,
  data/train/T01 incl. truth/ and context/, data/dev, data/round_a/*/company.json)
- Our weekend entry (Stream 2, 3rd place, judges' pick): /Users/mukeshagrawal/.t3/projects/maya
  (WRITEUP.md, entry/drafter.py, docs/EXPERIMENTS.md). Qwen2.5-7B-Instruct, no training,
  Maya shortlist + "habit evidence" tool over past approved plans. 99.7% hidden, but cost lost it:
  425 tokens and 1.84 s per task vs 40-90 tokens and 0.12 s for the two trained winners.
- Weekend repos from others (clone with `gh repo clone` into a temp dir of your own):
  - https://github.com/filobayesian/cut-the-rework-first-shift  (1st, Qwen2.5-0.5B LoRA, 38 tokens/plan)
  - https://github.com/elmehdiziate/CUT-THE-NETWORK-SUBMISSION  (2nd, Qwen3-8B LoRA)
  - https://github.com/IbrahimJ106/cut-the-rework-scaffold       (4th, scaffold, Qwen2.5-3B)
  - https://github.com/ndash07/cut-the-rework-stream-3           (best reviewer + "break it": kit compared dates as text)

## Facts already established
- Plain-code baseline on dev: 47.0/90. Per job (dev, graded): J1 90, J2 62, J3 63, J4 54, J5 80, J6 55, J7 56, J8 5, planted 48.
- Organisers' hidden figures for plain code: J1 49, J2 22, J3 17, J4 34, J5 55, J6 53, J7 39, J8 1, planted 32.
- Weights: J1-J7 9 points each, J8 17, approver prediction 10, cost 10.
- Hidden: R01-R04 are chain (all 8 jobs); R05-R18 are job-alone (2 companies per job, earlier jobs in given/). Logistics only in hidden.
- Hidden wording differs: ~2/3 of step names unseen; 4 of 6 phrasings per fact unseen in training.
- Rules: open model(s) on one L4 24 GB, no hosted calls at inference, tools must be generic and model-invoked,
  no hand-labelling of hidden companies. Must also submit on/off/untrained/card_off/curve/runs arms.

## What I want back (under 900 words)
1. The 5 highest expected-points moves, each with: points at stake, why plain code fails there (cite file:line or data you saw),
   concrete approach, hours to build, risk.
2. Which lessons from the four weekend repos transfer, and which do not.
3. Train vs scaffold vs hybrid: a recommendation for THIS round and timeline, with the reason.
4. One "break it" candidate in ctr2/ if you spot one (file:line, input, expected vs actual).
5. Anything that is a trap (wasted effort, rule risk).
Mark every claim as VERIFIED (you checked it in files/run) or GUESS.
Write nothing outside your own temp dir.
