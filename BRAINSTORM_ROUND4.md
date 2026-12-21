# Brainstorm brief, round 4: where are the remaining points?

Repo: /Users/mukeshagrawal/Hackathon/round-a-team5 (git main). It is read-only for you. Write experiments only in your own temp dir.
Deadline: Wed 23 Dec 2026, 15:00 UK. About 40 working hours remain, solo, with AI agents.

## Read first
- Kit docs: BRIEF.md, FORMATS.md, JUDGING.md.
- WRITEUP.md, progress.md, run.json.
- Code: team5/. solve.py orchestrates. reader.py and gold.py are the reader. job1.py, job27.py, job345.py, job6.py, job8.py, planted.py and questions.py do the jobs.
- Scorer: ctr2/score.py.

## Current state
Reader labels are in out/labels/v2. The latest commit has every fix.
- Dev full is 86.16/90: J1 99.8, J2 88.0, J3 97.8, J4 94.7, J5 99.5, J6 90.2, J7 97.7, J8 95.5, planted 98.4.
- Dev on is 77.5 and dev off is 73.6.
- Train full is 86.1.

Weights: J1 to J7 count 9 each, J8 counts 17, planted 10, cost 10. Each job score averages chain mode (R01–R04) and job-alone mode (R05–R18, which use given/ upstream).

How to run dev:
    PYTHONPATH=. python3 -m team5.solve --set data/dev --arm full --labels out/labels/v2 --out <tmp>
    PYTHONPATH=. python3 -m ctr2.score --set data/dev --subs <tmp>/full

## Competitor (public repo filobayesian/cut-the-rework-second-shift)
- Dev 87.46, with no language model, 0 tokens and 0.1 s per company on CPU.
- Their per-job scores: J2 93.7 (ranking .96, top decile .96), J4 97.5, J6 91.3, J8 96.0.
- Their approach, from the write-up:
  - a company-local alias graph links unknown words to the kit vocabulary through repeated checklist and log matches;
  - seven decision trees and a staffing ranker are fitted on train;
  - each company's history is replayed under competing policies;
  - a knapsack planner builds the plan.
- Do NOT suggest copying their code. Ideas at the level of their public write-up are fair.

## Hidden-set reality (rough proxy, answers in given/ of R05–R18)
These scores are lower than dev: J1 chain 85.8, J2 76.6–79, J3 83–91, J4 80–89, J6 about 74. Dev uses the training wording; hidden wording is new.
We may NOT use given/ answers or any hidden text to choose changes (pending an organiser ruling). Structural reasoning about hidden inputs is fine.

## Cost work in progress
- A short-prompt reader (v3) is training: no chat template, about 60% fewer input tokens.
- Texts that the template parser reads skip the model: 26% fewer hidden texts.
- Today the reader uses 217k tokens and 10 s per company on an L4. Python takes 1.1 s. Training so far: 1.27 GPU hours.

## Hard rules
- Open models only. The final model runs on one L4, with no hosted model at inference.
- No hand-labelling of hidden companies.
- No words, regex or vocabulary taken from data/round_a text.
- Tools must be generic and invoked by the model.

## Ask
Give ideas the team has NOT done. Rank them by expected HIDDEN points per hour, including cost points and the judges' view (JUDGING.md: judges' pick, defence secure units, in-operation scores).
For each idea, give:
- the mechanism and evidence (run code where you can);
- the files to change;
- the hours needed;
- the risk.
Mark each claim VERIFIED or GUESS. Also name ideas to AVOID, and why.
Limit: under 800 words.
