# Round A progress (Team 5, solo)

Deadline: Wed 23 Dec 2026 15:00 UK. Kit unpacked here; baseline plain code = 46.98/90 on dev.
Design: docs/plans/2026-12-21-reader-training-design.md (v2). Training on HF Jobs (user's account).

## Done
- Brainstorm with GPT-6.3 Astra and Grok 4.7 (BRAINSTORM_*.md); design v2 committed.
- Break-it candidate (verified): FORMATS.md says majority row counts; ctr2/score.py:136 (job4), :149 (job5), :200/206 (job8) take the first row. Not posted (needs user OK).

- Reader gold labels (team5/gold.py): train templates; validated vs truth: legal exceptions 1199/1229 (0 false), controls 660/703 (2 false).
- Reader data (team5/dataset.py -> out/reader_data): train 24,944 balanced rows; held-out val_synonym 6,093 (1/3 of train synonyms), val_phrasing 5,689 (1/3 of note phrasings), val_company 4,655 (T13, T14).
- Paraphrases (team5/paraphrase.py, local Ollama qwen2.5:7b-instruct): 1,792 kept of 1,884 (numbers, names, ids, bracketed process suffixes must survive).
- Job 8 engine (Sonnet agent, cfcf17c): approved upstream as base, full arm: train 85.8, dev 80.0 (baseline 4.6). Losses are job6 re-fills.
- Jobs 2 and 7 (Sonnet agent, 815cf4e): dev J2 86.8 (base 62.3), J7 97.1 (base 60.0). 4 sponsor weight profiles; appetite = max approved count in sponsor_history.
- HF: private dataset mukeshkbj/ctr2-reader-data. Bake-off jobs (L4, 1 epoch, r16, lr 1e-4): 1.5B 6b2906f0b24e6835cb5d6511, 3B 6b2906f1b24e6835cb5d6513. Models -> mukeshkbj/ctr2-reader-{1.5b,3b}; results -> dataset results/.

## Now
- Waiting on the bake-off. Next: team5/solve.py, a full pipeline (jobs 1-8 + planted, all arms) with the reader swapped in.

## Next
2 alias tool; 3 HF bake-off 1.5B vs 3B + train; 4 plug reader in; 5 Job 8; 6 planted; 7 J7 search, arms, write-up.
