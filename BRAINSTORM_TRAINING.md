# Brainstorm 2: critique the reader training design

Read /Users/mukeshagrawal/Hackathon/round-a-team5/docs/plans/2026-12-21-reader-training-design.md
and the kit context in /Users/mukeshagrawal/Hackathon/round-a-team5 (README.md, BRIEF.md, FORMATS.md, JUDGING.md,
baselines/plain_code.py, baselines/train_vocab.json, data/train/*, data/round_a/*). Read-only: write nothing outside your own temp dir.
Rules: open models only, final model on one L4 24 GB, no hosted calls at inference, no hand-labelling hidden companies,
tools generic and model-invoked. Deadline Wed 23 Dec 15:00 UK, solo, ~2 days of work left. The user chose to TRAIN (LoRA).

Reply under 800 words:
1. The 3 biggest flaws or risks in this design, with evidence (file:line or data you checked).
2. Better or cheaper ways to get generalisation to unseen synonyms/phrasings (check hidden data: what kinds of
   wording change actually appear? e.g. are hidden objects within the 20 canonical objects?).
3. Is the label set complete for what jobs 1-8 and planted need? What is missing?
4. Concrete recipe changes (base model, rank, data size, epochs, augmentation) with reasons.
5. Should the model make any decisions beyond reading? Which, and how would you train them from truth/ and context/approver/?
Mark every claim VERIFIED (checked) or GUESS.
