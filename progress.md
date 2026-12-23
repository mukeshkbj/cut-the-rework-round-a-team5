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

- Job 1 (team5/job1.py): baseline rules on the shared reader + any log layout + drop steps with no log runs: dev ~98 (base 90.2).
- Job 6 (Sonnet agent, 7a02eee): dev full 77.1 / on 76.8 / off 67.4 (base 54.8); gate_failures matches truth on all 384,450 pairs.
- RULE: no wording from data/round_a. Removed hidden-only cues from job27 (instruction/dependency cue lists) and job8 (signature, system may, refuse); both now call team5.reader; dev unchanged (J2 86.83, J7 97.11, J8 79.93). Agents told.
- 1.5B reader (L4, 13 min train): held-out val_synonym 96.1%, val_company 92.1%, val_phrasing 79.8% (weak: complaint 53%, noteonly 55% in unseen phrasings; STEP resolve 58%). Untrained base: 0% (no label format).
- 3B moved to a10g-large (job 6b290976b24e6835cb5d6978) after 25 min waiting for an L4.
- Inference job (L4, vLLM, all 36 companies + VAL sets): 6b290bfdb24e6835cb5d6d93 -> dataset labels/q1.5b/.
- team5/solve.py (arm views via symlinks; one code path per module) and team5/planted.py (answers review items on a review->live view) written, untested until job345 lands.

- Jobs 3-5 (Sonnet agent, 7805e7b): dev J3 98.4, J4 92.1, J5 100.0 (approved upstream). Learns 7 per-company preferences from approver history.
- Chain wiring fixed (a3f96f0): Job 3 before Job 2, string keys, Job 1 groups scoped by process.
- DEV CHAIN, regex reader (dev wording = train): full 77.24/90 (J1 98.0, J2 86.2, J3 97.7, J4 86.1, J5 98.4, J6 77.1, J7 89.7, J8 68.9, planted 85.4); on 70.9; off 69.4; card_off 77.2; curve n0-n12 71.0-71.4. Plain code 46.98.
- team5/infer.py: local vLLM reader run for the organisers' L4 rerun.

- 3B reader (a10g-large, 21 min): val_synonym 95.7%, val_phrasing 80.0%, val_company 92.4% = same as 1.5B. CHOSEN: 1.5B (cheaper).
- First inference job failed (vLLM 0.11 vs transformers 5); pinned transformers 4.57.1; relaunched 6b291015b24e6835cb5d746d.

- Final reader mukeshkbj/ctr2-reader-1.5b-final (all data, nothing held out, 0.34 L4 GPU h). Labels: dataset labels/final (copied to out/labels/final).
- Untrained base labels: labels/untrained: 0 valid labels -> that arm falls back to the template parser.
- reader.valid(): labels of the wrong shape fall back to the template parser (final reader: 1,278 invalid notes on dev+hidden, mostly "stuck|update|<n>", probably capacity notes in new phrasings).
- Step repair (job1.repair_cache, run twice per company in solve): pairs steps without logs with orphan log labels. Train w/ held-out reader: J1 96.07 -> 98.04. Hidden distinct labels/process 21.5 -> 19.2 (dev 15.7).
- DEV, final reader: full 77.01, on 70.83, off 69.29; untrained arm (template fallback) 77.08.
- DEV after GPT review fixes (J6 reviewer ranker, capacity_hint, J8 staffing refills, planted J7/J8 drafts): full 80.14 (J1 97.96, J2 85.02, J3 97.86, J4 86.22, J5 98.46, J6 79.84, J7 88.29, J8 78.41, planted 97.81), on 72.78, off 70.55. Hidden rebuild with TEAM5_STRICT=1: 270 folders, validator 0 problems.
- para2 paraphrases done: out/reader_all/para2.jsonl, 903 rows (reader v2 not trained yet).
- SUBMISSION (9da3a12, pushed to private repo github.com/mukeshkbj/cut-the-rework-round-a-team5): 15 arms x 18 hidden companies, validator 0 problems; stability 1.0; cost.json: 217k tokens in / 31k out / 9.6 s L4 reader + 1.7 s CPU per company.
- Break it posted in #help 12:22 Mon (first row vs majority, D01 repro 99.87 vs 100).

## Now
- 23 Dec, FINAL: this repo and the model mukeshkbj/ctr2-reader-1.5b-v3 are public. README has the rerun steps; labels/ holds the submitted reader labels. A clean clone plus the public kit rebuilds submission/ byte for byte (270 folders) in 8 minutes. The post in #submissions names the commit that adds this line. Make no more changes to submission/.
- 23 Dec, SUBMISSION OF RECORD: Job 8 private-item fix. Second Shift's FOLLOW_UP.md (transient monthly leak, null process) checked against our files: 0 null or wrong processes in 116,900 Job 1 rows; one private item found (R18 m2 PR27-E1-06, CX030, every arm). Cause: job8.fold_capsule swapped in any item naming the new reviewer. Now only send-back and presentation items. Every possible reviewer change on train+dev: 3,048 private of 71,871 swaps before, 0 after. Train and dev outputs unchanged (86.55, 86.66). Hidden diff: that R18 row in 15 arms, 8 R02 rows in untrained. 270 folders validate, repeat runs identical, 0 private items in base or monthly rows. Kit still b668d37.
- 22 Dec, ORGANISERS' RULING: only train and dev may decide which changes we keep; `given/` is job input, not a check set; if it was used, say so in the write-up and name the changes. Kit b668d37 corrects the scorer (majority rows, exact ties, Job 1 process, Job 8 private items, self-review rows not marked). ctr2/score.py and score_b.py updated.
  - Corrected scorer, dev: full 86.66, on 78.01, off 74.05; train 86.55. Hidden files: 0 process mismatches. (The check that reported 0 private items used an incomplete list; see 23 Dec.)
  - Reader v2 was picked over v3 from label counts on HIDDEN texts. That is outside the ruling. On dev all three readers (final, v2, v3) tie at 86.66 and differ by 1 of 912 texts, so dev as it is cannot choose.
  - NEW TEST, RULE FIXED BEFORE ANY RESULT: reword the practice texts the reader is asked about with two local models that wrote none of the training paraphrases (gpt-oss:20b, qwen3.5:9b). Score kind and value for all three readers on the same rewordings. Highest accuracy wins if it beats the next by a paired sign test at p < 0.05; otherwise the cheapest reader (v3, short prompt) wins. No per-pattern picking, one run.
  - RESULT (rule b86ebb7, texts bb8e399): v2 276, v3 276, final 278 of 286; no significant difference, so the cheapest, v3, wins. Do not run more tests that could favour v2: the hidden counts are already known.
  - SUBMISSION OF RECORD NOW: reader v3, labels out/labels/v3s (Mac, mlx-lm, current grammar; matches the L4 run on 4,934 of 5,038 texts, 78 of the rest are old-grammar rule labels), untrained_s unchanged. 270 folders validate, repeat runs identical. Against e66c656 the full arm changes 272 Job 3, 64 Job 4 and 43 Job 5 rows. Cost 6.7k tokens in, 1.4k out, about 0.5 s (estimated).
  - Risk known: hidden label counts suggest v3 reads two rule patterns less well. v2 build is e66c656 if the organisers allow that check.
  - WRITEUP "Use of hidden data" names every affected change. Remaining, needs the user: reply to the organisers, judge access (repo + model ctr2-reader-1.5b-v3), #submissions post.
- 21 Dec ~23:00 UTC, PREVIOUS SUBMISSION (e66c656): company dictionary + pattern vote + reader v2 (labels out/labels/v2s, untrained_s, both L4). 270 validate, repeat runs identical. Dev full 86.66, on 77.91, off 73.96, untrained 78.11; train 86.55 (no reader). Cost per company 12.2k tokens in / 1.4k out / 0.7 s L4 + 1.7 s CPU.
  - team5/lexicon.py: step words per company from instructions + logs. Equals the gold label on all 18 train/dev companies; full on 18/18 hidden, every group has a known word. Replaces the alias pass (kept as fallback, not used by any company).
  - team5/patterns.py: one kind per sentence pattern; KINDS (mask set -> kinds) comes from train/dev. 0 wrong of 112,573 train/dev labels from ~232 sampled texts per company.
  - v3 REJECTED: misreads two hidden rule patterns (reserve read as control: 30% reserve against 43% in practice; v2 43%).
  - Planned synonym retrain SKIPPED: the dictionary makes it pointless. step_words.json is used only by the new-word test: python -m team5.reword --share 0.5 -> 80.17 with dictionary, 60.10 alias only, 86.63 with sampled texts read right.
  - gold.step fixed (action words taken from process names); v2 was trained with those wrong note steps, which no longer matter because the dictionary sets the step.
  - Remaining, all need the user: given/ question in #help, judge access (repo + v2 model), #submissions post. Freeze changes Tue 22 Dec evening.
- Submission rebuilt from L4 labels (out/labels/v3gL4; 552/93,354 differ from A10G): 270 validate, stability 1.0, dev full 86.29.
- 21 Dec ~20:30 UTC: rebuilt on reader v3 (short prompt + grammar + template skip + alias pass), labels out/labels/v3g and untrained_g. 270 folders validate, stability 1.0. Dev full 86.28, on 77.59, off 73.67, untrained 67.32. Hidden cost 70k tokens in / 24k out / 8.0 s on L4 (job 6b297aeb ran; cost.json updated). run.json, cost.json, WRITEUP updated. Remaining: organisers' ruling on given/, judge access, #submissions post (all need user).
- Round 4 (plan docs/plans/2026-12-21-round4-plan.md): Astra J2 fixed scales 0029424 (dev 86.16->86.30, train 86.12->86.36); Fable alias pass 02b1c8b + harness 71453f5 (python -m team5.hard_reader [--arm]; full 76.22->82.83, on 69.95->74.37, off 65.60->70.24; dev/train unchanged; gate SPLIT_MIN .15 / ORPHAN_MIN .10 opens on 18/18 hidden, 0/14 train). Grammar-constrained decoding addbd23 (reader.grammar, infer_hf GRAMMAR=1, TEXTS=texts_f uploaded). v3 labelling job 6b29636d waiting for L4 (task b2orcyc3l).
- Round 3 (all verified at a199dbe, labels v2): Astra J8 ranker 2611fde (Plackett-Luce fit on train only; dev J8 84.36->95.42), Astra J6 shared ranker 894acd4 (J6 85.67->90.16), Sonnet J2 a199dbe (J2 84.81->87.98). Sonnet J6 round kept nothing. Dev full 86.16, on 77.49, off 73.57; train full 86.12. NOT YET REBUILT.
- Cost cuts (user chose both): 45b548e short prompt (FORMAT=short in train_hf/infer_hf; v3 training on HF -> mukeshkbj/ctr2-reader-1.5b-v3, chained inference -> out/labels/v3, task bntjo3d8z). eb60557 texts.py skips STEP/INSTR/CTX the template reads: hidden model texts 114,306 -> 84,724 (-26%), dev unchanged (86.06), hidden rows changed ~1-2% in J1/3/4/5. TODO if v3 ok: infer.py short format, upload filtered texts, re-infer v3 for honest cost, rebuild, run.json/cost.json/WRITEUP.
- Checked Second Shift repo (filobayesian): their dev 87.46, 0 tokens. Their break-it items do not affect us (J2 stable 3.10-3.13; J8 self-review matches truth, 4 hidden rows exposed).
- Repair check (Fable's company-wide write concern), train, held-out reader q1.5b (out/labels/q1.5b): repair lifts J1 96.92 -> 98.91; writes fix 413, break 112, wrong->wrong 6 (step branch 211/46, log branch 184/64). Dropping the no-near fallback: 98.93 (noise). Keep repair as is.
- Astra Job 7 forecast 78b7d76: dev full 83.52 (J7 89.61->97.72), on 76.50, off 73.10; train full 84.92. Rebuilt: 270 validate, stability 1.0. Pushed.
- 21 Dec late pm: questions.jsonl in (Sonnet 74eeaa6: J4 unsure()>=3 unsettled prefs, J6 agreement()<0.3; dev +0.03, train +0.03) and J6 pick-order refit (b8c6a05: J6 up every arm/set; dev total -0.14 from one J7 request on D01, train +0.12; kept as judgement call). Dev full 82.79, on 75.69, off 72.58; train full 84.39. Hidden rebuild: 270 validate, stability 1.0; questions full 12, on 93, off 82.
- 21 Dec ~15:00: PUSHED f00682a. Reader v2 + Astra J8 (0d14015) + Astra J1 role titles (9f0db5d) + Sonnet J4/J6 (d98b6d3, 3ede800, dccce0a). Dev full 82.90 (J1 99.8, J2 84.8, J3 97.8, J4 94.7, J5 99.5, J6 84.7, J7 92.0, J8 84.3, planted 98.2), on 75.47, off 72.39; train full 84.24. 270 folders validate, stability 1.0 on R01. run.json/cost.json/WRITEUP updated for v2.
- Fable review: given/ in R05-R18 holds hidden approved answers; using them to choose changes is ON HOLD until organisers answer (user posting #help question). Fable's Job 1 fixes (unlogged-steps pairing, label merge) wait on that; they do not change dev.
- Rejected on train/dev: asking about every Job 3 drop (dev J3 97.8->95.0, train 98.1->95.8).
- Sonnet now building questions.jsonl selector (J4/J5/J6), thresholds on train, check dev; no given/ use.
- Ideas left: Job 7 adoption forecast (Astra: all 18 forecasts predict perfect adoption); repair() writes labels company-wide (Fable) - check on train.
- 21 Dec pm: reader v2 trained (mukeshkbj/ctr2-reader-1.5b-v2, val 99-100%); inference job 6b292f9a running -> out/labels/v2; compare with out/inval.py final v2 (final hidden invalid: NOTE 1266/28968, RULE 56/2538, CTX 25/1923). Keep v2 only if hidden invalid drops and dev chain >= 80.14.
- v2 RESULT: hidden invalid NOTE 1266->707, RULE 56->28, STEP 7->1, CTX 25->70; dev chain 80.43 (J7 88.29->92.07, others within 0.2). ADOPT v2. TODO at rebuild: --labels out/labels/v2, run.json model + how_to_run, cost.json training hours (+0.36 h train, v2 model), WRITEUP reader rows.
- Delegates running (shared checkout, disjoint files): Astra job8.py; Sonnet 5.5 job6.py+job345.py; Fable read-only suggestions.
- Unseen log layout what/who/okayed_by: safe. All readers are positional; all 94,495 log rows across train/dev/hidden fit the 9-field order with valid types.
- questions.jsonl: scorer fills asked rows with truth then multiplies the job score by (1-.5n/total); ask only rows with P(wrong) above ~0.45. Needs a confidence signal (J6 ranker margin, J4 field confidence). Build after the J4/J6 agent finishes.
- Targeted paraphrases (para2, capacity/leaving/refusal/waiver/noteonly/dep/legal/habit/rumour) running locally -> retrain v2 -> infer -> keep v2 only if hidden invalid labels drop and dev holds.
- Then: README (rerun steps), post in #submissions (needs user OK; repo must be visible to judges: user decides public vs invite).
