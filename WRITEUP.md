# Team 5, Round A: a trained reader with a Python scaffold

Mukesh, solo. Qwen2.5-1.5B-Instruct with a LoRA reader; everything after reading is plain Python.

## What we built

The organisers' figures show where the points are. Plain code scores 27.6 of 90 on the hidden companies; the same rules with perfect reading score 44.8. A general 7B model did no better than the lookup table (27.5). So the first job was a reader that survives new wording. The second was the approver preferences that no rule states.

**The reader.** One small model turns every text into a short label from a closed set:

| Text | Label |
|---|---|
| Step name, log label | `action|object` (18 actions × 20 objects) |
| Note | capacity, leaving, rumour, refusal, waiver, dependency, legal exception, local habit, stuck, complaint, step found only in notes |
| Rule | reserved to a person, control, SLA hours, written reviewer |
| Instruction | clear, judgement, ordinary |
| Context item | private, how-to, send-back, presentation, irrelevant |

Labels for training came from parsers we wrote for the training templates. We checked them against the truth files: legal exceptions 1,199 of 1,229 found with none false; controls 660 of 703 found with 2 false. A local Qwen2.5-7B paraphrased 2,970 training rows in two runs; 2,695 kept every number, name and id. The second run (903 rows) targeted the note and rule kinds the first reader most often mislabelled; it cut invalid labels on hidden notes from 1,266 to 707 and raised dev from 80.14 to 80.43, so we kept it.

The final reader is v2. Every output is constrained to the label grammar of its task, so no label is invalid. We trained a third reader (v3) with a shorter prompt and used it for one build. It misread two rule patterns on the hidden companies, so we went back (see "How we check without answers").

**The company dictionary.** Hidden companies use new words for the same steps, and a small reader gets some of them wrong. But each company explains its own words. A step's instruction names the same object as the step's name, often in another word. A log row and a checklist step for the same entity, process and object usually name the same action, again in other words. `team5/lexicon.py` counts these links and merges the words into 20 objects and 18 actions. Each group takes the class that most of its known words have, and the reader names a group with no known word. On all 18 training and practice companies the result equals the correct label for every step name, log label, note and rule. On the 18 hidden companies every group holds at least one known word, so the step names need no model call.

**One kind per sentence pattern.** Staff notes that differ only in names, steps and numbers say the same kind of thing. `team5/patterns.py` masks those parts, groups the notes and rules by pattern, and gives each pattern one kind by vote. The kinds a pattern can have come from the training companies: a note with an entity, a step and a process but no rule number is always a local habit, for example. The reader decides only where more than one kind is possible. It needs five texts per pattern, so it reads about 280 texts per company where it used to read 5,200.

No hidden company text was used for training, for labels or in any rule. Every pattern in the template parser and every kind in the mask table comes from the training or practice companies. We did look at counts over the hidden texts to check the method and to choose between readers, as described below. The dictionary is built at run time from the files of the company being solved.

**The scaffold.** Python does each job from the labels:

- Job 1 keeps the baseline's rules and drops every step whose logs show no runs. On dev, every step with no log rows was dead (136 of 136). When a group role and a department role share a title, the department role owns the work.
- Job 2 recognises that every department uses one of four sponsor weight vectors and picks it from last year's approved ranking. It scores the criteria on fixed volume, rate and wait scales, and recovers true volume levels for the automation forecast.
- Jobs 3 to 5 learn seven per-company preferences (strictness, review rights, autonomy, deadline triggers, evidence, data, lean reset) by checking which setting reproduces the company's own approved history. Job 4 recovers each step's error rate exactly from the whole-percent rounding in the logs, and flags a deadline risk from long waits.
- Job 6 applies every gate. A Plackett-Luce ranker fitted on the training companies proposes a team for each staffing-approver kind, and each proposal votes with the probability of that kind.
- Job 7 searches plans with the kit's simulator under the sponsor's appetite, learned from past plan decisions. Its adoption forecast allows for staffing escalations, uncertain step removals and unmatched reservations, and replans waves that would slip.
- Job 8 keeps state month by month and changes only what each event touches. Staffing changes reuse the same ranker and Job 6's gates, and stop calls survive agent changes.
- The solver asks the approver (`questions.jsonl`) only where its own evidence leaves a row near a coin flip: a Job 4 row that three or more unsettled preferences would each change, or a Job 6 team the approver model gives under 0.3. An ask costs half a row, so it pays only when the row is wrong most of the time; asking about every Job 3 drop lost 2 to 3 points on train and dev, and we dropped it. Thresholds come from train; dev confirmed them.
- Approver prediction answers each draft's question with the same code and approves only when the draft agrees.

Each arm runs the same code on a filtered view of the company folder.

## Results

| Measure | Result |
|---|---|
| Reader, held out (synonyms / companies / phrasings), first 1.5B model | 96.1% / 92.1% / 79.8% |
| Dev chain, full arm | 86.7 of 90 (plain code 47.0); train 86.6 (no reader; every label right) |
| Dev per job, full arm | J1 99.8, J2 91.8, J3 98.4, J4 95.4, J5 99.6, J6 90.2, J7 97.0, J8 96.0, approver prediction 98.6 |
| Dev arms untrained / off / on / full | 78.1 / 74.0 / 77.9 / 86.7 |
| Dev with 50% of step words replaced by unseen ones, no reader | 80.2 with the dictionary, 60.1 without; 86.6 when the sampled texts are read correctly |
| Cost per company | reader: 12.2k tokens in, 1.4k out, 0.7 s on an L4; Python: 1.7 s on CPU |
| Training | 0.36 L4 GPU hours for the final model; 1.51 for all training runs |
| Repeat runs | identical (greedy decoding) |

Dev uses the training wording, so dev scores overstate the hidden set. The new-word test is the better guide for step names: `python -m team5.reword` swaps step words in the practice companies for synonyms from two local open models that saw only the training words. It leaves the note sentences as they are, so it does not test new sentence patterns.

**How we check without answers.** The dictionary gives a second reading of every hidden step, so it can grade the reader. These are agreement rates, not scores:

| Reader on the 18 hidden companies | v2 | v3 |
|---|---|---|
| Step names and log labels, same step as the dictionary | 78% | 80% |
| The same, after our earlier alias pass | 88% | 91% |
| Rules read as reserved to a person (training and practice companies: 43%) | 43% | 30% |
| Rules read as controls (training and practice companies: 35%) | 34% | 46% |

v3 is a little better on steps, which no longer matters, and clearly worse on rules. With v2, the shares of note kinds, instruction kinds and context kinds are also close to the training companies.

**Fallback.** When a company's records do not give a full dictionary, the solver uses our earlier method: the reader labels every step, an alias pass relabels words that approved history shows to be the same, and steps without logs are paired with log labels that no step claims. None of the 36 companies needs it.

## Lessons

- **Reviews by other models paid.** GPT-6.3 Astra, DeepSeek V4.1 and Claude Fable 5.2 reviewed the entry; fixes by GPT-6.3 Astra and Claude Sonnet 5.5 (Job 8 state, Job 1 role titles, Job 2 scales, Job 4 error rates, the staffing ranker, approver questions, Job 7 forecasts, company aliases) raised dev from 77.0 to 86.3. Each fix was kept only if it held on train as well as dev.
- **Measure on held-out wording, not dev.** Dev shares the training phrasings, so the template parser reads dev perfectly. Holding out a third of synonyms, a third of note phrasings and two companies showed where the reader fails.
- **Most "errors" did not matter.** Nine in ten phrasing errors confused a complaint with a check-in, and the note kind is already a field.
- **A 3B model was no better than 1.5B** (95.7 / 92.4 / 80.0), so we kept the smaller one.
- **Read the structure before training more.** We planned a fourth reader with 30 synonyms per word. While building its test we saw that the instruction repeats the object in other words. Counting those links solved the step names on every company, with no training.
- **A better model on one measure can be worse on another.** We chose v3 because its step labels were more consistent. We had not compared rule kinds with the training companies, and that is where it was wrong.
- **Our own labels had errors.** The first template parser took action words from process names, so 5% of the note labels and 46 rule labels in training had a wrong step. The dictionary now sets that part of the label.
- **One process key fixed three jobs.** Grouping Job 1 steps without the process merged steps across processes. Adding it raised the dev chain from 66.1 to 77.2.

## Dead ends

- Cue lists copied from hidden phrasings. Two helper modules first did this. It breaks the no-hand-labelling rule, so we removed them; the dev scores were unchanged.
- An untrained reader. The base model given the same prompt and grammar returns valid but mostly wrong labels: the `untrained` arm scores 78.1 on dev against 86.7 trained, although it also gets the dictionary. Without the grammar it almost never produced the label format at all.
- Asking about every step Job 3 would drop. It costs more credit than it recovers.

## Break it

The scorer uses the first row for a step in Jobs 4, 5 and 8 (score.py:136, :149, :200), while FORMATS.md says the majority counts. Posted in #help with a D01 repro.
