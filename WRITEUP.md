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

The final reader (v3) is trained on the same data with a much shorter input: a task letter and the text, with no chat template or instruction. Every output is constrained to the label grammar of its task, so no label is invalid. Step names, instructions and context items that the template parser already labels skip the model. Together these cut input tokens per company from 217k to 70k. On the hidden step names v3 and v2 disagree on about 16%, and we have no answers to say which is right; v3's labels are slightly more consistent inside each company, so we chose it.

No hidden company text was used for training, labels or any rule; every pattern in the template parser matches training or practice text. One phrase taken from a hidden-set critique had slipped into the fallback parser (2 hidden rules); we removed it before submitting.

**The scaffold.** Python does each job from the labels:

- **Company-local aliases.** Steps in one approved history group are the same step, so their labels should agree. On dev they disagree in 0 of 652 groups; on the hidden companies in 971 of 2,312 (42%). Where a company shows that, we give each group its majority label, treat words that always carry one action or object as that company's aliases, and relabel. Without approved history the same is done from log labels that no checklist step claims. A synthetic harness (`python -m team5.hard_reader`) misreads 20% of the step words on the training companies: the pass lifts that chain from 76.2 to 82.8 and changes nothing on dev or train.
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
| Phrasing errors that were complaint vs check-in | 1,082 of 1,198 (the note kind is in the file, so no job uses that part) |
| Dev chain, full arm, trained reader | 86.3 of 90 (plain code 47.0); train 86.4 (measured with v2 labels) |
| Dev per job, full arm | J1 99.8, J2 89.5, J3 97.8, J4 94.8, J5 99.5, J6 90.2, J7 97.6, J8 95.5, approver prediction 98.3 |
| Dev arms untrained / off / on / full | 67.3 / 73.7 / 77.6 / 86.3 |
| Harness with misread step words, full arm | 76.2 without the alias pass, 82.8 with it |
| Cost per company | reader: 70k tokens in, 24k out, 8.9 s on an A10G (the L4 queue did not give a machine); Python: 1.5 s on CPU |
| Training | 0.25 L4 GPU hours for the final model; 1.51 for all training runs |
| Repeat runs | identical (greedy decoding) |

Dev uses the training wording, so dev scores overstate the hidden set. The held-out rows are the honest estimate of how the reader handles new wording.

**Repairing misread steps from the company's own logs.** A misread step name no longer matches its log label, so the step looks dead. In the same entity and process, its logs then sit under a label no checklist step claims. We pair the two. On training companies, with the first reader, which never saw a third of the synonyms, this lifted Job 1 from 96.1 to 98.0. On the hidden companies it cut the distinct step labels per process from 21.5 to 19.2 (dev: 15.7).

## Lessons

- **Reviews by other models paid.** GPT-6.3 Astra, DeepSeek V4.1 and Claude Fable 5.2 reviewed the entry; fixes by GPT-6.3 Astra and Claude Sonnet 5.5 (Job 8 state, Job 1 role titles, Job 2 scales, Job 4 error rates, the staffing ranker, approver questions, Job 7 forecasts, company aliases) raised dev from 77.0 to 86.3. Each fix was kept only if it held on train as well as dev.
- **Measure on held-out wording, not dev.** Dev shares the training phrasings, so the template parser reads dev perfectly. Holding out a third of synonyms, a third of note phrasings and two companies showed where the reader fails.
- **Most "errors" did not matter.** Nine in ten phrasing errors confused a complaint with a check-in, and the note kind is already a field.
- **A 3B model was no better than 1.5B** (95.7 / 92.4 / 80.0), so we kept the smaller one.
- **Structure beats cue words.** The step id of an unseen word is often fixed by where it sits: the same step in the same process at every entity.
- **One process key fixed three jobs.** Grouping Job 1 steps without the process merged steps across processes. Adding it raised the dev chain from 66.1 to 77.2.

## Dead ends

- Cue lists copied from hidden phrasings. Two helper modules first did this. It breaks the no-hand-labelling rule, so we removed them; the dev scores were unchanged.
- An untrained reader. The base model given the same prompt and grammar returns valid but mostly wrong labels: the `untrained` arm scores 67.3 on dev against 86.3 trained. Without the grammar it almost never produced the label format at all.
- Asking about every step Job 3 would drop. It costs more credit than it recovers.

## Break it

The scorer uses the first row for a step in Jobs 4, 5 and 8 (score.py:136, :149, :200), while FORMATS.md says the majority counts. Posted in #help with a D01 repro.
