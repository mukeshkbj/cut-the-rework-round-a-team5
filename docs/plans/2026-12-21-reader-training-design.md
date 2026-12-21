# Trained reader: training design (v2, after GPT-6.3 Astra and Grok 4.7 critique)

Date: Mon 21 Dec 2026. Deadline Wed 23 Dec 15:00 UK. Solo. Kit: /Users/mukeshagrawal/Hackathon/round-a-team5

## Why a reader
Python keeps the written rules, scoring maths, simulator search and Job 8 state. The model only turns text into a closed label.
Measured: the kit's train-vocab parser reads 100% of train checklist names (0/32,498 fail) and 34.9% of hidden ones
(28,631/44,013 fail: 14,348 no action, 8,088 no object, 6,195 neither). Hidden synonyms seen: "kick upstairs", "bump up",
"remedy", "vet", "tie together", "key in", "levy", "passing-on notes", "hazard level". Logistics is hidden-only.
Label space: 18 canonical actions x 20 canonical objects (baselines/train_vocab.json).
Hidden has one unseen log layout (what/who/okayed_by); a value-type mapper handles it without a model.

## Distinct texts (scale)
train: 14,416 step names, 4,311 log labels, 20,641 notes, 1,921 rules, 1,290 context items
dev:    8,073 / 3,854 / 6,981 / 621 / 385
hidden: 15,804 / 4,318 / 27,217 / 2,392 / 1,643

## Tasks and output formats (one model, a task tag in the prompt)
- STEP (checklist name, log label): `action|object` (closed lists) or `none`.
- NOTE: one of
  capacity|recorded|real ; stuck|action|object ; complaint|action|object ; leaving|person|month ; rumour ;
  refusal|person|family ; waiver|person|rid|skill ; legal_exception|entity|action|object ; habit|entity|action|object ;
  note_only_step|action|object|role ; none
- RULE: control|action|object ; reserve_human|action|object ; reviewer_policy|role|dept ; sla|object|hours ; other
- (maybe) CONTEXT item: presentation | sendback | data_howto | private
Process names, entities, person names, RQ ids are copied by Python (string match), not generated, where possible.

## Labels (no hand-labelling, no hidden data)
Train texts are templated with slots. Write exact regex parsers per train phrasing family; check them against truth/:
every source step in one truth group must get the same action|object; legal exceptions match truth job3 exceptions;
leavers/waivers/capacity match truth job6 gates. Parser output on train+dev = gold labels.

## Generalising to unseen wording (the crux)
Hidden uses ~2/3 unseen step words and 4 of 6 unseen phrasings per fact.
1. Leave-family-out validation: hold out 2 of the 6 train phrasing families per fact and ~1/3 of surface synonyms per
   canonical action/object; that score is our hidden proxy. Dev is not a proxy (its wording = train).
2. Augmentation: paraphrase train texts with a local open model (Qwen2.5-7B-Instruct via Ollama), keeping the label;
   declare in run.json. Also synonym swaps from an open lexical resource (WordNet) for actions/objects.
3. Keep the base model's semantics: low LoRA rank, few epochs, early stop on the held-out families.
4. Structural backstop in Python: within a process every entity's checklist is a near-permutation of the same canonical
   steps, so group by assignment across entities using the reader's scores, not only exact label equality.

## Model and run
Qwen2.5-1.5B-Instruct + LoRA (r=16, alpha=32, all linear), 2 epochs, lr 2e-4, ~60k examples (dedup + balanced per
label), max 64 output tokens; HF Jobs L4, TRL SFT, ~1 GPU hour. Fallback base: Qwen2.5-3B. Merge for vLLM on the L4.
Inference: vLLM, every distinct text once, batch, greedy, ~8 output tokens each; cache per company.

## Eval gates before using it in the pipeline
- Held-out-family accuracy per task >= 90% (exact label).
- Dev end-to-end score >= plain code with the reader swapped in.
- Ablation: untrained base with the same prompt (that is the required `untrained/` arm).

## Open questions
- Is 1.5B enough, or 3B? Is paraphrase augmentation worth its time vs synonym swap only?
- Embedding nearest-neighbour as a cheaper alternative/ensemble for STEP?
- Should the model also make decisions (job 3 mode, job 6 ranking, planted verdicts), or only read?

---
## v2 changes after critique (both reviewers agreed unless marked)

1. Label set extended:
   - INSTR: clear | judgement | ordinary (Job 3 mode). Train keyword lists hit 81.5% of train instructions, 40.7% of hidden.
   - EVENT (Job 8): leave | clearance_withdrawn | reserve_human | agent_fail | new_approver | merger | system_replace |
     demand_surge | role_fold | no_change, with the affected ids and replacement values.
   - DEPENDENCY: predecessor|successor (Job 7; hidden says "upstream of", "relies on what ... produces").
   - CONTEXT: presentation | sendback | data_howto | private | irrelevant.
   - RULE reviewer_policy gains the task family; RULE reserve_human gains hidden-style wording ("keeps X in human hands").
   - NOTE note_only_step must cover "checklist leaves out" / "off the books" (0 train hits, 293 hidden).
   - Numbers are copied by slot role, never by position (hidden capacity notes sometimes state real hours first).
2. Alias-evidence tool (GPT, verified on hidden inputs): within one company the same step shows up in checklist names,
   instructions ("Carry out the X task") and log labels. Linking surfaces that co-occur on the same entity+process gives
   20 object clusters, each anchored on a known synonym; every unseen verb got exactly one canonical vote.
   The model calls this generic tool and combines its evidence with its own reading; conflicts abstain.
3. Validation: hold out whole phrasing families (3 of 6, closer to hidden's 4 of 6) AND whole companies.
   Dev is a no-regression check only (dev wording = train). Track rare-class recall, slot accuracy, false Job 8 changes.
4. Recipe: 1 epoch, LoRA r=8-16, ~20-25k balanced examples, constrained decoding into the closed label sets.
   Base: bake-off Qwen2.5-1.5B vs 3B on 500 held-out examples first (reviewers split); keep the smaller if within 2 points.
5. Augmentation: template recombination with new lead-ins/sign-offs, number-order reversal, numeric distractors.
   No WordNet (cannot produce "kick upstairs", "levy"). Local paraphrase only if held-out stays weak.
6. Decisions stay in Python (gates, overrides, simulator, Job 8 state). Approver preferences come later from
   truth/prefs.json + context/approver/ as a small learned head, evaluated leave-company-out.
7. Python fixes regardless of model: dates like "27 May 2028" (3,064/9,439 hidden certs), the new log layout.
