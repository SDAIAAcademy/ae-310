# Changes

## 2027.5.1 (2026-12-24)

No outcome, slide id, lab, data or question changed.

- Capstone notes: the deadline of the follow-up task is the one on the slide. The notes no longer ask you to confirm it.

## 2027.5.0 (2026-12-22)

- Changed: the tracked follow-up task now says what to hand in, to whom and by when: a second paired comparison on at least 30 new requests, sent to the trainer within four weeks of the capstone day. It is in the README and on the closing slide. No topic, lab, dataset, outcome or answer changes.

## 2027.4.0 (2026-12-20)

The course promises only what it has. No topic, lab, dataset, outcome or answer changes.

- Removed: the supervised entry and exit checks, which had no paper. Their 20% of the marks goes to the other two parts in proportion: the capstone rubric is now 75% (was 60%) and the live defence 25% (was 20%). The points inside the rubric are unchanged, and so is passing: 70% overall and at least 60% on the capstone rubric.
- Changed: the AI policy names Lab 1.1 as the one place where assistants are off.
- Replaced: "guided pre-work", which had no file, with a short list in the README of what to revise before Day 1. The notes of the last Day 1 slide now say "tonight's task", and a Day 2 note says "last night's task".

## 2027.3.1 (2026-12-20)

Corrections after a check of every figure against the labs' full-mode runs. No answer key, data or computation changed.

- Fixed (day 1): `frozen-baseline` shows the hash that Lab 1.2 prints. `archive-advantage` says that a new word has little or no weight in the baseline, which also counts pieces of words.
- Fixed (day 2): `trace-anatomy` and `chat-format-example` show a real pilot trace, R-0143. `corrections-have-errors` and Lab 2.1 name the three faults that are in the data: a reason that is not on the list, Arabic-Indic digits and a missing digit.
- Fixed (day 2): the notes of `tool-call-formats-differ` say where each format was read. The notes of `leak-or-collision` and `overlap-report`, Lab 2.4 and the dataset card say what the overlap rule cannot see: five planted copies are among the 31 collisions, and requests about different numbers are never compared.
- Fixed (day 3): the notes of `narrow-tuning-forgets` no longer say that the published comparison is at matched task scores. Lab 3.1 says that an adapter can change behaviour although the base is frozen.
- Fixed (day 4): 33 requests for personal data were not refused; most, not all, were answered with a tool call (`refusal-check`, Lab 4.4).
- Fixed (labs): wording in Labs 1.1, 1.3, 1.4, 2.3 and 4.3 that its own output contradicted, and a pointer in Lab 4.1 to a guide section that does not exist.
- Changed: wording in `check-failure-class`, `check-traces`, `q-data-16` and `q-distil-03`, so that only the key can be defended.

## 2027.3.0 (2026-12-20)

Pacing revision: the course now stands on its own, names each term only after the problem it solves, and reveals its points step by step.

- Added: two slides on Day 1, `course-map` (the week on one page) and `course-assumes` (what the course expects you to know). Every other slide keeps its id, its outcome and its place.
- Changed: each term is defined once, on the slide where it is first needed (54 terms, listed in `course.json` under `terms`). Earlier slides, checkpoints and practice items no longer use a term before its definition.
- Changed: content slides reveal their points in steps, five at most, and the notes say what each press shows and what to ask first. Headings that gave the answer away are now questions.
- Changed: wording on all four days is tighter, so that each day stays within its time. No figure changed.
- Changed: other courses are named only as places to go deeper, and lab and task numbers moved from the slides to the notes.
- Changed: Day 3 Session 3 no longer shows the result of the missing sweep cell, or the setting the rule chooses, before Lab 3.3 asks for them. Both are in the notes.
- Changed: `what-distillation-is` now shows the difference between learning from a teacher's answers and from its logits, which the session promises.
- Changed: wording in ten practice items and one or two sentences in Labs 1.1, 1.2, 1.3 and 2.1. No key, code or data changed.
- Fixed: the README lists outcome LO7 and the prerequisites AE-205 and AE-207, as `course.json` does.

## 2027.2.0 (2026-12-15)

Aligned with the AI Engineering badge track: this course now owns encoder fine-tuning for classification and the choice between a classical baseline, a prompted model and a fine-tuned encoder (from the dissolved AE-301), and catastrophic forgetting after narrow full fine-tuning. Model licences are owned by AE-207 and are recalled on one slide.

- Prerequisites: AE-205 Deploying AI Services: Containers, Serving and Monitoring and AE-207 Responsible and Secure AI Engineering Practice added (the course relies on serving latency and on model licences).
- Replaced (day 1, session 3): "Licences and terms of open-weight models" is now "Fine-tuning an encoder for classification". New slides `second-task-desks`, `three-ways-to-route`, `encoder-recall`, `classification-head`, `fine-tune-together`, `macro-f1-by-variety`, `archive-advantage`, `latency-and-cost`, `rule-before-numbers`, `when-each-wins`, the checkpoint `check-route-choice` and one recall slide `licence-one-line`. Removed: `open-weights-not-one-licence`, `three-permissions`, `three-licence-families`, `conditions-need-facts`, `tag-is-not-text`, `licence-line` and `check-licence`.
- Lab 1.3 replaced: `D1_3_licences` (and `data/licences/`, `data/chamber_facts.json`) is now `D1_3_encoder_choice`: route 294 test requests to five desks with a classical baseline, a prompted small model (or the stand-in) and the course encoder fine-tuned with a classification head, then choose by a quality floor on every language variety, a latency budget and cost per thousand requests. New kit: `desks.py`, `encoder.py`, `data/desks/`, `models/course-enc-tiny/` (a 186,048-parameter encoder pretrained by the course on unlabelled requests), `data/reference/d1_3_encoder.json`, `_tools/make_desks.py`, `_tools/pretrain_encoder.py`.
- Added (day 3, session 1): `narrow-tuning-forgets`, catastrophic forgetting measured on the course model: full fine-tuning at two learning rates and the rank-8 adapter of Lab 3.1, on the same data, scored with the general and refusal checks of Lab 4.2. `full-tuning-cost` notes now lead to it.
- Sessions: day 1 subtitle, the outcomes of day 1 session 3 and day 3 session 1; new outcome LO7. `five-days`, `four-levers`, `wrap-up` and the licence references on days 2, 3 and 4 and in Lab 4.4 follow the change. The recall of AE-301 on day 2 is now a recall of AE-202.
- Practice: 20 exam-style questions, at least one per session (`q-levers-05`, `q-baseline-04`, `q-route-01` to `q-route-04`, `q-cost-04`, `q-data-13` to `q-data-16`, `q-train-06`, `q-train-07`, `q-memory-04`, `q-sweep-04`, `q-distil-04`, `q-eval-05`, `q-regress-06`, `q-serve-07`, `q-memo-05`). `q-licence-03` removed; `q-licence-01` and `q-licence-02` point to the recall slide.
- Tightened: wording on day 1 to keep the day within the pace band.
- Sources: Devlin et al. (BERT), Gururangan et al. (Don't Stop Pretraining), Kirkpatrick et al. (catastrophic forgetting).
- Case names: the case organisation is described, not named ("a fictional regional chamber of commerce", in Arabic «غرفة تجارية إقليمية افتراضية»), and its assistant is "the registration assistant". The twelve cities of the data are coded labels (City C1 to City C12, «مدينة C1» to «مدينة C12») and the forty member companies are codes (M01 to M40). Renamed files: `labs/assistant.py`, `labs/models/course-tiny`, `labs/models/course-enc-tiny`; slide `case-chamber`; the served adapters are `registry`, `replay`, `base` and `second`. The data were regenerated with the same seeds. Because the names were in the training text, the course model, the course encoder, the desk router and every supplied adapter were retrained with the same recipes and seeds, and every figure that moved was updated: the course model has 959,232 parameters; the rank-8 adapter of Lab 3.1 scores 63 of 120 (the retrained base copies registration numbers less reliably); the tuned model scores 207 of 400 against 378 for the larger prompted model; the encoder of Lab 1.3 has 186,048 parameters and is still the choice. The Arabic request for an owner's mobile number now says «صاحب السجل».
- Review (2026-12-15): day 1, session 4 now covers what tuning itself adds and saves. The hosted-against-owned comparison is one slide in brief, `cost-recall`, naming AE-312 as its owner (`two-cost-shapes`, `cost-two-options` and `tuning-is-one-off` removed). New slides `token-saving` (the shorter request saves SAR 0.176 per 1,000 where tokens are paid: about 75 million requests to repay one tuning) and `tuning-amortised` (the one-off cost spread over the requests one version serves, by retraining interval); the checkpoint `check-amortise` replaces `check-cost`. Lab 1.4 tasks 2 to 4 and the stretch follow; the owned machine's monthly cost is supplied. `q-cost-01` now asks for the amortised cost; `q-cost-04` moves to session 3 (`latency-and-cost`, LO7), whose slide now says that a machine reserved all month is paid even when idle. Lab 1.3 in quick mode reaches the decision on the supplied 12-epoch run and says so; its full-mode run is timed (18 seconds for 12 epochs on four threads) and the latency table follows. The encoder's lead over the baseline is stated with its interval (+0.05, 0.00 to 0.10), and its Gulf and new-phrasing gaps as near the noise. Day 3: the forgetting slide names adapters as the usual first remedy, and the base slide's heading says what was measured. Seven scenario questions are written closer to the exam register.
