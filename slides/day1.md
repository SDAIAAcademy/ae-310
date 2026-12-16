---
course: "Model Adaptation: Fine-Tuning, Distillation and Small Models"
code: "AE-310"
version: "2027.2.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-310/slides/day1.html"
---

# Model Adaptation: Fine-Tuning, Distillation and Small Models

## Day 1: Decide whether to adapt

Sort the failures, freeze the baseline, choose how to route requests and count the cost before any training

#### [day1#title] Decide whether to adapt

*SDAIA Academy · Model Adaptation: Fine-Tuning, Distillation and Small Models*

Day 1: Sort the failures, freeze the baseline, choose how to route requests and count the cost before any training

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-310

#### [day1#agenda] Decide whether to adapt

*Today*

- **Session 1 · Prompt, retrieve, tune or distil**: Four ways to change what a model does, and which failures each one can fix
- **Session 2 · The baseline tuning must beat**: A weak prompt flatters tuning: improve the prompt first, then freeze it with its score
- **Session 3 · Fine-tuning an encoder for classification**: A small encoder that read the archive without labels, a head on top, and one table that weighs it against a classical baseline and a prompted model
- **Session 4 · Cost and placement of the options**: What tuning adds and saves per thousand requests, beside the two options and where each processes the data

#### [day1#five-days] Decide, build the data, train, prove it, then defend the decision

*The course in one line per day*

1. **Day 1**: Decide whether to adapt (failures, baseline, routing, cost)
2. **Day 2**: Data for tuning (traces, teacher, templates, cleaning)
3. **Day 3**: Train adapters and distil (16-bit, 4-bit, settings, a behaviour)
4. **Day 4**: Evaluate and serve (paired tests, regressions, load)
5. **Day 5**: Capstone (your own adapted model, defended)

#### [day1#case-chamber] A regional chamber of commerce and its registration assistant

*The case study · fictional, synthetic data*

- Members write in **Arabic and English**: new memberships, renewals, record changes, certificates
- **The registration assistant** turns each request into one call to the registry
- Requests carry personal data and are classified **Restricted**: they stay on the chamber's own servers
- So the assistant runs on a **small open-weight model**, and prompted alone it fails too often

- **The people you work for.** **The director of member services** signs the decision. **The registry desk supervisor**'s team corrects the assistant. **The infrastructure engineer** owns the one accelerator. **The data protection officer** protects the data, **the legal counsel** reads the licences. You are **the machine learning engineer**.

#### [day1#setup-check] Setup check: one notebook proves your environment

*Before session 1*

- Open `labs/00_setup_check.ipynb`, in Colab or locally with `uv`
- It imports every library, reads one data file and loads the course model
- Without a key, a **scripted stand-in** answers, and every lab says so

- **Two kinds of model in this course.** Days 1 and 2 **call** free hosted models. Days 3 and 4 **train** the course model on a processor, or an open-weight model on a GPU.

### Session 1: Prompt, retrieve, tune or distil

#### [day1#s1] Prompt, retrieve, tune or distil

*Session 1*

- Name what prompting, retrieval, tuning and distillation each change in a system
- Sort the failures of a prompted model into knowledge, format and behaviour
- Assign each failure class to an approach, with counts

Course map: Day 1 of 4, session 1 of 4

#### [day1#four-levers] Each lever changes a different part of the system

*Four ways to change what a model does*

- **Prompt.** Changes the **instructions**. Minutes to try, read again on every request.
- **Retrieve.** Changes what the model **is shown**: a table, a document, a record.
- **Tune.** Changes the **weights**, from your examples. Days of work, then no extra tokens.
- **Distil.** Tuning whose examples come from a **larger model**.

> **Order of cost:** try them left to right; each one skipped is a cheaper fix never tested.

#### [day1#behaviour-not-knowledge] Tuning changes behaviour more than knowledge

*What tuning is good at*

- **Tuning teaches well.**
  - a format, exactly and every time
  - which tool to choose
  - when to stop and hand over to a person
  - a register, a language, a house style
- **Tuning teaches badly.**
  - facts that change: a code table, a fee, a deadline
  - facts seen once in the training set
  - anything you must be able to correct tomorrow

A fact in the weights cannot be edited, cited or dated. A fact in the context can.

#### [day1#narrow-tasks] Small models suit narrow tasks, not multi-step work

*Where a small model belongs*

| A small tuned model fits | It does not fit |
| --- | --- |
| One request in, one structured answer out | A plan of several steps that depend on each other |
| A fixed set of tools and fields | Tools it has never seen |
| Thousands of similar requests | Rare requests that each need judgement |
| An answer a program can check | An answer only an expert can check |

> **The assistant is on the left.** One request, one of five tools, fields a schema can verify. The rare and the odd go to the registry desk through `escalate_to_staff`.

#### [day1#request-to-call] One request in, exactly one tool call out

*The task, once*

- member: We moved our head office to City C5. Please update the record of CR 4064749760. Our partner company holds CR 4071506418; do not change their record.
- tool call: `{"name": "update_record", "arguments": {"cr_number": "4064749760", "field": "city", "value": "City C5"}}`
- graded by code: the same tool and the same arguments as the correct call, or it is wrong

Five tools: `create_membership`, `renew_membership`, `update_record`, `issue_certificate`, `escalate_to_staff`.

#### [day1#three-failure-classes] Three classes, because three different levers fix them

*Sorting failures*

| Class | What you see | Example in the assistant's answers |
| --- | --- | --- |
| **Knowledge** | Right call, wrong fact the model was never given | `"activity_code": "4711"` for information technology |
| **Format** | No call that parses, or one the interface rejects | a sentence, a code fence, a Python dictionary, digits left as ٤٠… |
| **Behaviour** | A valid call that is the wrong decision | renews with an invented number where it should escalate |

#### [day1#larger-model-instrument] The larger model is an instrument: it shows what capability can fix

*Why run a larger model you will not deploy*

| Item | Value |
| --- | --- |
| Small model, right | 27 |
| Larger model, right | 63 |
| Larger model, knowledge failures | 23 |

Lab 1.1, 100 requests, instructions version 0. Stand-in run.

- Where the larger model **also fails**, capability is not the problem: give the model the fact
- Where it **succeeds**, the behaviour exists and can be taught to the small model

#### [day1#class-to-lever] The decision table assigns each class to a lever, with counts

*The evidence for outcome 1*

| Class | Small | Larger | Approach |
| --- | --- | --- | --- |
| Knowledge | 10 | 23 | Retrieval: put the code table in the context |
| Format | 37 | 9 | Prompting first; tuning for what remains |
| Behaviour | 26 | 5 | Tuning, or distillation from the larger model |

> **Read the knowledge row twice.** The rule sorts format first, so the small model's knowledge failures hide behind its format failures. Fix the format and they appear.

#### [day1#check-failure-class] Which lever?

*Checkpoint*

**Question:** The assistant writes valid calls, but for "building materials" it answers with activity code `G-46`. The larger model, with the same instructions, makes the same mistake. What do you try first?

- A. Tune the small model on examples that contain the codes
- B. Replace the small model with a larger one
- C. Put the chamber's code table in the context
- D. Add a stricter output schema

#### [day1#lab-1-1] Sort the failures

Lab 1.1 · 25 min

Run the small model and the larger reference model on 100 requests, grade every answer by code, sort the failures into knowledge, format and behaviour, and fill the decision table. Assistants are off in this lab.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D1_1_failure_sort.ipynb)

- [ ] Run both models on 100 requests (4 min)
- [ ] Grade by code and read ten failures (6 min)
- [ ] Write the rule that sorts a failure (8 min)
- [ ] Fill the decision table (7 min)
- [ ] ✱ Stretch: Split the behaviour failures by language: is one language carrying them?

### Session 2: The baseline tuning must beat

#### [day1#s2] The baseline tuning must beat

*Session 2*

- Improve a prompt with schema hints, context and examples, one change at a time
- Report a score on 100 requests with an interval
- Freeze a baseline: the prompt, the set and the score

Course map: Day 1 of 4, session 2 of 4

#### [day1#weak-baseline-flatters] A weak prompt flatters tuning

*The most common false result in fine-tuning*

- "Our tuned model went from 27 to 85" compares a week of work with **one careless sentence**
- Half of that gain may be available in an afternoon, with no training at all
- The honest comparison is against the **best prompt you could write**

- **What the baseline is for.** The number the adapter must beat on Day 4. If it cannot, the project ends here, cheaply.

#### [day1#one-change-at-a-time] One change at a time, each scored on the same 100 requests

*Method*

**v0** one sentence → **v1** schema hints → **v2** the code table → **v3** the rules → **v4** four examples

> **Each change targets a class.** Schema hints: format. The table: knowledge. Rules and examples: behaviour, as far as words can reach it.

#### [day1#schema-hint] A schema hint tells the model what a call looks like

*Version 1*

Prompt for prompts.SCHEMA_HINT:

```text
Answer with exactly one tool call and nothing else, in this form: <tool_call> {"name": "<tool>", "arguments": {...}} </tool_call>
Tools: create_membership(company_name, cr_number, city, activity_code) … escalate_to_staff(reason)
cr_number is 10 Western digits (convert Arabic-Indic digits). company_name is copied as written. city is the English name.
```

The wrapper · The interface · How to write each field

#### [day1#examples-from-validation] Examples come from validation requests, never from the test set

*Version 4*

- **Validation set.** 120 requests. The source of the four examples, and of every choice on Day 3.
- **The 100 requests.** Analysis and the baseline score. An example taken from here is an answer shown in advance.
- **Test set.** 400 requests from companies no other set contains. Opened on Day 4, once.

> **No personal data in an example:** it is sent with every request.

#### [day1#prompt-scores] Words alone took the small model from 27 to 67 in 100

*Lab 1.2 · stand-in run*

| Item | Value |
| --- | --- |
| v0 · one sentence | 27 |
| v1 · schema hints | 35 |
| v2 · code table | 50 |
| v3 · rules | 52 |
| v4 · four examples | 67 |
| Larger model, v4 | 94 |

#### [day1#interval-on-100] A score on 100 requests carries an interval of about ±10 points

*How sure is 67 out of 100*

**57 to 75** 95% Wilson interval for 67 right out of 100

- v2 scored 50 and v3 scored 52: two requests apart, well inside the noise
- The interval answers "what would another hundred requests give?"
- It does not compare two versions: the versions ran on the **same** requests, and Day 4 uses that pairing

#### [day1#frozen-baseline] A baseline is three things that never change again

*What "frozen" means*

- **The instructions.** Identified by a hash of their text and examples. One edited sentence is a new baseline.
- **The set.** The same file of requests, by name and by content.
- **The score.** Right answers, n, and the interval. Recorded with the model's name and the day.

```json
// file: artifacts/1.2/baseline.json
{"prompt_sha256": "bdf86a63…", "n": 100, "correct": 67,
 "accuracy": 0.67, "interval": [0.573, 0.754],
 "set": "data/requests_100.jsonl"}
```

#### [day1#what-remains] What the best prompt leaves behind is behaviour

*The case for tuning, stated honestly*

- The schema is there, the table is there, the rules are written
- The model still takes the partner's number, still renews where it should escalate
- The larger model, same words: **94**. Room above the baseline: **27 requests in 100**

> **Now tuning has a target.** Not "make it better": remove the behaviour failures that 33 requests in 100 still show, and reach towards 94.

#### [day1#check-baseline] Better than what?

*Checkpoint*

**Question:** A colleague reports: "Our adapter scores 84 on the 100 requests; the prompted model scored 27." The 27 is version 0. What does the report show?

- A. Less than it claims: the adapter must be compared with the frozen baseline, 67
- B. That tuning gained 57 points
- C. Nothing, because 100 requests are too few to measure anything
- D. That the adapter should be compared with the larger model only

#### [day1#lab-1-2] Freeze the baseline

Lab 1.2 · 25 min

Score five versions of the instructions on the same 100 requests, one change at a time, and freeze the best with its hash, its score and its interval as the baseline that tuning must beat.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D1_2_prompt_baseline.ipynb)

- [ ] Score version 0 with an interval (4 min)
- [ ] Add schema hints (5 min)
- [ ] Add the code table and the rules (6 min)
- [ ] Add four examples (5 min)
- [ ] Freeze the baseline and list what remains (5 min)
- [ ] ✱ Stretch: Run the frozen instructions on the larger model: how much room is left above the baseline?

### Session 3: Fine-tuning an encoder for classification

#### [day1#s3] Fine-tuning an encoder for classification

*Session 3*

- Add a classification head to a pretrained encoder and fine-tune it, choosing the epoch on validation
- Compare a classical baseline, a prompted model and a fine-tuned encoder by macro F1 on every language variety
- Choose an approach by a stated rule: a quality floor, a latency budget, then cost per thousand requests

Course map: Day 1 of 4, session 3 of 4

#### [day1#second-task-desks] Before the assistant calls a tool, every request goes to one of five desks

*The chamber's second task*

| Desk | What reaches it |
| --- | --- |
| **membership** | A company asks to join the chamber |
| **renewals** | A member extends its membership by one, two or three years |
| **records** | A member changes its city or its activity |
| **certificates** | A membership certificate or a certificate of origin |
| **other** | Anything the registry does not handle: visas, complaints, the exhibition hall |

> **Routing is classification:** one label of five, in English, Modern Standard Arabic (MSA) or Gulf dialect.

#### [day1#three-ways-to-route] Count words, ask a model, or fine-tune an encoder

*Three candidates, one test set*

- **Classical baseline.** Word counts and a linear classifier. **Needs labels.** Milliseconds on a processor.
- **Prompted small model.** A paragraph describes the desks. **Needs no labels.** Runs on the accelerator.
- **Fine-tuned encoder.** A pretrained encoder plus a small head. **Needs a few hundred labels.** Runs on a processor.

> **Build the cheapest first:** every other candidate must beat it on the same test requests.

#### [day1#encoder-recall] An encoder reads the whole request at once

*Recap from AE-202, then one step further*

- Every token looks at every other token, both ways
- The output is **one vector per token**, not a next word
- Pretraining hides 15% of the tokens and predicts them: it needs **text, not labels**

- **The course encoder.** 2 layers, 64 numbers per token, 186,048 parameters. It read **12,000 unlabelled requests** of earlier years, in all three varieties.

#### [day1#classification-head] A head turns one vector per request into five scores

*From token vectors to a desk*

1. **Tokens** the request, padded
2. **Encoder** one vector per token
3. **Mean** of the real tokens only
4. **Linear** 64 → 5 scores

```python
# file: Lab 1.3, task 2
mask = ids != 0                                   # padding is id 0
h = self.encoder(ids, mask)                       # (batch, tokens, 64)
pooled = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
return self.head(self.drop(pooled))               # (batch, 5): one score per desk
```

#### [day1#fine-tune-together] Fine-tuning trains the head and the encoder together, gently

*Lab 1.3 · task 2*

- **Every weight trains:** the head from scratch, the encoder from its pretrained values
- **A small learning rate:** 0.001 here, about 0.00002 for a published encoder
- **Hide 15% of the input tokens** each epoch, so that a few labels are not learnt word by word
- **Keep the best validation epoch.** The test set is read once, at the end

#### [day1#macro-f1-by-variety] Only the encoder clears 0.85 on every variety

*Measured: Lab 1.3, 294 test requests*

| Approach | All | English | MSA | Gulf | New phrasing |
| --- | --- | --- | --- | --- | --- |
| Classical baseline | 0.903 | 0.819 | 0.902 | 0.942 | 0.823 |
| Prompted small model (stand-in) | 0.908 | 0.930 | 0.947 | 0.836 | 0.928 |
| Fine-tuned encoder | 0.951 | 0.943 | 0.912 | 0.991 | 0.893 |

Macro F1 averages the F1 of each desk, so the small "other" desk counts fully. Half the test requests use phrasings no label uses.

#### [day1#archive-advantage] The encoder read 12,000 requests without labels; the baseline knows 369

*Why the encoder holds up*

- **The baseline.** Has weights only for words in the 369 labelled requests. A new word has **no weight**.
- **The encoder.** Learnt from the archive which words appear in the same places, in **all three varieties**, before any label.

> **Measured:** Gulf dialect (40 labels) 0.991 against 0.942; new phrasings 0.893 against 0.823. Both gaps are near the noise.

#### [day1#latency-and-cost] The encoder is slower than the baseline, and far faster than the prompted model

*Measured: Lab 1.3, one request at a time*

| Approach | p50 ms | p95 ms | Requests per second | SAR per 1,000 |
| --- | --- | --- | --- | --- |
| Classical baseline (processor) | 0.9 | 1.3 | 2,019 | 0.0001 |
| Fine-tuned encoder (processor) | 3.6 | 5.2 | 1,318 | 0.0001 |
| Prompted small model (accelerator) | 320 | 610 | 6 | 0.36 |

p50, p95: median and 95th-percentile time for one request. Cost per 1,000 at full load = SAR per hour ÷ requests per hour × 1,000. A machine reserved all month is paid even when idle.

#### [day1#rule-before-numbers] Choose by a rule written before the numbers

*Lab 1.3 · task 5*

1. **1 · Quality** macro F1 ≥ 0.85 on every variety
2. **2 · Latency** p95 ≤ 150 ms
3. **3 · Cost** the cheapest of what is left

> **Here:** the baseline misses the floor in English, the prompted model in Gulf dialect and on latency. Only the encoder passes.

#### [day1#when-each-wins] Each approach wins somewhere

*The same three, other tasks*

| Approach | It wins when |
| --- | --- |
| Classical baseline | Labels exist, the words are stable, and a decision must be fast, cheap or easy to explain |
| Prompted model | There are no labels yet, the list of classes changes often, or volume is low |
| Fine-tuned encoder | The classes are fixed, a few hundred labels exist, volume is high and latency is tight |

> **Not permanent:** start prompted; fine-tune once labels exist.

#### [day1#licence-one-line] Every model you adapt carries a licence: record one line for it

*Recap from AE-207, before any training*

- Three permissions in the text: to **adapt**, to **deploy**, to **distribute**
- The teacher of Day 2 too: may its outputs train another model?
- Record model, licence, clause and date read; counsel decides open questions

> **Lab 4.4's decision memo carries this line.**

#### [day1#check-route-choice] Which approach meets the rule?

*Checkpoint*

**Question:** Floor: macro F1 0.85 on every variety. Budget: p95 150 ms. Baseline: worst variety 0.81, p95 4 ms. Prompted model: worst 0.88, p95 600 ms. Encoder: worst 0.87, p95 9 ms. Which approach do you choose?

- A. The baseline: it is the fastest and the cheapest
- B. The prompted model: its worst variety is the best
- C. The encoder: it meets the floor and the budget
- D. None: collect more labels first

#### [day1#lab-1-3] Baseline, prompted model or fine-tuned encoder

Lab 1.3 · 25 min

Route 294 test requests to five desks three ways: score a supplied classical baseline and a prompted small model, fine-tune the course encoder with a classification head, measure latency and cost per thousand requests, and choose by the chamber's rule.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D1_3_encoder_choice.ipynb)

- [ ] Two ways to route, scored on the test set (4 min)
- [ ] A classification head and a training loop (8 min)
- [ ] Quality by variety and by phrasing (4 min)
- [ ] Latency and cost per thousand requests (5 min)
- [ ] Choose, and write the decision (4 min)
- [ ] ✱ Stretch: Train the encoder and the baseline on 50 labels and on 150: where does the baseline stop being worse?

### Session 4: Cost and placement of the options

#### [day1#s4] Cost and placement of the options

*Session 4*

- Estimate tokens and cost per request from measured requests
- Spread the one-off cost of tuning over the requests one version serves, and price what the shorter request saves
- State where the data is processed under each option

Course map: Day 1 of 4, session 4 of 4

#### [day1#cost-recall] At the chamber's volume the hosted model is far cheaper than an owned accelerator

*In brief; AE-312 teaches the method*

| Option | SAR per 1,000 requests | Where a request is processed |
| --- | --- | --- |
| Large hosted model, prompted | 0.51 | The provider's servers |
| Tuned small model, own accelerator | 141.38 | The chamber's own servers |

> **Do not soften this.** The machine costs SAR 5,655 a month; it matches the hosted price only at about 11 million requests a month, 276 times the chamber's volume.

#### [day1#tokens-per-request] A prompted request is mostly instructions

*Lab 1.4 · measured on the 100 requests*

- **618** input tokens, prompted: instructions, table, rules, examples and the request
- **30** input tokens, tuned: the request alone
- **32** output tokens: one tool call

Counts are the lab's rough estimate (four characters of English, two and a half of Arabic to a token). A provider's own count replaces them.

#### [day1#token-saving] The shorter request saves money only where tokens are paid

*Lab 1.4 · task 2*

- **0.210** SAR per 1,000, small model prompted
- **0.033** SAR per 1,000, same model tuned
- **75 million** requests before that saving repays SAR 13,260 of tuning

> **That is 1,879 months at the chamber's volume.** On its own accelerator a token costs nothing extra: the shorter request buys capacity.

#### [day1#tuning-amortised] Tuning is paid once per version: spread it over the requests that version serves

*Lab 1.4 · task 3 and stretch*

| A new adapter version every | Requests it serves | Tuning, SAR per 1,000 | Share of serving |
| --- | --- | --- | --- |
| 1 month | 40,000 | 331.50 | 234% |
| 3 months | 120,000 | 110.50 | 78% |
| 6 months | 240,000 | 55.25 | 39% |
| 12 months | 480,000 | 27.62 | 20% |

> **Tuning is paid back in quality, not in tokens.** Each version pays the SAR 13,260 again, mostly for the engineer's 60 hours.

#### [day1#placement-decides] Cost argues for the hosted model; placement rules it out

*What actually decides*

- A request names an owner, a mobile number, sometimes an identity number: **personal data**
- The chamber classifies registration requests as **Restricted**
- Its requirement: they are processed on its **own servers**

- **The honest sentence for the memo.** "The chamber pays about SAR 197 per thousand requests, machine and tuning, to keep members' data on its own servers. This is the premium, and this is why it is worth paying."

#### [day1#check-amortise] What does one version add?

*Checkpoint*

**Question:** An adapter version costs SAR 12,000 to build: data, training and evaluation. It serves 30,000 requests a month and is replaced every four months. What does tuning add to each 1,000 requests?

- A. SAR 400
- B. SAR 100
- C. SAR 33
- D. Nothing: it is paid once

#### [day1#lab-1-4] Cost of two options

Lab 1.4 · 25 min

Measure what a tuned model no longer sends with each request, price that saving, spread the one-off cost of tuning over the requests one version serves, and set both beside the two options and where each processes a request.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D1_4_cost_placement.ipynb)

- [ ] Measure tokens per request (5 min)
- [ ] What the shorter request saves where tokens are paid (6 min)
- [ ] Spread the one-off cost of tuning over the requests it serves (7 min)
- [ ] Placement against cost (7 min)
- [ ] ✱ Stretch: How often can the chamber afford to retrain? Tuning per thousand requests for a new version every 1, 3, 6 and 12 months

#### [day1#wrap-up] Three things to keep

*Day 1*

- **Sort before you train.** Knowledge goes to the context, format to the prompt first, behaviour to tuning or distillation. With counts.
- **Freeze a strong baseline.** The adapter is compared with the best prompt on the same model, never with the first one.
- **Choose by a rule.** A quality floor on every variety, a latency budget, then cost, and the price of the choice stated.

#### [day1#next] Day 2 · Data for tuning

*Tomorrow*

500 pilot traces, the registry desk's corrections and a larger model's labels become one clean tuning set.

- Guided self-study before tomorrow: read your model's chat template on its model card, and find where a tool call goes
- Keep today's files in `labs/artifacts/`; tomorrow starts from supplied files anyway
