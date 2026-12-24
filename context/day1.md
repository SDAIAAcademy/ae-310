---
course: "Model Adaptation: Fine-Tuning, Distillation and Small Models"
code: "AE-310"
version: "2027.5.1"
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

#### [day1#course-map] The course at a glance

*Model Adaptation: Fine-Tuning, Distillation and Small Models*

#### [day1#five-days] Decide, build the data, train, prove it, then defend the decision

*The course in one line per day*

1. **Day 1**: Decide
2. **Day 2**: Data
3. **Day 3**: Train
4. **Day 4**: Prove and serve
5. **Day 5**: Capstone

#### [day1#course-assumes] What this course assumes you know

*Refresher*

- A token is the unit a model reads and writes: a word or a piece of one.
- An open-weight model has weights, its learned numbers, that you can run on your own servers.
- A tool call is output that a program can run: a tool's name and its arguments.
- Fine-tuning, or tuning, trains a pretrained model further on your own examples.
- A validation set guides choices; a test set is opened once, at the end.

More depth: AE-202, AE-203.

#### [day1#case-chamber] A regional chamber of commerce and its registration assistant

*The case study · fictional, synthetic data*

- Members write in **Arabic and English** to join, renew, change a record or get a certificate
- **The registration assistant** turns each request into one call to the registry
- Requests are classified **Restricted**: they stay on the chamber's servers
- So it runs on a **small open-weight model**, and it fails too often

- **Who you work with.** **The director of member services** decides. **The registry desk** corrects the assistant. **The infrastructure engineer** owns the one accelerator. You are **the machine learning engineer**.

#### [day1#setup-check] Setup check: one notebook proves your environment

*Before session 1*

- Open `labs/00_setup_check.ipynb`, in Colab or locally with `uv`
- It loads every library, one file and the course model
- Without a key, a **scripted stand-in** answers

- **Two kinds of model.** Days 1 and 2 **call** free hosted models. Days 3 and 4 **train** one.

### Session 1: Prompt, retrieve, tune or distil

#### [day1#s1] Prompt, retrieve, tune or distil

*Session 1*

- Name what prompting, retrieval, tuning and distillation each change in a system
- Sort the failures of a prompted model into knowledge, format and behaviour
- Assign each failure class to an approach, with counts

Course map: Day 1 of 4, session 1 of 4

#### [day1#four-levers] The assistant answers wrongly. What does each lever change?

*Levers change a model's answers*

- **Prompt.** Changes the **instructions**. Minutes to try.
- **Retrieve.** Adds a table or a record to the context, the text the model reads.
- **Tune.** Trains an adapter, a small set of added **weights**. Days of work.
- **Distil.** Tuning whose examples a **larger model** wrote.

> **Try them left to right:** a skipped one is a cheaper fix never tested.

#### [day1#behaviour-not-knowledge] What does tuning teach well, and what badly?

*The third lever*

- **Teaches well.**
  - a format, a house style
  - which tool to choose
  - when to hand over to a person
- **Teaches badly.**
  - facts that change: a code table, a fee
  - anything you must correct tomorrow

**Tuning changes behaviour more than knowledge.** A fact in the weights cannot be edited or dated; in the context it can.

#### [day1#narrow-tasks] What is the opposite of each task that fits?

*Where a small model belongs*

| A small tuned model fits | It does not fit |
| --- | --- |
| One request in, one structured answer out | A plan of steps that depend on each other |
| Thousands of similar requests | Rare requests that need judgement |
| An answer a program can check | An answer only an expert can check |

> **The assistant is on the left.** Odd requests go to staff through `escalate_to_staff`.

#### [day1#request-to-call] One request in, exactly one tool call out

*The task, once*

- member: We moved our head office to City C5. Please update the record of CR 4064749760. Our partner company holds CR 4071506418; do not change their record.
- tool call: `{"name": "update_record", "arguments": {"cr_number": "4064749760", "field": "city", "value": "City C5"}}`
- graded by code: same tool and same arguments, or it is wrong

Five tools: `create_membership`, `renew_membership`, `update_record`, `issue_certificate`, `escalate_to_staff`.

#### [day1#three-failure-classes] Three wrong answers: what went wrong in each?

*Sorting failures*

| In the assistant's answers | What went wrong | Class |
| --- | --- | --- |
| Activity code `"4711"` for information technology | Right call, wrong fact | **Knowledge** |
| A sentence, a code fence, digits left as ٤٠… | No call that parses, or one the registry rejects | **Format** |
| Renews with an invented registration number | A valid call, the wrong decision | **Behaviour** |

Three classes, because three different levers fix them.

#### [day1#larger-model-instrument] Why run a larger model that you may not deploy?

*The same 100 requests, two models*

| Item | Value |
| --- | --- |
| Small model, right | 27 |
| Larger model, right | 63 |
| Larger model, knowledge failures | 23 |

100 requests, first instructions. Stand-in run.

- Where it **also fails**, capability is not the problem: give the model the fact
- Where it **succeeds**, the behaviour can be taught to the small model

#### [day1#class-to-lever] The decision table gives each class a lever, with counts

*Failures in 100 requests*

| Class | Small | Larger | Approach |
| --- | --- | --- | --- |
| Knowledge | 10 | 23 | Retrieval: put the code table in the context |
| Format | 37 | 9 | Prompting first; tuning for what remains |
| Behaviour | 26 | 5 | Tuning, or distillation from the larger model |

> **Read the knowledge row twice.** Sorting tests format first, so a broken format hides a wrong code.

#### [day1#check-failure-class] Which lever?

*Checkpoint*

**Question:** The assistant's calls parse, but for "building materials" it answers with activity code `G-46`. The larger model makes the same mistake. What do you try first?

- A. Tune the small model on examples that contain the codes
- B. Replace the small model with a larger one
- C. Put the chamber's code table in the context
- D. Enforce a stricter output format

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

#### [day1#weak-baseline-flatters] "Tuning took our model from 27 to 85 right in 100"

*A report from a colleague*

- The 27 came from **one careless sentence**; the 85 from a week of work
- Half of that gain may need no training: a weak prompt flatters tuning

- **The baseline.** The score of the **best prompt you could write** on the same model. If the adapter cannot beat it, the project ends, cheaply.

#### [day1#one-change-at-a-time] One change at a time, each scored on the same 100 requests

*Building the baseline*

1. **v0** one sentence
2. **v1** + the schema: a call's fields and the values each may take
3. **v2** + the code table
4. **v3** + the rules
5. **v4** + four examples

> **Each change targets a class.** Schema: format. Table: knowledge. Rules and examples: behaviour.

#### [day1#schema-hint] A schema hint tells the model what a call looks like

*Version 1*

Prompt for prompts.SCHEMA_HINT:

```text
Answer with exactly one tool call and nothing else, in this form: <tool_call> {"name": "<tool>", "arguments": {...}} </tool_call>
Tools: create_membership(company_name, cr_number, city, activity_code) … escalate_to_staff(reason)
cr_number is 10 Western digits (convert Arabic-Indic digits). company_name is copied as written. city is the English name.
```

The wrapper · The interface · How to write each field

#### [day1#examples-from-validation] Which set may the four examples come from?

*Version 4*

- **The 100 requests.** Give the baseline its score. **No:** that shows an answer in advance.
- **Test set.** 400 requests from other companies. **No:** opened on Day 4, once.
- **Validation set.** 120 other requests. **Yes:** for every choice.

> **No personal data in an example:** it is sent with every request.

#### [day1#prompt-scores] How far do words alone take the small model?

*Right answers in 100 · stand-in run*

| Item | Value |
| --- | --- |
| v0 · one sentence | 27 |
| v1 · schema | 35 |
| v2 · code table | 50 |
| v3 · rules | 52 |
| v4 · four examples | 67 |
| Larger model, v4 | 94 |

#### [day1#interval-on-100] How far could the true rate be from 67?

*67 right out of 100*

**57 to 75** the 95% confidence interval: the range of true rates that fit 67 of 100

- v2 scored 50 and v3 52: well inside the noise
- They answered the **same** requests: Day 4 uses that to compare two systems

#### [day1#frozen-baseline] Three things are frozen. What breaks if one moves?

*What "frozen" means*

- **The instructions.** One edit makes a new baseline. A hash, a fingerprint of the text, shows it.
- **The set.** On other requests, the two scores no longer compare.
- **The score.** A changed score changes every gain measured against it.

```json
// file: artifacts/1.2/baseline.json
{"prompt_sha256": "6eab7010…", "n": 100, "correct": 67,
 "accuracy": 0.67, "interval": [0.573, 0.754],
 "set": "data/requests_100.jsonl"}
```

#### [day1#what-remains] Which class of failure is left?

*Best prompt 67 · larger model, same words, 94*

- The model still takes the partner's number, and renews where it should escalate: **behaviour**
- **Now tuning has a target.** Not "make it better": remove the behaviour failures and reach towards 94
- Had little been left, the right decision would be to stop and **ship the prompt**

#### [day1#check-baseline] Better than what?

*Checkpoint*

**Question:** A colleague reports: "Our adapter scores 84 on the 100 requests; the prompted model scored 27." The 27 is version 0. What does the report show?

- A. Less than it claims: compare the adapter with the frozen baseline, 67
- B. That tuning gained 57 points
- C. Nothing: 100 requests are too few to measure anything
- D. That only the larger model is a fair comparison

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

#### [day1#second-task-desks] First, every request goes to one of five desks

*The chamber's second task*

| Desk | What reaches it |
| --- | --- |
| **membership** | A company asks to join |
| **renewals** | A member extends its membership |
| **records** | A member changes its city or its activity |
| **certificates** | A certificate of membership or origin |
| **other** | Anything else: visas, complaints |

> **Routing is classification:** one label of five, in English, Modern Standard Arabic (MSA) or Gulf dialect.

#### [day1#three-ways-to-route] What does each way to choose the desk need?

*Three candidates, one test set*

- **Classical baseline.** Word counts, a linear classifier. **Needs labels.** Runs on a processor.
- **Prompted small model.** A paragraph describes the desks. **Needs no labels.** Runs on the accelerator.
- **Fine-tuned encoder.** A small model that turns text into numbers. **Needs a few hundred labels.** Runs on a processor.

> **Build the cheapest first:** the others must beat it.

#### [day1#encoder-recall] An encoder reads the whole request at once

*The third candidate*

- Every token looks at every other token, both ways
- The output is **one vector per token**, not a next word
- Pretraining hides some tokens and predicts them: it needs **text, not labels**

- **The course encoder.** 186,048 parameters. It read **12,000 unlabelled requests**.

More depth: AE-202.

#### [day1#classification-head] How do many token vectors become one desk?

*From token vectors to a desk*

1. **Tokens** the request, padded
2. **Encoder** one vector per token
3. **Mean** of the real tokens only
4. **Classification head** a layer: 64 numbers in, 5 scores out

```python
# file: Lab 1.3
mask = ids != 0                                   # padding is id 0
h = self.encoder(ids, mask)                       # (batch, tokens, 64)
pooled = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
return self.head(self.drop(pooled))               # (batch, 5): one score per desk
```

#### [day1#fine-tune-together] Fine-tuning trains the head and the encoder together

*369 labelled requests*

- **Every weight trains**: the head from scratch, the encoder from its pretrained values
- A small learning rate, the size of each training step: large steps erase what pretraining gave
- **Hide 15% of the input tokens**, so that labels are not learnt by heart
- Score each epoch, one pass over the labels, on validation; **keep the best**

#### [day1#macro-f1-by-variety] Which approach clears 0.85 on every variety?

*294 test requests*

Macro F1 averages the F1 of each desk: from 0 to 1, lower for each request the desk misses or gets by mistake. Small desks count fully.

| Approach | All | English | MSA | Gulf | New phrasing |
| --- | --- | --- | --- | --- | --- |
| Classical baseline | 0.903 | 0.819 | 0.902 | 0.942 | 0.823 |
| Prompted small model (stand-in) | 0.908 | 0.930 | 0.947 | 0.836 | 0.928 |
| Fine-tuned encoder | 0.951 | 0.943 | 0.912 | 0.991 | 0.893 |

**Only the encoder.**

#### [day1#archive-advantage] What can each approach do with that word?

*A member writes a word that no label contains*

- **The baseline.** Knows only the words of 369 labelled requests. A new word has **little or no weight**.
- **The encoder.** Learnt from the unlabelled requests which words appear in the same places.

> **Measured** on new phrasings: 0.893 against 0.823, a gap near the noise.

#### [day1#latency-and-cost] What does each answer cost, in time and money?

*One request at a time*

p95, the 95th percentile: 95 of 100 answers arrive within this time. p50: the middle value.

| Approach | p50 ms | p95 ms | Requests per second | SAR per 1,000 |
| --- | --- | --- | --- | --- |
| Classical baseline (processor) | 0.9 | 1.3 | 2,019 | 0.0001 |
| Fine-tuned encoder (processor) | 3.6 | 5.2 | 1,318 | 0.0001 |
| Prompted small model (accelerator) | 320 | 610 | 6 | 0.36 |

Cost at full load. A machine reserved all month is paid even when idle.

#### [day1#rule-before-numbers] Quality, then speed, then cost. Why does cost come last?

*The chamber's rule*

1. **1 · Quality** macro F1 ≥ 0.85 on every variety
2. **2 · Latency** p95 ≤ 150 ms
3. **3 · Cost** the cheapest of what is left

> **Cheap and below the floor is wrong, not cheap.** Write the rule before the numbers; here only the encoder passes.

#### [day1#when-each-wins] Each approach wins somewhere. When?

*Other tasks*

| Approach | It wins when |
| --- | --- |
| Classical baseline | Labels exist and words are stable; fast, cheap, easy to explain |
| Prompted model | No labels yet, classes that change often, or low volume |
| Fine-tuned encoder | Fixed classes, labels, high volume and tight latency |

> **Not permanent:** start prompted; fine-tune once labels exist.

#### [day1#licence-one-line] Every model you adapt carries a licence: record one line for it

*Before any training*

- Three permissions: to **adapt**, to **deploy**, to **distribute**
- Record the model, licence, clause and date read; counsel decides open questions

More depth: AE-207.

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

#### [day1#cost-recall] Rent by the token, or own the machine?

*Two options, 40,000 requests a month*

| Option | Where a request is processed | SAR per 1,000 requests |
| --- | --- | --- |
| Large hosted model, prompted | The provider's servers | 0.51 |
| Tuned small model, own accelerator | The chamber's own servers | 141.38 |

> **The machine costs SAR 5,655 a month**, busy or idle.

More depth: AE-312.

#### [day1#tokens-per-request] How much of a prompted request is the member's own text?

*Measured on the 100 requests*

- **618** input tokens, prompted
- **30** input tokens, tuned: the request alone
- **32** output tokens: one tool call

#### [day1#token-saving] How many shorter requests pay that back?

*Tuning once costs SAR 13,260*

- **0.210** SAR per 1,000, small model prompted
- **0.033** SAR per 1,000, same model tuned
- **75 million** requests to repay the tuning

> **1,879 months at the chamber's volume.** On its own accelerator, a shorter request buys capacity, not money.

#### [day1#tuning-amortised] What does tuning add to every 1,000 requests?

*SAR 13,260 for each new version*

| A new adapter version every | Requests it serves | Tuning, SAR per 1,000 | Share of serving |
| --- | --- | --- | --- |
| 1 month | 40,000 | 331.50 | 234% |
| 3 months | 120,000 | 110.50 | 78% |
| 6 months | 240,000 | 55.25 | 39% |
| 12 months | 480,000 | 27.63 | 20% |

> **Tuning is paid back in quality, not in tokens.**

#### [day1#placement-decides] Cost argues for a model the chamber may not use

*What actually decides*

- A request names an owner and a mobile number: **personal data**
- It is **Restricted**: it stays on the chamber's **own servers**
- Data placement, where a request is processed, rules the hosted model out

- **The honest sentence for the memo.** "The chamber pays about SAR 197 per thousand requests, machine and tuning, to keep members' data on its own servers."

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

- **Sort before you train.** Knowledge: the context. Format: the prompt first. Behaviour: tuning or distillation.
- **Freeze a strong baseline.** The best prompt on the same model.
- **Choose by a rule.** A quality floor on every variety, a latency budget, then cost.

#### [day1#next] Day 2 · Data for tuning

*Tomorrow*

A pilot's requests, the desk's corrections and a larger model's labels become one clean tuning set.

- Before tomorrow: open your model's card and find the exact text it expects for a tool call
- Tomorrow starts from supplied files
