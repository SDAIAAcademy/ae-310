---
course: "Model Adaptation: Fine-Tuning, Distillation and Small Models"
code: "AE-310"
version: "2027.3.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-310/slides/day3.html"
---

# Model Adaptation: Fine-Tuning, Distillation and Small Models

## Day 3: Train adapters and distil

Train low-rank adapters on 16-bit and 4-bit bases, choose settings on validation and distil a behaviour

#### [day3#title] Train adapters and distil

*SDAIA Academy · Model Adaptation: Fine-Tuning, Distillation and Small Models*

Day 3: Train low-rank adapters on 16-bit and 4-bit bases, choose settings on validation and distil a behaviour

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-310

#### [day3#agenda] Train adapters and distil

*Today*

- **Session 1 · Low-rank adapters**: A library adapter on a decoder: what trains, what stays frozen and what the curves say
- **Session 2 · Quantised adapters and memory**: Where training memory goes, and what a 4-bit base under 16-bit adapters costs
- **Session 3 · Settings that matter**: Rank, scaling, learning rate and schedule: which settings move the score, read from a sweep
- **Session 4 · Distilling a behaviour**: A behaviour is a policy: teach the student what the larger model does, errors included

#### [day3#review-day2] Which check cannot wait until after the run?

*Review of Day 2*

**Question:** You are about to train on 661 examples. Which of these must be checked before the first step, because nothing in the run will show the fault?

- A. That the tuned model beats the base on the test set
- B. That the validation loss fell
- C. That the rendered text ends the turn and matches the model's template
- D. That the adapter has the intended size

#### [day3#two-tiers] One code path, two base models

*How today runs*

- **On a notebook GPU.** Qwen3-0.6B, a small open-weight model, downloaded into the notebook. Free GPUs vary in type and limits.
- **On a processor.** The course model in the repository: about one million parameters. A run takes a few minutes.

> **All numbers on the slides are the course model's.** It stands in for a small open-weight model; nobody would deploy it.

### Session 1: Low-rank adapters

#### [day3#s1] Low-rank adapters

*Session 1*

- Configure a low-rank adapter: rank, scaling and target modules
- Measure catastrophic forgetting after narrow fine-tuning, full or with an adapter, on checks the tuning set does not cover
- Train an adapter with a short schedule and log the run
- Read training and validation loss curves and name what they show

Course map: Day 3 of 4, session 1 of 4

#### [day3#what-the-base-does] The base answers a request. What is wrong with it?

*Before any training*

**request:** Request: certificate of membership. CR number 4042480051.

**base:** CALL issue_certificate cr_number=4042480051 kind=membership

**wanted:** \<tool_call> {"name": "issue_certificate", "arguments": {"cr_number": "4042480051", "kind": "membership"}} \</tool_call>

On the 120 validation requests it writes **3 valid calls**. Reading its old format instead, it misses 60 of the 101 that need a registry call, 46 of them by copying the registration number wrong.

#### [day3#full-tuning-cost] What does it cost to train every weight?

*Before we train*

> **Recap.** A gradient says, for each weight, which way lowers the loss; the optimiser uses it to take the step.

- **Memory:** a gradient and the optimiser's own numbers for every weight
- **Storage:** one full copy of the model for each task
- **Damage:** every weight can move, so everything the base knew can be disturbed

- **The adapter's bet.** The change a task needs is small. Freeze the base, so that its weights no longer move, and train a small correction beside it.

#### [day3#lora-idea] W stays frozen; the adapter adds two thin matrices beside it

*Low-rank adaptation (LoRA)*

1. **W** d_out × d_in, frozen
2. **B** d_out × r, starts at zero
3. **A** r × d_in, starts random
4. **alpha / r** a fixed scale

- The rank, r, is how thin they are: 2, 8 or 32, where W has hundreds or thousands
- Weights added to one matrix: **r × (d_in + d_out)**
- At step 0, B·A is zero: the adapted model **is** the base
- Today's adapters sit on the query and value matrices, two of those that attention uses to compare tokens and pass on their content

#### [day3#what-trains] How much of the course model trains?

*Rank 8, on 8 matrices of 128 × 128*

- **959,232** parameters in the course model, all frozen
- **16,384** in the adapter: 1.7%
- **68 KB** on disk: all you ship per task

> **Count before you train.** An unexpected count means the adapter is on the wrong matrices, or the base is not frozen.

#### [day3#training-loop] The whole training loop fits on a slide

*tuning.train, in essence*

```python
# file: tuning.py
params = [p for p in model.parameters() if p.requires_grad]      # the adapter only
opt = torch.optim.AdamW(params, lr=lr)
for step in range(steps):
    x, labels, mask = next_batch()               # rendered with the template; labels masked on the prompt
    for group in opt.param_groups:
        group["lr"] = lr * schedule(step)        # warm-up, then cosine decay
    loss = model(input_ids=x, attention_mask=mask, labels=labels).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); opt.zero_grad()
    if (step + 1) % 25 == 0:
        log(step, loss, loss_on(model, validation))
```

The schedule: how the step size changes over the run.

#### [day3#two-curves] Is this run healthy?

*300 steps*

| Step | Training loss | Validation loss |
| --- | --- | --- |
| 25 | 0.102 | 0.070 |
| 50 | 0.084 | 0.060 |
| 100 | 0.093 | 0.057 |
| 150 | 0.052 | 0.053 |
| 200 | 0.068 | 0.053 |
| 250 | 0.055 | 0.053 |
| 300 | 0.052 | 0.052 |

- **Yes: both fall together.** The adapter is learning the task
- **If training falls and validation rises,** it is overfitting: learning the examples by heart. Stop earlier
- **If neither falls,** check the learning rate, the label mask and what is frozen

#### [day3#loss-is-not-score] How many more calls does the registry accept?

*The loss fell from 0.070 to 0.052*

| Item | Value |
| --- | --- |
| Base, right | 3 of 120 |
| Adapter, valid calls | 92 of 120 |
| Adapter, right | 63 of 120 |

**A loss is not a score.** One wrong digit in a registration number is a small loss and a wrong call: grade the calls.

#### [day3#narrow-tuning-forgets] The task is learnt. What happened to everything else?

*The same 661 examples, 300 steps*

| Run | Right calls, of 120 | General check, of 200 | Refusals, of 60 |
| --- | --- | --- | --- |
| Base, no tuning | 3 | 200 | 60 |
| Full fine-tuning, learning rate 0.0002 | 64 | 200 | 60 |
| Full fine-tuning, learning rate 0.001 | 67 | 132 | 23 |
| Rank-8 adapter, learning rate 0.002 | 63 | 162 | 27 |

General check: copy, count, compare, name a language, translate. Refusals: requests for personal data.

- Catastrophic forgetting: training on one thing wears away what the examples never practise. How far the weights move decides how much
- An adapter is the usual first remedy, not a guarantee: freezing the base limits what **can** change, not what **does**

#### [day3#run-log] What would a colleague need to repeat this run?

*What a run leaves behind*

```json
// file: adapters/registry-16bit/run_log.json
{"tier": "tiny", "steps": 300, "lr": 0.002, "batch": 8, "schedule": "cosine", "seed": 310,
 "train_rows": 661, "val_rows": 120, "trainable": 16384, "seconds": 138,
 "curve": [{"step": 25, "train_loss": …, "val_loss": …}, …],
 "val": {"right": 63, "of": 120}}
```

- Beside it: the base and its precision (16 or 4 bits), the dataset card, the code version
- The capstone asks for run logs with timestamps in the repository

#### [day3#check-adapter] How many parameters train?

*Checkpoint*

**Question:** A base has 24 layers. You put a rank-8 adapter on the query and value matrices of each layer; each is 1,024 × 1,024. How many parameters train?

- A. 16,384
- B. 32,768
- C. 786,432
- D. 50,331,648

#### [day3#lab-3-1] Train an adapter, read the curves

Lab 3.1 · 25 min

Train a low-rank adapter on the supplied tuning set, read its training and validation loss, score it against the base on validation requests, and save the adapter with its run log.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D3_1_lora_adapter.ipynb)

- [ ] Load the base and count what trains (4 min)
- [ ] Score the base on validation requests (4 min)
- [ ] Train the adapter (8 min)
- [ ] Read the two loss curves (5 min)
- [ ] Score the adapter and save it with its log (4 min)
- [ ] ✱ Stretch: Read the supplied log of a run that went wrong and name the setting

### Session 2: Quantised adapters and memory

#### [day3#s2] Quantised adapters and memory

*Session 2*

- Estimate memory from parameter counts and precision
- Train an adapter on a 4-bit base
- Compare memory, time and score of a 16-bit and a 4-bit run

Course map: Day 3 of 4, session 2 of 4

#### [day3#memory-arithmetic] How much memory does a model need, just to be loaded?

*Weights in memory = parameters × bits ÷ 8*

| Parameters | 16 bits | 4 bits |
| --- | --- | --- |
| 0.6 billion | 1.1 GB | 0.3 GB |
| 1.7 billion | 3.2 GB | 0.8 GB |
| 7 billion | 13.0 GB | 3.5 GB |
| 27 billion | 50.3 GB | 13.4 GB |

Do this before you rent anything. The 4-bit column also counts one 16-bit scale for every block of 64 weights.

#### [day3#weights-are-the-floor] Why can training still run out of memory?

*The weights fit*

- **Activations.** Every layer's output for every token, kept to compute the gradients. Grows with batch size × length.
- **Adapter gradients.** Small: only A and B have them.
- **Optimiser state.** Two more numbers for each weight that trains. Small too.

> **Out of memory?** Lower the batch size or the maximum length first.

#### [day3#what-4-bit-means] A 4-bit weight is one of 16 levels, times the scale of its block

*Quantisation: store each weight in fewer bits*

```python
# file: Lab 3.2
scale   = block.abs().max()                          # one number kept per block of 64 weights
nearest = (block / scale - levels).abs().argmin()     # index of the closest of 16 levels: 4 bits
rounded = levels[nearest] * scale                     # what the model computes with
```

- The 16 levels lie closer together near zero, where most weights are (the NF4 type)
- Rounding adds an error to every weight. Whether it matters is **measured**, per model and per task

#### [day3#qlora-arrangement] The base is rounded and frozen; the adapter trains in full precision

*Training on a quantised base: QLoRA*

**4-bit base** frozen, rounded → **Adapter** not rounded, trains → **Loss** on the assistant's turn

- The adapter learns the task **and** part of what rounding lost
- So serve it on the base it was trained on, at that precision

#### [day3#sixteen-against-four] What do 4 bits save, and what do they cost?

*The same adapter settings, two bases*

|  | 16-bit base | 4-bit base |
| --- | --- | --- |
| Untrained, valid calls of 120 | 3 | 3 |
| Final validation loss | 0.0524 | 0.0534 |
| Validation requests right, of 120 | 63 | 63 |
| Base weights (course model) | 1.83 MB | 0.77 MB |

> **Why not 4 to 1?** The table of token vectors stays at 16 bits, and in a model this small it is a large share.

#### [day3#check-memory] Will it fit?

*Checkpoint*

**Question:** An accelerator has 16 GB of memory. You want to train an adapter on a base with 7 billion parameters. What does the arithmetic say?

- A. Load it in 16 bits: 13 GB of weights fit in 16 GB
- B. Load it in 4 bits: about 3.5 GB of weights, leaving room for activations
- C. Either: only the adapter needs memory, and it is tiny
- D. It cannot be done on this accelerator

#### [day3#lab-3-2] The same adapter on a 4-bit base

Lab 3.2 · 25 min

Do the memory arithmetic for 16 and 4 bits, train the same adapter on a 4-bit base, and compare memory, time and score with the supplied 16-bit run.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D3_2_four_bit.ipynb)

- [ ] Memory arithmetic for 16 and 4 bits (6 min)
- [ ] Load the 4-bit base and score it untrained (4 min)
- [ ] Train the same adapter on it (8 min)
- [ ] Compare memory, time and score with the 16-bit run (7 min)
- [ ] ✱ Stretch: Load your 4-bit adapter on the 16-bit base and score it: does it transfer?

### Session 3: Settings that matter

#### [day3#s3] Settings that matter

*Session 3*

- Explain what rank, scaling, learning rate and schedule each control
- Read a sweep and separate a real difference from noise
- Choose a setting on the validation set, never on the test set

Course map: Day 3 of 4, session 3 of 4

#### [day3#settings-ranked] Six settings. Which two would you test first?

*Where to spend your runs*

A sweep trains once for each combination of settings and compares the scores.

| Setting | What it does | Today |
| --- | --- | --- |
| Target matrices | Which matrices get an adapter | query and value |
| Learning rate | Size of each step. Too low: nothing moves. Too high: the loss jumps | **swept** |
| Alpha | Scale of the adapter's change | 2 × rank |
| Rank | Capacity of the adapter, and its size | **swept** |
| Steps | How long it trains | 300 |
| Batch and schedule | Examples a step; how the step size changes over the run | 8; up, then down |

#### [day3#sweep-table] Which setting moves the score more?

*Eight supplied runs, one cell missing*

| Validation right, of 120 | Learning rate 0.0002 | 0.002 | 0.02 |
| --- | --- | --- | --- |
| Rank 2 | 7 | 64 | 65 |
| Rank 8 | 21 | 63 | 61 |
| Rank 32 | 55 | **?** | 6 |

- **The learning rate.** Rank 2 goes from 7 to 64 along its row; at 0.002 the ranks are one request apart
- **They interact:** rank 32 learns at a lower rate, and breaks at a high one

#### [day3#noise-in-a-sweep] 65 right against 63: how would you test that difference?

*One run per cell, one seed*

- **Repeat a run.** The same setting, run twice here, scored 63 and 64: the table cannot say
- An honest table has several seeds per cell, or an interval

- **So choose by a rule.** Among runs **within 4 requests of the best**, take the one with the fewest parameters to train.

#### [day3#choose-on-validation] Choose on validation requests; the test set stays closed until Day 4

*Three sets, three uses*

1. **Tuning set** 661 · the adapter learns from it
2. **Validation** 120 · you choose settings on it
3. **Test** 400 · opened once, to report

> **Choosing is fitting.** A score that a setting was chosen on is too kind to it. It no longer says how the model does on new requests.

#### [day3#rank-is-a-cost] Sixteen times the parameters: what should rank 32 have to show?

*Parameters that train*

| Item | Value |
| --- | --- |
| Rank 2 · best 65 of 120 | 4,096 |
| Rank 8 · best 63 of 120 | 16,384 |
| Rank 32 · you predict | 65,536 |

**A gain larger than the noise.** Rank costs memory in training, a larger file, and more to load for each task. Buy it when the score pays for it.

#### [day3#budget-a-sweep] Six settings, five values each: how many runs is the full grid?

*Before you launch one*

**15,625** runs: 5 to the power 6

- So fix what others have settled: matrices, schedule, batch
- Sweep the learning rate first, then the rank
- **Then spend the hours on the data:** more corrections usually move more than a fourth learning rate

#### [day3#check-sweep] Which run do you ship?

*Checkpoint*

**Question:** On 120 validation requests: rank 8 scores 101, rank 32 scores 102, rank 64 scores 100. Each is one run. Which do you choose, and why?

- A. Rank 8: the three cannot be told apart, and it is the cheapest
- B. Rank 32: it has the highest score
- C. Rank 64: more capacity is safer
- D. Whichever scores best on the test set

#### [day3#lab-3-3] Read a sweep, add a run

Lab 3.3 · 25 min

Read the supplied sweep of rank and learning rate, predict and run the one setting it lacks, and choose a setting on the validation set with a reason.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D3_3_sweep.ipynb)

- [ ] Read the supplied sweep (6 min)
- [ ] Predict the missing setting (3 min)
- [ ] Run it (9 min)
- [ ] Choose on the validation set and say why (7 min)
- [ ] ✱ Stretch: Plot validation accuracy against trainable parameters

### Session 4: Distilling a behaviour

#### [day3#s4] Distilling a behaviour

*Session 4*

- Distinguish distilling outputs from distilling logits
- Distil a larger model's tool-call behaviour into a small student
- Compare a distilled adapter with a corrections-only adapter on behaviour slices

Course map: Day 3 of 4, session 4 of 4

#### [day3#what-distillation-is] The student learns from its teacher's filtered answers

*The fourth lever of Day 1*

1. **Teacher** a larger model, prompted
2. **Verifier** schema and rules
3. **Filtered calls** 841 examples
4. **Student** the small model with an adapter

- **Nothing else changes:** the training is the same as with any other tuning set
- **The classic form** uses the teacher's logits, its scores for every possible next token: richer, but you need the teacher's weights and the same vocabulary
- Either way one **behaviour** passes over; the student does not become the teacher

#### [day3#two-sets-compared] Few labels from people, or many from a model?

*Two training sets for one adapter*

|  | Staff corrections | Teacher, filtered |
| --- | --- | --- |
| Examples | 92 | 841 |
| Plain requests | 28 | 523 |
| Escalations | 27 | 107 |
| Two registration numbers | 21 | 109 |
| Arabic-Indic digits | 17 | 129 |
| Wrong labels (answer key) | 0 | 16 |

The corrections sit where the assistant failed: that is why the desk corrected them. The teacher's set has the mix of real requests.

#### [day3#short-schedule] This morning's run took 300 steps. How many does this one need?

*841 teacher calls, the morning's settings*

**200 steps** validation loss 0.0694 → 0.0519, in 69 s

- Many consistent examples of the same decision need few passes
- Training longer learns single labels by heart, the wrong ones included

#### [day3#slices-compared] In which slice would you trust a difference least?

*One kind of request at a time: a slice*

| Validation slice | Requests | Corrections only | Distilled |
| --- | --- | --- | --- |
| Plain | 71 | 31 | 34 |
| Escalation | 19 | 19 | 19 |
| Two registration numbers | 12 | 3 | 3 |
| Arabic-Indic digits | 22 | 7 | 7 |
| All | 120 | 59 | 62 |

> **In a slice of 12, one request is 8 points.** The table says where to look, not how large a difference is.

#### [day3#student-copies] 16 of the 841 labels are wrong. Does the student repeat them?

*What the verifier let through*

- **0 of 16** answered with the teacher's wrong call
- **6 of 16** answered correctly, although the label was wrong

> **A scattered error is outvoted. A systematic one is the lesson.** A teacher that is wrong every time on one kind of request teaches exactly that.

#### [day3#when-not-to-distil] What would make you decide not to distil?

*When distillation is the wrong lever*

- **The teacher is no better.** Measure it on this behaviour, on the same requests. One that fails the same way has nothing to teach.
- **Its outputs may not train a model.** Read the teacher's licence, or the provider's terms, and record them in the licence line.
- **The requests may not reach it.** Run the teacher on your own servers, or label synthetic or masked requests.

#### [day3#check-distil] Where do you fix it?

*Checkpoint*

**Question:** A distilled student takes the partner company's registration number in requests that name two. An audit shows the teacher does the same in about one such request in five. What do you change first?

- A. Train the student for more steps
- B. Raise the adapter's rank
- C. Lower the student's sampling temperature
- D. The data: correct or remove those labels, or add staff corrections of that kind

#### [day3#lab-3-4] Distil a behaviour

Lab 3.4 · 25 min

Train the student on the larger model's filtered tool calls with a short schedule and compare it, slice by slice, with the supplied adapter trained on staff corrections alone.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D3_4_distil.ipynb)

- [ ] Compare the two tuning sets (4 min)
- [ ] Train the student on the teacher's filtered calls (9 min)
- [ ] Score both adapters on the behaviour slices (7 min)
- [ ] Find a teacher error the student copied (5 min)
- [ ] ✱ Stretch: Train on corrections and teacher calls together and compare

#### [day3#wrap-up] Three things to keep

*Day 3*

- **Count, then train.** What trains, what fits in memory, and both curves. Every run leaves a log.
- **Choose with a rule.** On validation requests, with a margin for noise, the cheapest among equals.
- **The student learns its labels.** The right ones and the wrong ones. Fix behaviour in the data.

#### [day3#next] Day 4 · Evaluate and serve

*Tomorrow*

The test set is opened once: tuned against base against the larger model, what got worse, and what it costs to serve.

- Before tomorrow: write down the score you expect the tuned model to reach on the 400 test requests
- Think of a task of your own for the capstone: one input, one checkable output
