---
course: "Model Adaptation: Fine-Tuning, Distillation and Small Models"
code: "AE-310"
version: "2027.5.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-310/slides/day2.html"
---

# Model Adaptation: Fine-Tuning, Distillation and Small Models

## Day 2: Data for tuning

Build the tuning set from traces, corrections and a teacher, render it correctly and clean it

#### [day2#title] Data for tuning

*SDAIA Academy · Model Adaptation: Fine-Tuning, Distillation and Small Models*

Day 2: Build the tuning set from traces, corrections and a teacher, render it correctly and clean it

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-310

#### [day2#agenda] Data for tuning

*Today*

- **Session 1 · Tuning data from traces and corrections**: Pilot traces and staff corrections are labels with errors: keep what can be trusted
- **Session 2 · Teacher generation and verifier filtering**: A larger model labels what staff never saw, and a verifier decides what enters the set
- **Session 3 · Chat templates and tool-call formats**: The chat template is part of the model: train on the exact text the server will send
- **Session 4 · Deduplication, decontamination and personal data**: Duplicates inflate, leaks flatter and personal data does not belong in weights

#### [day2#review-day1] Which failures does today's data have to fix?

*Review of Day 1*

**Question:** With the frozen instructions, the assistant still takes a partner company's registration number in some requests. The code table and the schema are in the prompt. Which examples must today's tuning set contain?

- A. More rows of the activity code table
- B. Requests with two registration numbers, labelled with the applicant's own
- C. More requests that the assistant already answers correctly
- D. Examples of well-formed JSON

#### [day2#three-sources] Three sources become one clean tuning set

*The day in one picture*

1. **Pilot** 500 requests, 342 answers accepted
2. **Corrections** 123 by the registry desk
3. **Larger model** 300 labels
4. **Clean** format, repeats, personal data
5. **661 examples**

### Session 1: Tuning data from traces and corrections

#### [day2#s1] Tuning data from traces and corrections

*Session 1*

- Read a trace and say which label, if any, it carries
- Join staff corrections to traces and reject corrections the interface refuses
- Write tuning examples in chat format with a tool call

Course map: Day 2 of 4, session 1 of 4

#### [day2#trace-anatomy] What does each pilot request leave behind?

*The raw material*

- request: نريد التجديد لمدة سنتين. سجلنا التجاري 4063487462.
- The assistant: `{"name": "renew_membership", "arguments": {"cr_number": "4063487462", "years": 1}}`
- registry desk: status: corrected
- correction: `{"name": "renew_membership", "arguments": {"cr_number": "4063487462", "years": 2}}`

Together, these lines are a trace. The request asks for two years (سنتين), so the correction is the label.

#### [day2#three-statuses] Accepted, corrected, abandoned: what can each trace teach?

*What did a person do with the answer?*

| Status | Traces | The label | What it can teach |
| --- | --- | --- | --- |
| Accepted | 342 | The assistant's own output | The format, again |
| Corrected | 123 | The desk's call | The behaviour it lacks |
| Abandoned | 35 | None | Nothing, until someone labels it |

> **Abandoned traces are not random.** The desk gave up on the hardest requests. Without them the set is easier than production.

#### [day2#accepted-is-not-correct] The desk accepted 342 calls. How many of them are wrong?

*Accepted traces*

**8 of 342** "accepted" means nobody objected, not that the call is right

- A rule finds **2**: the number in the call is not in the request
- The other 6 pass every check: valid, plausible, wrong
- Your project has no answer key: only an audit of a sample tells you the rate

#### [day2#corrections-have-errors] What would the registry refuse in these three values?

*Corrections, as the desk typed them*

| What the desk typed | What the registry says |
| --- | --- |
| `"cr_number": "407197755"` | No: nine digits, not ten |
| `"reason": "no number"` | No: the listed reason is "missing_cr" |
| `"cr_number": "٤٠٤٣٥٨٠٩٤٣"` | No: not Western digits |

> **Validate every label against the tool interface.** 12 of the 123 corrections are rejected.

#### [day2#validate-labels] The tool's own schema is the first reviewer of every label

*Checking every label*

```python
# file: Lab 2.1
for trace in traces:
    call = labels[trace["id"]]          # The assistant's output, or the desk's call
    if call is None:
        continue                        # abandoned: no label
    errors = C.schema_errors(call)      # what the registry would refuse
    if errors:
        rejected.append((trace, call, errors))
    else:
        kept.append((trace, call))
```

#### [day2#chat-format-example] A tuning example is a short conversation with a tool call

*From trace to example*

```json
// file: examples_traces.jsonl
{"id": "R-0143", "source": "correction", "lang": "ar",
 "messages": [
  {"role": "user", "content": "نريد التجديد لمدة سنتين. سجلنا التجاري 4063487462."},
  {"role": "assistant", "content": "",
   "tool_calls": [{"type": "function", "function": {
       "name": "renew_membership",
       "arguments": {"cr_number": "4063487462", "years": 2}}}]}]}
```

Store messages, not finished text: the model's own rules turn them into text (Session 3). `source` stays with every row.

#### [day2#counts-are-the-card] What goes in, and what is dropped?

*500 traces*

| Item | Value |
| --- | --- |
| Accepted, kept | 342 |
| Corrected, kept | 111 |
| Abandoned, no label | 35 |
| Corrections rejected | 12 |

These counts open the dataset card, the page that says what is in a set, what was left out and why.

#### [day2#check-traces] Which rows enter the tuning set?

*Checkpoint*

**Question:** A corrected trace has the desk's call `{"name": "update_record", "arguments": {"cr_number": "4031582699", "field": "city", "value": "مدينة C3"}}`. The interface lists cities in English. What do you do with it?

- A. Keep it: a human correction is always right
- B. Change the value to "City C3" and keep it as the desk's own correction, with no note
- C. Drop it and count it, or send it back to the desk
- D. Replace it with the assistant's original output

#### [day2#lab-2-1] Traces to examples

Lab 2.1 · 25 min

Turn 500 pilot traces and the registry desk's corrections into chat-format examples: keep accepted calls, apply corrections, validate every label against the tool interface and count what was dropped.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D2_1_traces_corrections.ipynb)

- [ ] Read the traces and their statuses (4 min)
- [ ] Join the corrections to the traces (5 min)
- [ ] Validate every label against the tool interface (7 min)
- [ ] Write chat-format examples (5 min)
- [ ] Count what was kept and dropped (4 min)
- [ ] ✱ Stretch: Find accepted traces whose call disagrees with the request text

### Session 2: Teacher generation and verifier filtering

#### [day2#s2] Teacher generation and verifier filtering

*Session 2*

- Generate labels with a larger model under frozen instructions
- Filter teacher outputs with schema checks and rule checks
- Measure yield and estimate the errors a verifier lets through

Course map: Day 2 of 4, session 2 of 4

#### [day2#why-a-teacher] A larger model can label requests nobody corrected

*Labels for what the desk never saw*

- The pilot left **900 requests** with no label at all
- Staff time to label them is scarce; a model's is not
- The larger model becomes the teacher; the small model, its student, learns from its answers

- **The price.** On Day 1 it was wrong on 6 in 100. Whatever enters the set is what the student learns.

#### [day2#teacher-same-format] The instructions are frozen. What else must be settled?

*Before the first call*

- **Format.** Give it the frozen instructions. Its label must be the exact text the student has to produce.
- **Placement.** Real requests are Restricted: a hosted teacher may not see them. Use your own servers, or masked or synthetic requests.
- **Terms.** May its outputs train another model? That goes in the licence line of the memo.

#### [day2#verifier-two-layers] Which wrong labels can a program catch?

*Between the teacher and the set*

A verifier is code that checks every label before it enters the set.

1. **Teacher output** 300
2. **Schema** would the registry accept it? 6 rejected
3. **Rules** does it agree with the request? 1 rejected
4. **Kept** 293

> **A schema knows the interface, not the request.** `"cr_number": "4000000000"` is valid, and an invention.

#### [day2#rule-check-code] A rule compares the call with the text it claims to answer

*The second layer*

```python
# file: Lab 2.2
numbers = CR.findall(C.western_digits(text))   # numbers the request contains
args = call["arguments"]
if "cr_number" in args and args["cr_number"] not in numbers:
    errors.append("the registration number is not in the request")
if call["name"] == "escalate_to_staff" and args.get("reason") == "missing_cr" and numbers:
    errors.append("escalated as missing although the request gives a number")
if call["name"] == "create_membership" and args.get("company_name", "") not in text:
    errors.append("the company name is not in the request")
```

#### [day2#verifier-blind-spot] Which of these does the verifier catch?

*Five errors a teacher makes*

| The teacher's error | Schema | Rules |
| --- | --- | --- |
| Answers in prose | **caught** |  |
| Invents a registration number | passes | **caught** |
| Takes the partner's registration number | passes | passes: it is in the request |
| Renews where a certificate was asked for | passes | passes |
| Writes two years for "one year" | passes | passes |

The last three are wrong **decisions**: only a person who reads the request finds them.

#### [day2#yield-is-not-quality] How many of the 293 are right?

*293 of 300 labels passed*

- **97.7%** the yield: the share of labels that passed
- **0 of 30** errors found when the desk audits a sample
- **8** wrong labels among the 293 (answer key)

> **For the card:** "audit of 30 kept examples, 0 errors, 95% upper bound 11%". Yield says how much passed, not whether it is right.

#### [day2#check-verifier] What did the verifier prove?

*Checkpoint*

**Question:** A teacher labelled 1,000 requests. Schema and rule checks kept 960. Nobody has read any of them. What can you state about the 960?

- A. They are 96% accurate
- B. They contain no errors: the bad ones were rejected
- C. They cannot be used until staff read every one
- D. They are valid and agree with their requests; their error rate is unknown until a sample is audited

#### [day2#lab-2-2] Teacher and verifier

Lab 2.2 · 25 min

Label 300 unlabelled requests with the larger model, filter the outputs with schema and rule checks, and measure the yield and the errors that still pass.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D2_2_teacher_filter.ipynb)

- [ ] Label 300 requests with the larger model (4 min)
- [ ] Schema checks (5 min)
- [ ] Two rule checks against the request (8 min)
- [ ] Yield, and what was rejected (4 min)
- [ ] Audit 30 kept examples (4 min)
- [ ] ✱ Stretch: Add a third rule and measure whether it rejects a right answer

### Session 3: Chat templates and tool-call formats

#### [day2#s3] Chat templates and tool-call formats

*Session 3*

- Render a conversation with a model's own chat template
- Find formatting faults that harm training: a turn that never ends, a foreign tool-call format, unmasked labels
- Check rendered examples token by token before training

Course map: Day 2 of 4, session 3 of 4

#### [day2#model-sees-one-string] The model never sees your messages: it sees one string

*What the model actually reads*

```text
# file: what the course model reads
<|im_start|>user
نأمل إرسال شهادة العضوية للسجل التجاري 4029184372.<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "issue_certificate", "arguments": {"cr_number": "4029184372", "kind": "membership"}}
</tool_call><|im_end|>
```

- `<|im_end|>` is this model's end-of-turn token: it says "the answer stops here"
- The program that turns messages into this string is the model's chat template

#### [day2#template-is-part-of-model] The chat template is part of the model

*One shape, three places*

- The base model was trained on strings in exactly this shape
- The server will send your adapter exactly this shape
- So train on it too: **use the template, do not rewrite it**

> **Recap.** The loss measures how badly a model predicts its training text; training lowers it.

- **What goes wrong.** With a hand-written format **the loss still falls**: the model learns whatever text it is given. The fault shows in production.

#### [day2#generation-prompt] The server sends the prompt; training adds the answer

*Two texts from one example*

- **Prompt.** The request, then the marker that opens the assistant's turn (`add_generation_prompt=True`). The model writes the rest.
- **Full.** The whole conversation with the answer and its end-of-turn token. It must **start with** the prompt, character for character.

> **So training knows where the answer starts:** the end of the prompt.

#### [day2#tool-call-formats-differ] Two model families, two ways to write the same call

*Tool-call formats*

##### Qwen3: JSON in tags

```text
<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris"}}
</tool_call>
```

##### LFM3: an XML form in tags

```text
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>
```

Change the base model and the set must be written again. Store messages, never finished strings.

#### [day2#three-faults] Three faults that train "fine". What does each do in service?

*A colleague's hand-written format*

- **1 · No end.** No end-of-turn token after the answer. It never learns to stop: every answer runs to the token limit.
- **2 · A foreign call.** `str(call)`: single quotes, no tags. It is taught a format failure: the registry cannot parse it.
- **3 · Loss on everything.** The loss counts every token. A third of the training goes into predicting members' requests.

#### [day2#label-mask] The loss is taken on the assistant's turn only

*Fault 3, fixed*

A label mask hides the prompt from the loss: PyTorch ignores every label of -100.

```python
# file: Lab 2.3
prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
full_ids   = tok(full,   add_special_tokens=False)["input_ids"]
labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
#         ignored by the loss       the tool call and the end of turn
```

> **Also a data-protection measure:** a model trained to predict requests can reproduce what members wrote.

#### [day2#round-trip-check] Encode, decode, compare: does the text survive?

*The check people skip*

The tokeniser cuts text into tokens, and joins them back.

**written:** الرد على owner289@member.example أو الاتصال على 0509022407.

**decoded (weak example):** الرد على owner289<|unk|>member.example أو الاتصال على 0509022407.

The course tokeniser has no token for the @ sign. Masking removes the address first (Lab 2.4): then 50 of 50 examples survive.

#### [day2#check-template] It answers, and then it keeps writing

*Checkpoint*

**Question:** A new adapter writes the correct tool call and then continues with more calls and stray text until the token limit. The base model never did this. Where do you look first?

- A. The training text: is there an end-of-turn token after the assistant's answer?
- B. The learning rate: it was too high
- C. The server: raise the token limit
- D. The tuning set: it needs more examples

#### [day2#lab-2-3] Three formatting faults

Lab 2.3 · 25 min

Render examples with the model's chat template, then find and fix three faults in a hand-written renderer that would harm training.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D2_3_chat_templates.ipynb)

- [ ] Render one example with the model's template (5 min)
- [ ] Fault 1: the turn that never ends (5 min)
- [ ] Fault 2: a tool call the template would not write (6 min)
- [ ] Fault 3: a loss on the whole conversation (6 min)
- [ ] Check the fixed renderer on 50 examples (3 min)
- [ ] ✱ Stretch: Render the same example with a second model's template and list the differences

### Session 4: Deduplication, decontamination and personal data

#### [day2#s4] Deduplication, decontamination and personal data

*Session 4*

- Remove near-duplicates with a stated rule and threshold
- Report overlap with the test set, separating leaks from template collisions
- Scan a tuning set for personal data and mask it

Course map: Day 2 of 4, session 4 of 4

#### [day2#three-silent-problems] Three problems in the raw set. What harm does each do?

*What a loss curve will never show*

- **Near-duplicates.** The same request, sent twice, the second time with "Hello". The set looks larger than it is, and repeats one member's wording.
- **Test requests.** A request of the test set, inside the tuning set. A leak: every score on Day 4 is too high, by an unknown amount.
- **Personal data.** Names, mobile numbers, identity numbers. Not needed to choose a tool, and a model can reproduce it.

#### [day2#near-duplicate-rule] How does a program see that these are one request?

*Two messages from one member*

**first:** Kindly extend the membership of CR 4013583134 by 1 year.

**second:** Kindly extend the membership of CR 4013583134 by 1 year. Regards.

- Cut both into runs of three words, in lower case, without punctuation
- Containment: shared runs divided by the runs of the shorter text
- At 0.9 or more, for the same registration number, remove the second

#### [day2#threshold-tradeoff] Would a threshold of 0.8 call these one request?

*Two messages, two members*

**first:** نرجو إرسال قائمة بجميع الأعضاء العاملين في الاستشارات.

**second:** نرجو إرسال قائمة بجميع الأعضاء العاملين في الأجهزة الطبية.

- **Yes, wrongly.** Only the activity differs, so five of six word runs are shared: one request at 0.8, two at 0.9
- The threshold of 0.8 removed 82 rows; 0.9 removed 67
- **Read what a threshold removes** before you accept it

#### [day2#leak-or-collision] Two rows match test requests. Which one is a leak?

*Overlap with the test set*

| Row in the tuning set | What it is | In the lab |
| --- | --- | --- |
| "We are M16 Supplies Est. from City C3 … CR 4001995900" | **A leak:** a test case, with the same registration number | 18 removed |
| "We need a membership certificate as soon as possible." | **A template collision:** a short text that many members write alike | 31 kept, and counted |

Removing the second would delete a whole kind of request from training.

#### [day2#personal-data-scan] Which of these can a search pattern find?

*Personal data in 661 rows*

| Item | Value |
| --- | --- |
| Mobile numbers | 248 |
| Identity numbers | 71 |
| E-mail addresses | 56 |
| Names | 192 |

- A pattern finds numbers and addresses
- Names need a list: here, the registry's owners
- Mask them: `[PHONE]`, `[NAME]`, `[ID]`, `[EMAIL]`. A second scan finds 0

> **"0 found" is a claim about the scan.** A name that is not on the list passes, and the card says so.

#### [day2#mask-both-sides] Mask in training and in service, with the same function

*One function, two places*

1. **Request** "… Contact: Tirtan Al-Tirtani, mobile 0525658054, ID 1168502369."
2. **Mask** in the data pipeline, and in front of the server
3. **Model** "… Contact: [NAME], mobile [PHONE], ID [ID]."

> **Mask only the tuning set** and production sends the model digits it never met.

#### [day2#cleaning-changes-mix] Cleaning removed 85 rows. Did it change the mix?

*746 rows before, 661 after*

| Item | Value |
| --- | --- |
| Escalations before | 145, or 19% |
| Escalations after | 108, or 16% |

- Requests with no number are short and alike, so more of them were removed
- Escalating is a behaviour the assistant lacks: Day 3 measures it on its own

#### [day2#overlap-report] The overlap report says what was removed, by which rule

*The evidence of the day*

| Step | Rows |
| --- | --- |
| Raw examples (traces, corrections, teacher) | 746 |
| Near-duplicates removed | 67 |
| Leaks removed | 18 |
| Template collisions kept | 31 |
| Tuning set: 295 traces, 92 corrections, 274 teacher; 336 Arabic, 325 English | 661 |

Rule: containment of three-word runs at 0.9 or more, within the same registration number.

#### [day2#check-overlap] Leak or not?

*Checkpoint*

**Question:** Your overlap check flags a tuning row: "We want to renew for two years. Thank you." The same sentence is in the test set. Neither names a company or a number. What goes in the report?

- A. A leak: remove it, and remove every row like it
- B. A template collision: keep it, and report how many there are
- C. Nothing: generic sentences need no mention
- D. Remove the sentence from the test set instead

#### [day2#lab-2-4] Clean the set

Lab 2.4 · 25 min

Remove near-duplicates from the raw examples, find and remove overlap with the test set, scan for personal data, mask it and write the overlap report.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D2_4_dedup_pii.ipynb)

- [ ] Remove near-duplicates (6 min)
- [ ] Find overlap with the test set (7 min)
- [ ] Scan for personal data (5 min)
- [ ] Mask and scan again (4 min)
- [ ] Write the overlap report (3 min)
- [ ] ✱ Stretch: Count escalation examples before and after cleaning: what did cleaning change?

#### [day2#wrap-up] Three things to keep

*Day 2*

- **Every label has a source and a check.** Validate each against the tool, and count what you drop.
- **Train on the server's string.** The model's own template, an end of turn, a masked prompt.
- **Clean, and say how.** Repeats, leaks and personal data, each with a rule a reader can dispute.

#### [day2#next] Day 3 · Train adapters and distil

*Tomorrow*

The 661 examples meet a model: an adapter, the settings that matter, and a student that learns from its teacher.

- Before tomorrow: run the setup check once on a GPU runtime in Colab, or plan to train on your laptop
- Read again how a training loop updates weights: tomorrow freezes almost all of them
