<!-- academy:title -->
# Model Adaptation: Fine-Tuning, Distillation and Small Models

تكييف النماذج: الضبط الدقيق والتقطير والنماذج الصغيرة

AI Engineering Track · SDAIA Academy · AE-310 · Level 300

Decide when a small model is worth adapting, then tune, distil, evaluate and serve it with numbers you can defend

Participants decide when adapting a model is worth it and then do it well. For a fictional chamber of commerce whose bilingual registration requests must stay on its own servers, a prompted small open-weight model fails at field extraction and tool calls. They sort the failures, set a stronger prompted baseline, fine-tune a small encoder to route requests and weigh it against a classical baseline and a prompted model, build a tuning set from traces, staff corrections and filtered teacher outputs, train low-rank adapters, distil a larger model's tool-call behaviour, evaluate against the base and a larger prompted model, and serve the result quantised with several adapters. Post-training at scale is AE-406.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with a short revision list before Day 1 and a tracked follow-up task

**Course page:** https://sdaiaacademy.github.io/ae-310/
<!-- /academy:title -->

## Outcomes

| | Outcomes | Level | Evidence |
|---|---|---|---|
| LO1 | Analyse the failures of a prompted model and assign each failure class to prompting, retrieval, tuning or distillation, given 100 bilingual requests run through the small model and a larger reference model | Applied | a decision table with counts per failure class and the chosen approach |
| LO2 | Prepare a tuning dataset from traces, corrections and teacher outputs, with template rendering, verifier filtering, deduplication, decontamination and personal-data removal, given 500 synthetic traces, staff corrections and a teacher model | Applied | a dataset with its card and an overlap report against the test set |
| LO3 | Configure and train low-rank adapters on a 16-bit and a 4-bit base model within the memory of one free-tier GPU, given a small open-weight model and the tuning set | Applied | training logs, the adapter and a memory and time comparison |
| LO4 | Evaluate the adapted model against the base and a larger prompted model with paired statistics, language slices, regression and safety checks, given a held-out bilingual test set and a general-ability check | Performance | an evaluation report with intervals and the regressions found |
| LO5 | Deploy a quantised small model with several adapters and measure throughput, latency and cost per thousand requests, given one accelerator and a target request rate | Performance | a load-test report with the serving configuration |
| LO6 | Decide whether to ship the adapted model, weighing quality, cost, licence terms and data placement, given the evaluation and load-test results | Performance | a one-page decision memo defended live |
| LO7 | Fine-tune a pretrained encoder with a classification head and choose between a classical baseline, a prompted model and the fine-tuned encoder by quality on every language variety, latency and cost per thousand requests, given 369 labelled requests, an encoder pretrained without labels and a latency budget | Applied | a three-row comparison table by variety, latency and cost, and a routing decision with its rule |

<!-- academy:units -->
## Units

| Unit | Title | Sessions | Slides |
|---|---|---|---|
| Day 1 | Decide whether to adapt | Prompt, retrieve, tune or distil; The baseline tuning must beat; Fine-tuning an encoder for classification; Cost and placement of the options | [`slides/day1.html`](slides/day1.html) |
| Day 2 | Data for tuning | Tuning data from traces and corrections; Teacher generation and verifier filtering; Chat templates and tool-call formats; Deduplication, decontamination and personal data | [`slides/day2.html`](slides/day2.html) |
| Day 3 | Train adapters and distil | Low-rank adapters; Quantised adapters and memory; Settings that matter; Distilling a behaviour | [`slides/day3.html`](slides/day3.html) |
| Day 4 | Evaluate and serve | Paired evaluation against the base; Regressions and safety after tuning; One base, several adapters; Cards and the decision memo | [`slides/day4.html`](slides/day4.html) |
| Capstone | Capstone: an adapted small model and its defence |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**A regional chamber of commerce.** The case organisation is a fictional regional chamber of commerce whose members send registration requests in Arabic and English: new memberships, renewals, record changes and certificates. The requests must stay on the chamber's own servers, and its registration assistant, on a small open-weight model, fails at field extraction and registry tool calls when it is only prompted. Participants sort the failures, freeze a prompted baseline, fine-tune a small encoder to route requests to five desks and weigh it against a classical baseline and a prompted model, build a tuning set from 500 pilot traces, staff corrections and filtered teacher outputs, train low-rank adapters on 16-bit and 4-bit bases, distil a larger model's tool-call behaviour, evaluate with paired statistics by language, check for regressions, and serve two adapters on one quantised base under load. All data is synthetic and generated with a fixed seed.

The people of the case, by role: the director of member services (who signs the decision), the registry desk supervisor (whose team corrects the assistant), the infrastructure engineer (who owns the one accelerator), the data protection officer, the legal counsel and the machine learning engineer (the participant's role).

## How the course is organised

**Before Day 1.** Revise four topics: fine-tuning a pretrained model with a training loop or a training library, comparing two systems on an evaluation set with a paired test, structured output and tool calls from a language model, and serving a model behind an endpoint. Run [`labs/00_setup_check.ipynb`](labs/00_setup_check.ipynb) once. The practice questions on the course page are a self-check: they are not supervised and carry no marks.

Each teaching day has four sessions of about 50 minutes: 20 to 25 minutes of concepts, a checkpoint, then a 25-minute lab. Every lab starts from supplied files, adapters or run logs, so no lab depends on an earlier one, and every lab has a complete solution.

Days 1 and 2 call two free hosted open-weight models, a small one and a larger one. Days 3 and 4 train and serve: on any processor with the course's own small model (about one million parameters, shipped in the repository), or on a free notebook GPU with a small open-weight model from the Hub, which is downloaded into the notebook runtime and never onto a laptop. `labs/README.md` says what each lab needs and what the course authors could and could not run.

**AI policy.** Assistants are off in Lab 1.1, the first failure analysis. In the other labs an assistant may explain a library call or an error; it does not write the data pipeline. In the capstone assistants are allowed in full, and the work is defended live.

**Responsible use.** The registration requests are synthetic but shaped like Restricted data: Lab 2.4 scans the tuning set for personal data and masks it, Day 1 records the licence of each model adapted, Lab 1.3 sets a quality floor for every language variety, and Day 4 reports Arabic and English slices and refusal behaviour after tuning, so that a regression is visible before release.

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | Sort the failures | [`D1_1_failure_sort.ipynb`](labs/D1_1_failure_sort.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D1_1_failure_sort.ipynb) |
| 1.2 | Day 1 · Session 2 | Freeze the baseline | [`D1_2_prompt_baseline.ipynb`](labs/D1_2_prompt_baseline.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D1_2_prompt_baseline.ipynb) |
| 1.3 | Day 1 · Session 3 | Baseline, prompted model or fine-tuned encoder | [`D1_3_encoder_choice.ipynb`](labs/D1_3_encoder_choice.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D1_3_encoder_choice.ipynb) |
| 1.4 | Day 1 · Session 4 | Cost of two options | [`D1_4_cost_placement.ipynb`](labs/D1_4_cost_placement.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D1_4_cost_placement.ipynb) |
| 2.1 | Day 2 · Session 1 | Traces to examples | [`D2_1_traces_corrections.ipynb`](labs/D2_1_traces_corrections.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D2_1_traces_corrections.ipynb) |
| 2.2 | Day 2 · Session 2 | Teacher and verifier | [`D2_2_teacher_filter.ipynb`](labs/D2_2_teacher_filter.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D2_2_teacher_filter.ipynb) |
| 2.3 | Day 2 · Session 3 | Three formatting faults | [`D2_3_chat_templates.ipynb`](labs/D2_3_chat_templates.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D2_3_chat_templates.ipynb) |
| 2.4 | Day 2 · Session 4 | Clean the set | [`D2_4_dedup_pii.ipynb`](labs/D2_4_dedup_pii.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D2_4_dedup_pii.ipynb) |
| 3.1 | Day 3 · Session 1 | Train an adapter, read the curves | [`D3_1_lora_adapter.ipynb`](labs/D3_1_lora_adapter.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D3_1_lora_adapter.ipynb) |
| 3.2 | Day 3 · Session 2 | The same adapter on a 4-bit base | [`D3_2_four_bit.ipynb`](labs/D3_2_four_bit.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D3_2_four_bit.ipynb) |
| 3.3 | Day 3 · Session 3 | Read a sweep, add a run | [`D3_3_sweep.ipynb`](labs/D3_3_sweep.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D3_3_sweep.ipynb) |
| 3.4 | Day 3 · Session 4 | Distil a behaviour | [`D3_4_distil.ipynb`](labs/D3_4_distil.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D3_4_distil.ipynb) |
| 4.1 | Day 4 · Session 1 | Three systems, two languages | [`D4_1_paired_eval.ipynb`](labs/D4_1_paired_eval.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D4_1_paired_eval.ipynb) |
| 4.2 | Day 4 · Session 2 | What got worse | [`D4_2_regressions.ipynb`](labs/D4_2_regressions.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D4_2_regressions.ipynb) |
| 4.3 | Day 4 · Session 3 | Two adapters, one base, under load | [`D4_3_serve_adapters.ipynb`](labs/D4_3_serve_adapters.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D4_3_serve_adapters.ipynb) |
| 4.4 | Day 4 · Session 4 | Cards, memo and capstone task | [`D4_4_cards_memo.ipynb`](labs/D4_4_cards_memo.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-310/blob/main/labs/D4_4_cards_memo.ipynb) |
<!-- /academy:labs -->

## Capstone

An adapted small model for a task of the participant's choice, submitted as a public repository with the dataset card, evaluation against the base and a larger prompted model, serving cost and decision memo, followed by a ten-minute defence

**Submission:** A public repository link. The repository holds the adaptation decision, the tuning data with its dataset card and overlap report, the training and evaluation run logs with timestamps, the adapter, the evaluation against the base and a larger prompted model, the load-test report with cost per thousand requests, and the one-page decision memo. In the ten-minute defence the participant re-runs the paired comparison and explains one regression the assessor selects.

**Assessment.** The capstone repository on a five-criterion rubric: adaptation decision 15, data quality 25, training 15, evaluation 30, serving and cost 15 (75%). The live defence of the decision memo (25%). Passing needs 70% overall and at least 60% on the capstone rubric. The repository holds training and evaluation run logs with timestamps; in the defence the participant runs the paired comparison again and explains one regression the assessor selects.

**Follow-up task.** Within four weeks of the capstone day, run your paired comparison again on at least 30 requests collected after the course, with personal data removed. Add the result with its interval to the repository, next to the first one, and one sentence on whether your decision memo still holds. Send the trainer the link to the commit.

## Prerequisites

- AE-202 Deep Learning and Generative AI Fundamentals
- AE-203 Building Applications on Language Models
- AE-205 Deploying AI Services: Containers, Serving and Monitoring
- AE-207 Responsible and Secure AI Engineering Practice
- Fine-tunes a pretrained model with a training loop or a training library
- Compares two systems on an evaluation set with a paired test

<!-- academy:tools -->
## Tools

Each line is a capability; the examples are interchangeable.

- **Small open-weight models:** an instruction-tuned small model, a small model from a second family, an Arabic-capable open-weight model
- **Fine-tuning libraries:** Transformers with PEFT and TRL, a plain PyTorch training loop
- **Model evaluation harness:** Inspect, lm-evaluation-harness
- **Inference server with adapter support:** vLLM, SGLang, llama.cpp
- **Experiment tracking:** MLflow, a run log committed to the repository
- **Load testing:** Locust, k6
- **Compute:** a free notebook GPU, Academy GPU hours
<!-- /academy:tools -->

<!-- academy:sources -->
## Sources

### Adapters, quantisation and distillation

- [Hu et al.: LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Dettmers et al.: QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hinton, Vinyals and Dean: Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [Biderman et al.: LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)
- [Qi et al.: Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To](https://arxiv.org/abs/2310.03693)

### Encoders for classification

- [Devlin et al.: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
- [Gururangan et al.: Don't Stop Pretraining: Adapt Language Models to Domains and Tasks](https://arxiv.org/abs/2004.10964)
- [Kirkpatrick et al.: Overcoming Catastrophic Forgetting in Neural Networks](https://arxiv.org/abs/1612.00796)

### Libraries and servers

- [PEFT documentation: LoRA](https://huggingface.co/docs/peft/developer_guides/lora)
- [Transformers documentation: chat templates](https://huggingface.co/docs/transformers/chat_templating)
- [Transformers documentation: bitsandbytes quantisation](https://huggingface.co/docs/transformers/quantization/bitsandbytes)
- [TRL documentation: the supervised fine-tuning trainer](https://huggingface.co/docs/trl/sft_trainer)
- [vLLM documentation: LoRA adapters](https://docs.vllm.ai/en/latest/features/lora.html)
- [llama.cpp: the server and its options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [GGUF, the file format of llama.cpp](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- [Locust documentation](https://docs.locust.io/en/stable/)
- [Inspect, an evaluation framework](https://inspect.aisi.org.uk/)
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [MLflow tracking](https://mlflow.org/docs/latest/ml/tracking/)
- [Google Colab: frequently asked questions](https://research.google.com/colaboratory/faq.html)

### Models and their licences

- [Qwen3-0.6B model card (Apache License 2.0)](https://huggingface.co/Qwen/Qwen3-0.6B)
- [LFM3-1.7B model card](https://huggingface.co/LiquidAI/LFM3-1.7B)
- [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE)
- [Command R7B Arabic model page (CC BY-NC 4.0, gated)](https://huggingface.co/CohereLabs/c4ai-command-r7b-arabic-02-2025)
- [ALLaM-7B-Instruct-preview model card](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview)
- [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- [Creative Commons Attribution-NonCommercial 4.0: legal code](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en)
- [OpenRouter: models and published prices](https://openrouter.ai/models)

### Cards

- [Gebru et al.: Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
- [Mitchell et al.: Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)

### National references

- [Personal Data Protection Law](https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf)
- [Implementing Regulation of the Personal Data Protection Law](https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf)
- [Data Classification Policy](https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf)
- [Generative AI Guideline for Government](https://sdaia.gov.sa/en/SDAIA/about/Files/GenAIGuidelinesForGovernmentENCompressed.pdf)
- [Principles of AI Ethics](https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf)
<!-- /academy:sources -->

## National references

- Personal Data Protection Law: https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf
- Implementing Regulation of the Personal Data Protection Law: https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf
- Data Classification Policy (National Data Management Office, SDAIA): https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf
- Generative AI Guideline for Government (SDAIA): https://sdaia.gov.sa/en/SDAIA/about/Files/GenAIGuidelinesForGovernmentENCompressed.pdf
- Principles of AI Ethics (SDAIA): https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf
