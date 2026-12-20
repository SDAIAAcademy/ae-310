# Answer key · the planted problems

For trainers. Every problem below was put into the case on purpose by `prepare_data.py` (seed 310), `_tools/make_reference.py` and `_tools/train_reference.py`. The counts are those of the course's own run: Days 1 and 2 with the scripted stand-in for the hosted models, Days 3 and 4 with the course model on a processor. With a real key, or on the hub tier, the counts differ and the labs skip the assertions that depend on them.

## Day 1

| Lab | What is planted | Where it shows | Count |
|---|---|---|---|
| 1.1 | Three failure classes in the small model's outputs: knowledge (a wrong or invented activity code), format (prose, a Markdown fence, a Python dictionary, Arabic-Indic digits in the call), behaviour (the partner's number, a missed escalation, the wrong tool, the wrong number of years) | `data/reference/outputs/small_v0_100.jsonl` | small model 27 of 100 right; failures: knowledge 10, format 37, behaviour 26. Larger model 63 right; 23, 9, 5 |
| 1.2 | A weak first prompt, so that an unfair baseline can be shown | `prompts.py`, versions 0 to 4 | 27, 35, 50, 52, 67 of 100; frozen baseline 67 (95% interval 57% to 75%); the larger model with the same prompt 94 |
| 1.3 | Desk routing in three varieties: 369 labelled requests with only 40 in Gulf dialect; half the 294 test requests in phrasings no labelled request uses (they occur only in the unlabelled archive the encoder read); a scripted stand-in that is weaker in Gulf dialect; planning figures that put the prompted model over the latency budget | `data/desks/`, `models/course-enc-tiny/`, `data/reference/d1_3_encoder.json` | macro F1, all / English / MSA / Gulf / new phrasing: baseline 0.903 / 0.819 / 0.902 / 0.942 / 0.823; stand-in 0.908 / 0.930 / 0.947 / 0.836 / 0.928; encoder 0.951 / 0.943 / 0.912 / 0.991 / 0.893 (epoch 3 of 12 kept; 18 s in full mode). Encoder minus baseline, paired bootstrap on all 294: +0.047 [0.003, 0.100]; Gulf +0.049 [0.000, 0.123]; new phrasing +0.071 [−0.009, 0.160]. In quick mode the participant's 3-epoch run is replaced by the supplied run for tasks 3 to 5, so the decision is the same. Only the encoder clears 0.85 on every variety and the 150 ms budget: chosen |
| 1.4 | The token saving does not repay tuning at the chamber's volume; tuning adds a cost to every request a version serves; the hosted model is far cheaper, and placement, not cost, decides | `data/prices.json`, `data/onprem.json` | tokens 618 prompted, 30 tuned, 32 output; small model SAR 0.210 prompted against 0.033 tuned per 1,000, a saving of 0.176; tuning SAR 13,260 per version, SAR 55.25 per 1,000 over six months at 40,000 a month; payback by tokens after about 75 million requests; hosted SAR 0.51 per 1,000; own machine SAR 5,655 a month (supplied), SAR 141.38 per 1,000 |

## Day 2

| Lab | What is planted | Where it shows | Count |
|---|---|---|---|
| 2.1 | Abandoned traces with no label | `status == "abandoned"` | 35 of 500 |
| 2.1 | Corrections the tool interface rejects: the reason "no number", which is not on the list (6), Arabic-Indic digits (4), a number one digit short (2) | `data/corrections.jsonl` | 12 of 123 |
| 2.1 | Accepted traces whose call is wrong | answer key in `data/reference/d2_1_examples.json` (`wrong_labels_left`) | 8 of 342; the stretch rule finds 2 (R-0058, R-0179) |
| 2.2 | Teacher errors of two kinds: detectable (prose, an invented number, a wrong escalation) and undetectable (the partner's number, the wrong tool, the wrong years) | `data/reference/outputs/teacher_pool.jsonl` | 15 wrong of 300; schema rejects 6, rules 1; 8 wrong labels kept among 293 (2.7%) |
| 2.2 | An audit that finds nothing | `data/reference/audit_30.jsonl` | 0 of 30; 95% upper bound 11.4% |
| 2.3 | A hand-written renderer with three faults: no end-of-turn token, the call printed as a Python dictionary, labels on the whole text | `naive_render` in the notebook | the example has 82 tokens, 56 supervised with the mask |
| 2.3 | A tokeniser without the `@` sign | the round-trip cell | an unmasked e-mail address decodes with an unknown-token marker |
| 2.4 | Near-duplicates: the same request sent again with a greeting | `data/reference/examples_raw.jsonl` | 67 removed of 746 at threshold 0.9 |
| 2.4 | Test requests that reappear in the pilot traces | 23 planted in the 500 traces | 18 reach this step with a registration number and are removed |
| 2.4 | Template collisions: short requests with no number that nearly match a test request; five of them are planted copies | | 31 kept and reported |
| 2.4 | Personal data in free text | | 248 mobile numbers, 192 names, 71 identity numbers, 56 e-mail addresses; 0 after masking |

## Days 3 and 4

The numbers of Days 3 and 4 are in the supplied files and are printed by the solution notebooks; they are not repeated here, so that this key cannot drift from them.

| Lab | What is planted | Supplied file |
|---|---|---|
| 3.1 | A run with a learning rate fifty times too high, no warm-up and no decay | `data/reference/d3_1_bad_run.json` |
| 3.3 | One missing cell in the sweep (rank 32 at learning rate 0.002) | `data/reference/d3_3_sweep.json`, key `held_out` |
| 3.4 | Wrong teacher labels that the verifier kept, with their right calls | `data/reference/d3_4_teacher_errors.jsonl` |
| 4.2 | An adapter trained with no example of refusing or of the general tasks, and one trained with 200 replay examples | `adapters/registry-4bit/`, `adapters/registry-replay/`, `data/reference/d4_checks.json` |

## Not planted

Two findings came out of building the course and were kept because they teach: the first deduplication threshold (0.8) merged different short requests (Day 2, session 4), and the course tokeniser cannot represent the `@` sign (Day 2, session 3).
