# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.6", "tokenizers>=0.21", "numpy>=2.0"]
# ///
# %% [markdown]
# # Lab 1.3 · Baseline, prompted model or fine-tuned encoder
#
# Day 1 · Session 3 (Fine-tuning an encoder for classification) · 25 min.
#
# The chamber's second task: before the assistant writes a tool call, every request goes to one of five desks of
# the registry: membership, renewals, records, certificates or other. You build the third way to route,
# a small pretrained encoder with a classification head, fine-tuned on 369 labelled requests. Then you
# put it beside a classical baseline and a prompted small model in one table, by quality, latency and
# cost, and choose.
#
# **Reference state.** `data/desks/` (369 labelled training requests, 99 for validation, 294 for the test,
# and the case's planning figures), `models/course-enc-tiny/` (the course encoder: it read 12,000 unlabelled
# requests of earlier years in English, Modern Standard Arabic and Gulf dialect, without labels) and
# `data/reference/d1_3_encoder.json` (the course's own fine-tuning run). Nothing from Labs 1.1 and 1.2 is
# needed. Nothing is downloaded. Fine-tuning takes a few minutes on a laptop processor.
#
# **Tasks**
# - [ ] 1 · Two ways to route, scored on the test set (4')
# - [ ] 2 · A classification head and a training loop (8')
# - [ ] 3 · Quality by variety and by phrasing (4')
# - [ ] 4 · Latency and cost per thousand requests (5')
# - [ ] 5 · Choose, and write the decision (4')
# - [ ] ✱ Stretch · Train the encoder on 50 labels and on 150: where does the baseline stop being worse?

# %%
#@setup
Q.banner("Lab 1.3")

# %%
import copy
import json
import time
from datetime import datetime, timezone

import torch
import torch.nn as nn
import torch.nn.functional as F

import desks as D
import encoder as E

torch.manual_seed(313)
torch.set_num_threads(int(os.environ.get("ADAPT_THREADS", "4")))
train, val, test = D.load("train"), D.load("val"), D.load("test")
PLAN = D.planning()
out = Q.artifacts("D1_3")
count = lambda rows, key: {k: sum(r[key] == k for r in rows) for k in sorted({r[key] for r in rows})}
Q.show("The data", [("set", "requests", "by variety", "by desk"),
                    ("train", len(train), count(train, "variety"), count(train, "desk")),
                    ("validation", len(val), count(val, "variety"), ""),
                    ("test", len(test), count(test, "variety"), count(test, "desk"))])
print("test requests in phrasings no labelled request uses:", sum(r["phrasing"] == "new" for r in test))

# %% [markdown]
# ## 1 · Two ways to route, scored on the test set (4')
#
# **The classical baseline** counts words and three-letter pieces of words, with the Arabic letter
# variants folded together (أ إ آ to ا, ة to ه), and puts a linear classifier on the counts. It needs labels,
# and it trains on a processor without an accelerator. **The prompted small model** is asked to name the desk, with a one-paragraph
# description of the five desks: it needs no labels at all. Without a key, the scripted stand-in answers.
#
# Both are supplied. Run the cell and read the two rows. The score is **macro F1**: the F1 of each desk,
# averaged, so that the small "other" desk counts as much as the large ones.

# %%
t0 = time.perf_counter()
baseline = D.Baseline().fit(train)
pred_base = baseline.predict([r["text"] for r in test])
print(f"baseline trained in {time.perf_counter() - t0:.1f} s")
prompted = D.ask_prompted(test)
pred_prompt = [p["desk"] for p in prompted]
scores = {"classical baseline": D.by_variety(test, pred_base), "prompted small model": D.by_variety(test, pred_prompt)}
for name, s in scores.items():
    print(f"{name:22s}", s)
print("prompted answers that name no desk:", sum(p == "unparsed" for p in pred_prompt), "| source:", prompted[0]["source"])

# %% [markdown]
# 👀 **Look at** the baseline's column "new phrasing". The baseline has only seen the words of the
# labelled requests. What happens when a member writes the same request in words it never saw?

# %% [markdown]
# ## 2 · A classification head and a training loop (8')
#
# The encoder returns one vector of 64 numbers per token. A desk needs one vector per **request**: the
# mean of the vectors of the real tokens (padding left out). A linear layer turns that vector into five
# scores, one per desk. Fine-tuning trains the head and every weight of the encoder together, with a small
# learning rate, and keeps the epoch with the best macro F1 on the **validation** set.
#
# ✏️ **Exercise** · Complete `Router.forward`: run the encoder, average the hidden states over the
# positions where `ids != 0`, apply dropout and the head. Then complete `train_epoch(model, opt, x, y)`:
# one pass over the shuffled data in batches of 32 with cross-entropy; return the mean loss (how far the
# scores are from the right desks: lower is better).

# %%
class Router(nn.Module):
    def __init__(self, encoder: E.Encoder, n_labels: int):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(encoder.cfg.d, n_labels)

    def forward(self, ids):
        # BEGIN SOLUTION
        mask = ids != 0
        h = self.encoder(ids, mask)
        pooled = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(self.drop(pooled))
        # END SOLUTION


def train_epoch(model, opt, x, y) -> float:
    # BEGIN SOLUTION
    model.train()
    perm, total = torch.randperm(len(x)), 0.0
    for s in range(0, len(x), 32):
        idx = perm[s:s + 32]
        loss = F.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    return total / len(x)
    # END SOLUTION


# %%
tok = E.load_tokenizer()
MASK_ID = tok.token_to_id("[MASK]")
(xtr, ytr), (xva, yva), (xte, yte) = D.tensors(tok, train), D.tensors(tok, val), D.tensors(tok, test)


def fine_tune(epochs: int, lr: float = 1e-3):
    """Trains every weight; keeps the weights of the epoch with the best validation macro F1.

    In every epoch 15% of the input tokens are replaced by [MASK], as in the encoder's pretraining:
    with a few hundred labels the model would otherwise learn single words by heart.
    """
    torch.manual_seed(313)
    model = Router(E.load(), len(D.DESKS))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    log, best, best_state = [], -1.0, None
    for ep in range(epochs):
        loss = train_epoch(model, opt, E.mask_tokens(xtr, MASK_ID), ytr)
        f1 = D.macro_f1([r["desk"] for r in val], D.predict(model, xva))
        log.append({"epoch": ep + 1, "train_loss": round(loss, 4), "val_macro_f1": round(f1, 4),
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        if f1 > best:
            best, best_state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, log


EPOCHS_FULL = 12
EPOCHS = Q.pick(EPOCHS_FULL, 3)
t0 = time.perf_counter()
try:
    model, log = fine_tune(EPOCHS)
    source = "your run"
except NotImplementedError:
    print("↩️  Exercise not done yet: using the supplied fine-tuned encoder and its log")
    model, _ = E.load_classifier(E.ENC_DIR / "desks-full.pt")
    log, source = Q.reference("d1_3_encoder")["log"], "supplied run"
pred_enc = D.predict(model, xte)
for e in log[::5] + [log[-1]]:
    print(f"  epoch {e['epoch']:2d}  train loss {e['train_loss']:.3f}  validation macro F1 {e['val_macro_f1']:.3f}")
kept = max(log, key=lambda e: e["val_macro_f1"])["epoch"]
print(f"{source}: kept epoch {kept} of {len(log)} | {time.perf_counter() - t0:.0f} s | parameters trained: {E.count_params(model):,}")
assert log[-1]["train_loss"] < log[0]["train_loss"]
if Q.QUICK and source == "your run":
    # A 3-epoch run checks that the code works; it is not a model to judge, and it can miss the floor on every variety.
    print(f"⚡ Quick mode: {EPOCHS} epochs test your code, not the model. Tasks 3 to 5 use the supplied {EPOCHS_FULL}-epoch run,")
    print("   so the table and the decision below are the full ones. Run without ADAPT_QUICK to judge your own run.")
    model, _ = E.load_classifier(E.ENC_DIR / "desks-full.pt")
    pred_enc, source = D.predict(model, xte), "supplied run"

# %% [markdown]
# 🔍 The validation score chose the epoch. Why not the test score, which you have right here?

# %% [markdown]
# ## 3 · Quality by variety and by phrasing (4')
#
# One table, three rows, the same 294 test requests. Read it by column, not only the first one.

# %%
scores["fine-tuned encoder"] = D.by_variety(test, pred_enc)
cols = ["all", "en", "msa", "gulf", "new phrasing"]
Q.show("Macro F1 on the test set", [("approach", *cols)] + [(name, *[f"{s[c]:.3f}" for c in cols]) for name, s in scores.items()])
m = D.confusion([r["desk"] for r in test], pred_enc)
print("\nfine-tuned encoder, true desk (rows) against predicted desk (columns):")
print("  " + " ".join(f"{d[:6]:>7s}" for d in D.DESKS))
for d, row in zip(D.DESKS, m):
    print(f"  {d[:12]:12s}" + " ".join(f"{n:7d}" for n in row))
json.dump(scores, open(out / "quality.json", "w", encoding="utf-8"), indent=1)

# %% [markdown]
# 👀 **Look at** the Gulf-dialect column and the "new phrasing" column. The labelled set had 40 Gulf requests
# and no request in the new phrasings. Which approach used the 12,000 unlabelled requests, and how?

# %% [markdown]
# ## 4 · Latency and cost per thousand requests (5')
#
# Latency is measured here, on this processor, one request at a time: the way a member's request
# arrives. The prompted model runs on the chamber's accelerator; its latency and capacity are the case's
# planning figures unless a key gave you measured times. Cost per thousand requests is the machine's cost
# per hour divided by the requests it answers in an hour, times 1,000.

# %%
texts = [r["text"] for r in D.shuffled(test)]
enc_one = lambda t: D.predict(model, E.encode(tok, [t]))
enc_many = lambda ts: D.predict(model, E.encode(tok, ts))
timing = {"classical baseline": {**D.latency_ms(lambda t: baseline.predict([t]), texts), "requests_per_second": D.throughput(baseline.predict, texts)},
          "fine-tuned encoder": {**D.latency_ms(enc_one, texts), "requests_per_second": D.throughput(enc_many, texts)}}
live = [p["seconds"] for p in prompted if p["seconds"]]
pp = PLAN["prompted_small_model_on_accelerator"]
if live:
    live.sort()
    timing["prompted small model"] = {"p50_ms": round(1000 * live[len(live) // 2], 1), "p95_ms": round(1000 * live[int(len(live) * 0.95) - 1], 1),
                                      "requests_per_second": pp["requests_per_second"], "note": "measured over the network"}
else:
    timing["prompted small model"] = {"p50_ms": pp["p50_ms"], "p95_ms": pp["p95_ms"], "requests_per_second": pp["requests_per_second"], "note": "planning figure"}
for name, t in timing.items():
    per_hour = PLAN["accelerator_sar_per_hour"] if name == "prompted small model" else PLAN["cpu_server_sar_per_hour"]
    t["sar_per_1000"] = D.sar_per_1000(per_hour, t["requests_per_second"])
Q.show("Latency and cost", [("approach", "p50 ms", "p95 ms", "requests/s", "SAR per 1,000")] +
       [(n, t["p50_ms"], t["p95_ms"], t["requests_per_second"], t["sar_per_1000"]) for n, t in timing.items()])
json.dump(timing, open(out / "timing.json", "w", encoding="utf-8"), indent=1)

# %% [markdown]
# 🔍 Your processor's times differ from your neighbour's. Which of the three numbers per row would change
# the decision if it doubled?

# %% [markdown]
# ## 5 · Choose, and write the decision (4')
#
# The chamber's rule, from the planning figures: every variety must reach a macro F1 of at least 0.85,
# and routing may add at most 150 ms at the 95th percentile. Among the approaches that meet both, the
# cheapest per thousand requests wins.
#
# ✏️ **Exercise** · Complete `choose(scores, timing, floor, budget_ms)`: return the name of the cheapest
# approach whose macro F1 is at least `floor` on **every** variety (`en`, `msa`, `gulf`) and whose p95 is
# within `budget_ms`; return `None` when no approach meets both.

# %%
def choose(scores, timing, floor, budget_ms):
    # BEGIN SOLUTION
    ok = [n for n in scores if min(scores[n][v] for v in D.VARIETIES) >= floor and timing[n]["p95_ms"] <= budget_ms]
    return min(ok, key=lambda n: timing[n]["sar_per_1000"]) if ok else None
    # END SOLUTION


# %%
floor, budget = PLAN["macro_f1_floor_every_variety"], PLAN["latency_budget_p95_ms"]
try:
    chosen = choose(scores, timing, floor, budget)
except NotImplementedError:
    print("↩️  choose is not written yet: using the reference rule")
    ok = [n for n in scores if min(scores[n][v] for v in D.VARIETIES) >= floor and timing[n]["p95_ms"] <= budget]
    chosen = min(ok, key=lambda n: timing[n]["sar_per_1000"]) if ok else None
for n in scores:
    worst = min(scores[n][v] for v in D.VARIETIES)
    print(f"{n:22s} worst variety {worst:.3f} {'meets' if worst >= floor else 'misses'} the floor | "
          f"p95 {timing[n]['p95_ms']} ms {'within' if timing[n]['p95_ms'] <= budget else 'over'} the budget")
print("\nchosen:", chosen)
decision = {"task": "route each request to one of five desks", "chosen": chosen, "floor": floor, "budget_p95_ms": budget,
            "scores": scores, "timing": timing, "labels_used": len(train), "written": datetime.now(timezone.utc).isoformat(timespec="seconds")}
json.dump(decision, open(out / "desk_decision.json", "w", encoding="utf-8"), indent=1)
assert chosen is None or chosen in scores

# %% [markdown]
# ✍️ Write three sentences for the memo in `artifacts/D1_3/desk_decision.md`: what you chose and on which
# numbers; what the other two would have cost or missed; and what would make you revisit the choice (a new
# desk, a new variety, a tighter budget). A decision someone can disagree with names its numbers.

# %% [markdown]
# ## ✱ Stretch · Train the encoder on 50 labels and on 150
#
# Fine-tune the encoder and the baseline on the first 50 and the first 150 training requests (keep the
# validation set as it is) and add the rows to the table. With very few labels the prompted model, which
# needs none, is often the only one that works; with a few hundred, the encoder usually overtakes it. Where
# does that happen for this task?

# %% [markdown]
# ## Checkpoint
#
# 1. The encoder's validation macro F1 peaked at an early epoch and then moved sideways. What do you ship?
# 2. In Gulf dialect, which has only 40 labels, the encoder scores 0.991 and the baseline 0.942. What did
#    the encoder have that the baseline did not?
# 3. A sixth desk opens next month, with no labelled requests yet. Which of the three approaches can route
#    to it on the first day, and what does that cost?
#
# <details><summary>Answers</summary>
#
# 1. The weights of the best validation epoch. Later epochs fit the training requests more closely without
#    doing better on unseen ones.
# 2. Pretraining on 12,000 unlabelled requests, a fifth of them in Gulf dialect. The baseline learns only
#    from the words of the 369 labelled requests. On new phrasings neither gains much: unlabelled text does
#    not replace labels.
# 3. The prompted model: add one line to its description of the desks. It costs its latency and the
#    accelerator's time on every request. The encoder needs labelled requests for the new desk and a new run.
#
# </details>
#
# **Carry forward.** `artifacts/D1_3/quality.json`, `timing.json` and `desk_decision.json`. Lab 4.4's memo
# can cite the routing decision beside the adaptation decision.
