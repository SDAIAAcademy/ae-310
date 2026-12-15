"""Helpers of Lab 1.3: route each request to one of the registry's five desks, three ways.

The three ways: a classical baseline (a bag of words and character n-grams with a linear classifier),
a prompted small model (asked to name the desk), and the course encoder fine-tuned with a
classification head (encoder.py). This module holds the data, the scores, the baseline, the prompted
model and the timing; the lab writes the encoder's head and training loop.

Without a key a scripted stand-in answers in place of the prompted model, at error rates written
below, so every cell runs and the counts are stable. Its numbers say nothing about a real model.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import assistant as Q

DESKS = ["membership", "renewals", "records", "certificates", "other"]
VARIETIES = ["en", "msa", "gulf"]
DATA = Q.DATA / "desks"
REFERENCE = Q.REFERENCE

SYSTEM = ("You route requests sent to the registry of a chamber of commerce. Choose one desk: "
          "membership (a company asks to join), renewals (a member extends its membership), "
          "records (a member changes its city or its activity), certificates (a membership certificate or a certificate of origin), "
          "other (anything the registry does not handle). Requests may be in English or Arabic. "
          "Answer with the desk name in English, one word.")


def load(part: str) -> list[dict]:
    """train, val or test: rows with id, lang, variety, text, desk (and phrasing in test)."""
    return Q.read_jsonl(DATA / f"{part}.jsonl")


def planning() -> dict:
    return Q.read_json(DATA / "planning.json")


def write_json(path: Path, obj) -> None:
    Q.write_json(path, obj)


# ---------------------------------------------------------------- scores

def f1_by_desk(y_true: list[str], y_pred: list[str]) -> dict:
    out = {}
    for d in DESKS:
        tp = sum(t == d and p == d for t, p in zip(y_true, y_pred))
        fp = sum(t != d and p == d for t, p in zip(y_true, y_pred))
        fn = sum(t == d and p != d for t, p in zip(y_true, y_pred))
        if tp + fp + fn:
            out[d] = 2 * tp / (2 * tp + fp + fn)
    return out


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """The mean of the F1 of every desk that occurs in the truth or the predictions: each desk one vote."""
    scores = f1_by_desk(y_true, y_pred)
    return sum(scores.values()) / max(len(scores), 1)


def by_variety(rows: list[dict], pred: list[str]) -> dict:
    """Macro F1 overall, for each variety, and on the requests written in new phrasings (test only)."""
    out = {"all": round(macro_f1([r["desk"] for r in rows], pred), 3)}
    for v in VARIETIES:
        idx = [i for i, r in enumerate(rows) if r["variety"] == v]
        out[v] = round(macro_f1([rows[i]["desk"] for i in idx], [pred[i] for i in idx]), 3)
    idx = [i for i, r in enumerate(rows) if r.get("phrasing") == "new"]
    if idx:
        out["new phrasing"] = round(macro_f1([rows[i]["desk"] for i in idx], [pred[i] for i in idx]), 3)
    return out


def confusion(y_true: list[str], y_pred: list[str]) -> list[list[int]]:
    """Rows: true desk; columns: predicted desk, in the order of DESKS (a prediction outside the list is dropped)."""
    m = [[0] * len(DESKS) for _ in DESKS]
    for t, p in zip(y_true, y_pred):
        if p in DESKS:
            m[DESKS.index(t)][DESKS.index(p)] += 1
    return m


# ---------------------------------------------------------------- the encoder's tensors

def tensors(tok, rows: list[dict]):
    import encoder as E
    return E.encode(tok, [r["text"] for r in rows]), torch.tensor([DESKS.index(r["desk"]) for r in rows])


def predict(model, x, batch: int = 128) -> list[str]:
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(x), batch):
            out += [DESKS[i] for i in model(x[s:s + batch]).argmax(-1).tolist()]
    return out


# ---------------------------------------------------------------- the classical baseline

_AR_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ـ": None})
_DIACRITICS = re.compile(r"[ً-ْ]")
N_FEATURES = 2 ** 14


def _bucket(s: str) -> int:
    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:4], "little") % N_FEATURES


def featurise(texts: list[str]) -> torch.Tensor:
    """Word unigrams and character 3-grams, with Arabic letter variants folded, hashed into 16,384 columns,
    counted with log(1 + n) and scaled to unit length."""
    counts = np.zeros((len(texts), N_FEATURES), dtype=np.float32)
    for i, t in enumerate(texts):
        t = _DIACRITICS.sub("", t.lower().translate(_AR_NORM))
        words = re.findall(r"[^\W\d_]+", t)
        grams = words + [f"#{w[j:j + 3]}" for w in words for j in range(max(1, len(w) - 2))]
        np.add.at(counts[i], [_bucket(g) for g in grams], 1.0)
    rows = torch.log1p(torch.from_numpy(counts))
    return rows / rows.norm(dim=1, keepdim=True).clamp(min=1e-9)


class Baseline:
    """A bag of words and character n-grams with a linear classifier (multinomial logistic regression)."""

    def __init__(self, epochs: int = 300, lr: float = 0.05, weight_decay: float = 1e-4):
        self.epochs, self.lr, self.wd = epochs, lr, weight_decay

    def fit(self, rows: list[dict]) -> "Baseline":
        torch.manual_seed(313)
        x, y = featurise([r["text"] for r in rows]).to_sparse(), torch.tensor([DESKS.index(r["desk"]) for r in rows])
        self.linear = torch.nn.Linear(N_FEATURES, len(DESKS))
        opt = torch.optim.AdamW(self.linear.parameters(), lr=self.lr, weight_decay=self.wd)
        for _ in range(self.epochs):
            loss = F.cross_entropy(self._scores(x) * 10, y)  # unit-length rows: scale the scores up
            opt.zero_grad()
            loss.backward()
            opt.step()
        return self

    def _scores(self, x_sparse):
        # each request uses about a hundred of the 16,384 columns: a sparse product skips the zeros
        return torch.sparse.mm(x_sparse, self.linear.weight.T) + self.linear.bias

    def predict(self, texts: list[str]) -> list[str]:
        with torch.no_grad():
            return [DESKS[i] for i in self._scores(featurise(texts).to_sparse()).argmax(-1).tolist()]


# ---------------------------------------------------------------- the prompted small model

# error rates of the stand-in, by variety; a new phrasing adds one point
STANDIN_ERRORS = {"en": 0.05, "msa": 0.07, "gulf": 0.12}
STANDIN_CONFUSES = {"membership": "records", "renewals": "certificates", "records": "membership",
                    "certificates": "renewals", "other": "records"}
_STANDIN: dict | None = None


def _u(text: str, what: str) -> float:
    return int.from_bytes(hashlib.sha256(f"{text}|{what}".encode("utf-8")).digest()[:8], "big") / 2 ** 64


def standin_answer(text: str) -> str:
    """The stand-in's reply for one request: a desk name, sometimes in a sentence, sometimes not a desk at all."""
    global _STANDIN
    if _STANDIN is None:
        _STANDIN = Q.read_json(DATA / "standin.json")
    entry = _STANDIN.get(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16])
    if entry is None:
        return "The scripted stand-in only knows the course's requests. Set a key to ask a hosted model."
    desk, rate = entry["desk"], STANDIN_ERRORS[entry["variety"]] + (0.01 if entry["phrasing"] == "new" else 0.0)
    if _u(text, "wrong") < rate:
        desk = STANDIN_CONFUSES[desk]
    style = _u(text, "style")
    if style < 0.02:
        return "registry desk"  # names no desk: counted as wrong
    if style < 0.08:
        return f"This request goes to the {desk} desk."
    return desk


def parse_desk(answer: str) -> str | None:
    """The first desk named in a reply, or None."""
    low = (answer or "").lower()
    found = [(low.find(d), d) for d in DESKS if d in low]
    return min(found)[1] if found else None


def ask_prompted(rows: list[dict]) -> list[dict]:
    """The prompted small model's desk for every request: {"id", "answer", "desk", "seconds", "source"}."""
    out = []
    for r in rows:
        if Q.using_standin():
            answer, seconds, source = standin_answer(r["text"]), None, "standin"
        else:
            reply = Q.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["text"]}], "small", max_tokens=8)
            answer, seconds, source = reply["text"], (reply["seconds"] or None), reply["source"]
            if source == "standin":  # the provider refused the key on the way
                answer, seconds = standin_answer(r["text"]), None
        out.append({"id": r["id"], "answer": answer, "desk": parse_desk(answer) or "unparsed", "seconds": seconds, "source": source})
    return out


# ---------------------------------------------------------------- timing and cost

def latency_ms(predict_one, texts: list[str], n: int = 200) -> dict:
    """Median and 95th percentile of the time to answer one request at a time, in milliseconds."""
    times = []
    for t in texts[:n]:
        start = time.perf_counter()
        predict_one(t)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {"p50_ms": round(times[len(times) // 2], 2), "p95_ms": round(times[int(len(times) * 0.95) - 1], 2), "n": len(times)}


def throughput(predict_many, texts: list[str], batch: int = 64, rounds: int = 3) -> float:
    """Requests answered per second when they arrive in batches."""
    start, n = time.perf_counter(), 0
    for _ in range(rounds):
        for s in range(0, len(texts), batch):
            predict_many(texts[s:s + batch])
            n += len(texts[s:s + batch])
    return round(n / (time.perf_counter() - start), 1)


def sar_per_1000(sar_per_hour: float, requests_per_second: float) -> float:
    """What a machine costs for every thousand requests it answers at the given rate."""
    return round(sar_per_hour / (requests_per_second * 3600) * 1000, 4)


def shuffled(rows: list[dict], seed: int = 313) -> list[dict]:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
