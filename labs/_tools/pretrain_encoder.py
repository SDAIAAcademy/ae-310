"""Train the course encoder of Lab 1.3, models/course-enc-tiny, and the supplied fine-tuned copy (run once; committed).

    cd labs
    uv run python _tools/pretrain_encoder.py            # tokeniser, pretraining, fine-tuning
    uv run python _tools/pretrain_encoder.py finetune   # the fine-tuning only

Writes into models/course-enc-tiny/:
    tokenizer.json   a byte-pair tokeniser with 3,000 entries, trained on the unlabelled archive
    encoder.pt       the encoder, pretrained by masked-token prediction on the same archive
    desks-full.pt    the encoder fine-tuned for desk routing, every weight trained (Lab 1.3's safety net)
and data/reference/d1_3_encoder.json, the log and test predictions of that fine-tuning run.

The archive is 12,000 synthetic requests of earlier years in English, Modern Standard Arabic and Gulf
dialect (`_tools/make_desks.py` makes it; it is not shipped). It never holds a labelled or a test text.
Fine-tuning reads the 369 labelled training requests and picks the epoch on the validation set; the test
set is read once, at the end. Seed 313. About ten minutes on a laptop processor.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))
sys.path.insert(0, str(LABS / "_tools"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers  # noqa: E402

import desks as D  # noqa: E402
import encoder as E  # noqa: E402
import make_desks as M  # noqa: E402

SEED = 313
torch.set_num_threads(4)


def train_tokenizer(texts: list[str]) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation(),
                                                 pre_tokenizers.Digits(individual_digits=True)])
    tok.decoder = decoders.BPEDecoder()
    trainer = trainers.BpeTrainer(vocab_size=2000, special_tokens=E.SPECIALS, min_frequency=2, show_progress=False)
    tok.train_from_iterator(texts, trainer)
    return tok


def pretrain(texts: list[str], tok, epochs: int = 3, batch: int = 64) -> E.Encoder:
    torch.manual_seed(SEED)
    model = E.Encoder(E.Config(vocab=tok.get_vocab_size()))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    ids = E.encode(tok, texts)
    mask_id = tok.token_to_id("[MASK]")
    t0 = time.perf_counter()
    for ep in range(epochs):
        perm, total = torch.randperm(len(ids)), 0.0
        model.train()
        for s in range(0, len(ids), batch):
            rows = ids[perm[s:s + batch]]
            rows = rows[:, : max(1, int((rows != 0).sum(1).max()))]
            pick = (rows != 0) & (torch.rand(rows.shape) < 0.15)
            x = rows.clone()
            x[pick] = mask_id
            # the vocabulary scores are computed only where a token was hidden: the same loss, a fraction of the work
            logits = model.mlm_logits(model(x)[pick])
            loss = F.cross_entropy(logits, rows[pick])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(rows)
            if (s // batch + 1) % 50 == 0:
                print(f"    step {s // batch + 1}: masked-token loss {loss.item():.3f} ({time.perf_counter() - t0:.0f} s)", flush=True)
        print(f"  pretraining epoch {ep + 1}: masked-token loss {total / len(ids):.3f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return model.eval()


def finetune(epochs: int = 12) -> dict:
    tok = E.load_tokenizer()
    mask_id = tok.token_to_id("[MASK]")
    train, val, test = D.load("train"), D.load("val"), D.load("test")
    (xtr, ytr), (xva, yva), (xte, _) = D.tensors(tok, train), D.tensors(tok, val), D.tensors(tok, test)
    torch.manual_seed(SEED)
    model = E.Classifier(E.load(), len(D.DESKS))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    log, best, best_state, t0 = [], -1.0, None, time.perf_counter()
    for ep in range(epochs):
        loss = E.train_epoch(model, opt, E.mask_tokens(xtr, mask_id), ytr)
        f1 = D.macro_f1([r["desk"] for r in val], D.predict(model, xva))
        log.append({"epoch": ep + 1, "train_loss": round(loss, 4), "val_macro_f1": round(f1, 4), "elapsed_s": round(time.perf_counter() - t0, 1)})
        if f1 > best:
            best, best_state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    pred = D.predict(model, xte)
    E.save(model, E.ENC_DIR / "desks-full.pt", labels=",".join(D.DESKS))
    table = D.by_variety(test, pred)
    print(f"  fine-tuning: best validation macro F1 {best:.3f} at epoch {max(log, key=lambda e: e['val_macro_f1'])['epoch']}")
    print("  test:", json.dumps(table))
    return {"method": "full fine-tuning of the course encoder with a classification head", "epochs": epochs, "lr": 1e-3, "batch": 32,
            "token_masking": 0.15, "trainable_params": E.count_params(model), "kept_epoch": max(log, key=lambda e: e["val_macro_f1"])["epoch"],
            "log": log, "test": table, "predictions": dict(zip([r["id"] for r in test], pred))}


def main() -> None:
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    E.ENC_DIR.mkdir(parents=True, exist_ok=True)
    if only == "all":
        texts = M.build()["archive"]
        tok = train_tokenizer(texts)
        tok.save(str(E.ENC_DIR / "tokenizer.json"))
        print(f"tokeniser: {tok.get_vocab_size()} entries from {len(texts)} requests", flush=True)
        enc = pretrain(texts, tok)
        E.save(enc, E.ENC_DIR / "encoder.pt")
        print(f"encoder parameters: {E.count_params(enc):,}")
    run = finetune()
    D.write_json(D.REFERENCE / "d1_3_encoder.json", run)


if __name__ == "__main__":
    main()
