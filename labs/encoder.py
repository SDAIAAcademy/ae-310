"""The course's small encoder, for Lab 1.3: a bidirectional transformer that read the chamber's archive.

It has the parts of a published encoder (token and position embeddings, multi-head attention in which
every token sees every other token, a feed-forward block, layer norm, residual connections) at a size
that fine-tunes on a laptop processor in about a minute. `_tools/pretrain_encoder.py` trained its
tokeniser and its weights by masked-token prediction on 12,000 unlabelled requests of earlier years,
in English, Modern Standard Arabic and Gulf dialect, without a single label. The files are in
`models/course-enc-tiny/`. It is a teaching model, not for use outside the course.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ENC_DIR = Path(__file__).resolve().parent / "models" / "course-enc-tiny"
SPECIALS = ["[PAD]", "[UNK]", "[MASK]"]


@dataclass
class Config:
    vocab: int = 2000
    d: int = 64
    heads: int = 4
    layers: int = 2
    ff: int = 256
    max_len: int = 96
    dropout: float = 0.1


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.h, self.dk = cfg.heads, cfg.d // cfg.heads
        self.q, self.k, self.v, self.o = (nn.Linear(cfg.d, cfg.d) for _ in range(4))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, pad_mask):
        b, t, _ = x.shape
        split = lambda y: y.view(b, t, self.h, self.dk).transpose(1, 2)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)
        scores = scores.masked_fill(~pad_mask[:, None, None, :], float("-inf"))  # no token attends to padding
        y = (self.drop(scores.softmax(-1)) @ v).transpose(1, 2).reshape(b, t, -1)
        return self.o(y)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d), nn.LayerNorm(cfg.d)
        self.attn = Attention(cfg)
        self.ff = nn.Sequential(nn.Linear(cfg.d, cfg.ff), nn.GELU(), nn.Linear(cfg.ff, cfg.d))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, pad_mask):
        x = x + self.drop(self.attn(self.ln1(x), pad_mask))
        return x + self.drop(self.ff(self.ln2(x)))


class Encoder(nn.Module):
    """Token ids (batch, tokens) in, one hidden state per token (batch, tokens, d) out."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d, padding_idx=0)
        self.pos = nn.Embedding(cfg.max_len, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.ln = nn.LayerNorm(cfg.d)
        for emb in (self.tok, self.pos):  # small embeddings: the tied output scores start near uniform
            nn.init.normal_(emb.weight, std=0.02)

    def forward(self, ids, pad_mask=None):
        if pad_mask is None:
            pad_mask = ids != 0
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for blk in self.blocks:
            x = blk(x, pad_mask)
        return self.ln(x)

    def mlm_logits(self, hidden):
        return hidden @ self.tok.weight.T  # tied with the input embeddings, as in pretraining


class Classifier(nn.Module):
    """The encoder with a classification head on the mean of its real tokens: the reference for Lab 1.3."""

    def __init__(self, encoder: Encoder, n_labels: int):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(encoder.cfg.d, n_labels)

    def forward(self, ids):
        mask = ids != 0
        h = self.encoder(ids, mask)
        pooled = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.head(self.drop(pooled))


def load_tokenizer(folder: Path = ENC_DIR):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))


def encode(tok, texts, max_len: int = 96) -> torch.Tensor:
    """Token ids, cut at max_len and padded with 0 to the longest text of the batch."""
    rows = [tok.encode(t).ids[:max_len] for t in texts]
    width = max(1, max(len(r) for r in rows))
    return torch.tensor([r + [0] * (width - len(r)) for r in rows], dtype=torch.long)


def mask_tokens(ids: torch.Tensor, mask_id: int, p: float = 0.15) -> torch.Tensor:
    """A copy of the batch with a share p of its real tokens replaced by [MASK]: augmentation when labels are few."""
    out = ids.clone()
    out[(torch.rand(ids.shape) < p) & (ids != 0)] = mask_id
    return out


def save(model: nn.Module, path: Path, **extra) -> None:
    cfg = model.cfg if hasattr(model, "cfg") else model.encoder.cfg
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "state": model.state_dict(), **extra}, path)


def load(path: Path = ENC_DIR / "encoder.pt") -> Encoder:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = Encoder(Config(**blob["config"]))
    model.load_state_dict(blob["state"])
    return model.eval()


def load_classifier(path: Path) -> tuple[Classifier, list[str]]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    labels = blob["labels"].split(",")
    model = Classifier(Encoder(Config(**blob["config"])), len(labels))
    model.load_state_dict(blob["state"])
    return model.eval(), labels


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def train_epoch(model, opt, x, y, batch: int = 32) -> float:
    """One pass over the shuffled data with cross-entropy; the mean loss. The reference for the lab's exercise."""
    model.train()
    perm, total = torch.randperm(len(x)), 0.0
    for s in range(0, len(x), batch):
        idx = perm[s:s + batch]
        loss = F.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    return total / len(x)
