"""Dependency-light NumPy forward pass of the fine-tuned BERTimbau classifier (safetensors weights).

Used to extract logits for calibration without a PyTorch runtime; outputs match the HF model
up to float32 rounding (exact GELU, post-LN BERT, attention mask on padding).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.special import erf
from tokenizers import Tokenizer


def _ln(x, g, b, eps=1e-12):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


class NumpyBertClassifier:
    def __init__(self, model_dir: str | Path, weights: str | Path | None = None):
        model_dir = Path(model_dir)
        self.cfg = json.loads((model_dir / "config.json").read_text())
        meta = json.loads((model_dir / "run_metadata.json").read_text())
        self.labels = meta["labels"]
        self.max_length = meta["max_length"]
        self.w = load_file(str(weights or model_dir / "model.safetensors"))
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(self.max_length)
        self.tok.enable_padding(length=self.max_length)

    def _layer(self, h, mask, i):
        w, p = self.w, f"bert.encoder.layer.{i}."
        nh = self.cfg["num_attention_heads"]
        B, L, D = h.shape
        dh = D // nh

        def lin(x, name):
            return x @ w[p + name + ".weight"].T + w[p + name + ".bias"]

        def split(x):
            return x.reshape(B, L, nh, dh).transpose(0, 2, 1, 3)

        q, k, v = (split(lin(h, f"attention.self.{n}")) for n in ("query", "key", "value"))
        att = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh) + mask
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        ctx = (att @ v).transpose(0, 2, 1, 3).reshape(B, L, D)
        h = _ln(h + lin(ctx, "attention.output.dense"), w[p + "attention.output.LayerNorm.weight"], w[p + "attention.output.LayerNorm.bias"])
        ff = lin(_gelu(lin(h, "intermediate.dense")), "output.dense")
        return _ln(h + ff, w[p + "output.LayerNorm.weight"], w[p + "output.LayerNorm.bias"])

    def logits(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = []
        w = self.w
        for s in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[s : s + batch])
            ids = np.array([e.ids for e in enc])
            am = np.array([e.attention_mask for e in enc], dtype=np.float32)
            tt = np.array([e.type_ids for e in enc])
            L = ids.shape[1]
            h = w["bert.embeddings.word_embeddings.weight"][ids] + w["bert.embeddings.position_embeddings.weight"][:L][None] + w["bert.embeddings.token_type_embeddings.weight"][tt]
            h = _ln(h, w["bert.embeddings.LayerNorm.weight"], w["bert.embeddings.LayerNorm.bias"])
            mask = ((1.0 - am) * -1e9)[:, None, None, :]
            for i in range(self.cfg["num_hidden_layers"]):
                h = self._layer(h, mask, i)
            pooled = np.tanh(h[:, 0] @ w["bert.pooler.dense.weight"].T + w["bert.pooler.dense.bias"])
            out.append(pooled @ w["classifier.weight"].T + w["classifier.bias"])
        return np.concatenate(out)
