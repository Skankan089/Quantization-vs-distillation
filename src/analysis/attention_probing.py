from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def attention_entropy(attention_probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    # attention_probs shape: [batch, heads, seq_len, seq_len]
    p = attention_probs.clamp(min=eps)
    entropy = -(p * p.log()).sum(dim=-1)
    return entropy.mean(dim=(-1, -2))


def compute_attention_entropy_for_texts(
    model_name_or_path: str,
    texts_a: List[str],
    texts_b: List[str] | None = None,
    max_length: int = 256,
    batch_size: int = 8,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    model = AutoModel.from_pretrained(model_name_or_path, output_attentions=True).to(device)
    model.eval()

    per_example_entropy: List[float] = []

    with torch.no_grad():
        for i in range(0, len(texts_a), batch_size):
            batch_a = texts_a[i : i + batch_size]
            batch_b = texts_b[i : i + batch_size] if texts_b is not None else None

            encoded = tokenizer(
                batch_a,
                batch_b,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)

            outputs = model(**encoded)
            layer_entropies = []
            for layer_attention in outputs.attentions:
                layer_entropies.append(attention_entropy(layer_attention).detach().cpu().numpy())

            stacked = np.stack(layer_entropies, axis=1)  # [batch, layers]
            per_example_entropy.extend(stacked.mean(axis=1).tolist())

    values = np.asarray(per_example_entropy, dtype=np.float64)
    return {
        "entropy_mean": float(values.mean()),
        "entropy_std": float(values.std()),
        "n_examples": int(values.shape[0]),
    }
