from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np


@dataclass
class CalibrationSummary:
    ece: float
    mce: float
    brier: float
    bin_confidence: np.ndarray
    bin_accuracy: np.ndarray
    bin_count: np.ndarray


def _validate_inputs(confidences: np.ndarray, correctness: np.ndarray) -> None:
    if confidences.ndim != 1 or correctness.ndim != 1:
        raise ValueError("confidences and correctness must be 1D arrays")
    if len(confidences) != len(correctness):
        raise ValueError("confidences and correctness must have equal length")
    if len(confidences) == 0:
        raise ValueError("inputs cannot be empty")
    if np.any(confidences < 0.0) or np.any(confidences > 1.0):
        raise ValueError("confidences must be in [0, 1]")


def compute_reliability_bins(
    confidences: Iterable[float],
    correctness: Iterable[float],
    n_bins: int = 15,
) -> Dict[str, np.ndarray]:
    conf = np.asarray(list(confidences), dtype=np.float64)
    corr = np.asarray(list(correctness), dtype=np.float64)
    _validate_inputs(conf, corr)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(conf, bin_edges[1:-1], right=False)

    bin_confidence = np.zeros(n_bins, dtype=np.float64)
    bin_accuracy = np.zeros(n_bins, dtype=np.float64)
    bin_count = np.zeros(n_bins, dtype=np.int64)

    for idx in range(n_bins):
        mask = bin_indices == idx
        count = int(mask.sum())
        bin_count[idx] = count
        if count == 0:
            continue
        bin_confidence[idx] = conf[mask].mean()
        bin_accuracy[idx] = corr[mask].mean()

    return {
        "bin_edges": bin_edges,
        "bin_confidence": bin_confidence,
        "bin_accuracy": bin_accuracy,
        "bin_count": bin_count,
    }


def compute_ece(confidences: Iterable[float], correctness: Iterable[float], n_bins: int = 15) -> float:
    bins = compute_reliability_bins(confidences, correctness, n_bins=n_bins)
    bin_confidence = bins["bin_confidence"]
    bin_accuracy = bins["bin_accuracy"]
    bin_count = bins["bin_count"]

    total = np.maximum(bin_count.sum(), 1)
    weights = bin_count / total
    return float(np.sum(weights * np.abs(bin_accuracy - bin_confidence)))


def compute_mce(confidences: Iterable[float], correctness: Iterable[float], n_bins: int = 15) -> float:
    bins = compute_reliability_bins(confidences, correctness, n_bins=n_bins)
    return float(np.max(np.abs(bins["bin_accuracy"] - bins["bin_confidence"])))


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    if probs.ndim != 2:
        raise ValueError("probs must be shape [n_samples, n_classes]")
    if labels.ndim != 1:
        raise ValueError("labels must be shape [n_samples]")
    if probs.shape[0] != labels.shape[0]:
        raise ValueError("probs and labels must have matching sample count")

    one_hot = np.zeros_like(probs)
    one_hot[np.arange(labels.shape[0]), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ccd(ece_compressed: float, ece_teacher_fp32: float, eps: float = 1e-8) -> float:
    return float((ece_compressed - ece_teacher_fp32) / max(ece_teacher_fp32, eps))


def compute_token_level_calibration_from_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    ignore_index: int = -100,
    n_bins: int = 15,
) -> Dict[str, float]:
    if logits.ndim != 3:
        raise ValueError("logits must be shape [batch, seq_len, num_classes]")
    if labels.ndim != 2:
        raise ValueError("labels must be shape [batch, seq_len]")

    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = probs / probs.sum(axis=-1, keepdims=True)
    preds = probs.argmax(axis=-1)
    conf = probs.max(axis=-1)

    valid_mask = labels != ignore_index
    valid_conf = conf[valid_mask]
    valid_correct = (preds[valid_mask] == labels[valid_mask]).astype(np.float64)

    return {
        "ece": compute_ece(valid_conf, valid_correct, n_bins=n_bins),
        "mce": compute_mce(valid_conf, valid_correct, n_bins=n_bins),
        "n_tokens": int(valid_mask.sum()),
    }


def compute_sequence_level_calibration(
    confidences: Iterable[float],
    qualities: Iterable[float],
    n_bins: int = 15,
) -> Dict[str, float]:
    conf = np.asarray(list(confidences), dtype=np.float64)
    qual = np.asarray(list(qualities), dtype=np.float64)

    if conf.ndim != 1 or qual.ndim != 1:
        raise ValueError("confidences and qualities must be 1D")
    if conf.shape[0] != qual.shape[0]:
        raise ValueError("confidences and qualities must have equal length")
    if conf.shape[0] == 0:
        raise ValueError("inputs cannot be empty")

    # Quality is a soft correctness proxy in [0, 1] for generative tasks.
    qual = np.clip(qual, 0.0, 1.0)
    bins = compute_reliability_bins(conf, qual, n_bins=n_bins)
    total = np.maximum(bins["bin_count"].sum(), 1)
    weights = bins["bin_count"] / total
    ece = float(np.sum(weights * np.abs(bins["bin_accuracy"] - bins["bin_confidence"])))
    mce = float(np.max(np.abs(bins["bin_accuracy"] - bins["bin_confidence"])))
    return {"ece": ece, "mce": mce}


def summarize_calibration(
    confidences: Iterable[float],
    correctness: Iterable[float],
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> CalibrationSummary:
    bins = compute_reliability_bins(confidences, correctness, n_bins=n_bins)
    return CalibrationSummary(
        ece=compute_ece(confidences, correctness, n_bins=n_bins),
        mce=compute_mce(confidences, correctness, n_bins=n_bins),
        brier=compute_brier(probs, labels),
        bin_confidence=bins["bin_confidence"],
        bin_accuracy=bins["bin_accuracy"],
        bin_count=bins["bin_count"],
    )
