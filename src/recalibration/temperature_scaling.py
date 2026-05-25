from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


@dataclass
class TemperatureScalingResult:
    temperature: float
    nll_before: float
    nll_after: float


class TemperatureScaler:
    def __init__(self, init_temperature: float = 1.0) -> None:
        self.temperature = float(init_temperature)

    @staticmethod
    def _nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
        scaled = logits / temperature
        log_probs = scaled - logsumexp(scaled, axis=1, keepdims=True)
        nll = -log_probs[np.arange(labels.shape[0]), labels].mean()
        return float(nll)

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> TemperatureScalingResult:
        if logits.ndim != 2:
            raise ValueError("logits must have shape [n_samples, n_classes]")
        if labels.ndim != 1:
            raise ValueError("labels must have shape [n_samples]")

        nll_before = self._nll(logits, labels, temperature=1.0)

        def objective(t_arr: np.ndarray) -> float:
            t = max(float(t_arr[0]), 1e-4)
            return self._nll(logits, labels, temperature=t)

        result = minimize(
            objective,
            x0=np.array([self.temperature], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(1e-4, 100.0)],
        )
        self.temperature = max(float(result.x[0]), 1e-4)

        nll_after = self._nll(logits, labels, temperature=self.temperature)
        return TemperatureScalingResult(
            temperature=self.temperature,
            nll_before=nll_before,
            nll_after=nll_after,
        )

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return logits / self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        scaled = self.transform(logits)
        log_probs = scaled - logsumexp(scaled, axis=1, keepdims=True)
        return np.exp(log_probs)
