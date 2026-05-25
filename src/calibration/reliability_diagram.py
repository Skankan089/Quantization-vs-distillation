from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.calibration.metrics import compute_reliability_bins


def plot_reliability_diagram(
    confidences,
    correctness,
    n_bins: int = 15,
    title: str = "Reliability Diagram",
    output_path: str | None = None,
) -> None:
    bins = compute_reliability_bins(confidences, correctness, n_bins=n_bins)
    bin_confidence = bins["bin_confidence"]
    bin_accuracy = bins["bin_accuracy"]
    bin_count = bins["bin_count"]

    x = np.linspace(0, 1, n_bins, endpoint=False) + (0.5 / n_bins)
    width = 0.8 / n_bins

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 8), gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax1.bar(x, bin_accuracy, width=width, color="#4C72B0", alpha=0.8, label="Accuracy")
    ax1.bar(
        x,
        np.maximum(bin_confidence - bin_accuracy, 0),
        bottom=bin_accuracy,
        width=width,
        color="#DD8452",
        alpha=0.7,
        label="Gap",
    )
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Confidence")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(title)
    ax1.legend(loc="upper left")

    ax2.bar(x, bin_count, width=width, color="#55A868", alpha=0.85)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Count")

    plt.tight_layout()

    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
