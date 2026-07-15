from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from src.data_generator import FEATURES

HEADING = "#2160A9"
TEXT = "black"
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#222222"


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def client_distribution(df: pd.DataFrame, path="figures/client_distribution.png"):
    counts = df.groupby(["client_id", "fault_label"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Client Data Distribution", color=HEADING, fontweight="bold")
    ax.set_xlabel("Wind farm client")
    ax.set_ylabel("Number of samples")
    ax.legend(["Normal", "Fault"], title="Label")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, path)


def model_comparison(results_df: pd.DataFrame, path="figures/model_comparison.png"):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(results_df["model"], results_df["f1"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison by F1-Score", color=HEADING, fontweight="bold")
    ax.set_ylabel("F1-score")
    ax.tick_params(axis="x", rotation=15)
    for i, v in enumerate(results_df["f1"]):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, path)


def privacy_utility(noise_rows, path="figures/privacy_utility_tradeoff.png"):
    df = pd.DataFrame(noise_rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["dp_noise_std"], df["f1"], marker="o", label="Model utility (F1)")
    ax.plot(df["dp_noise_std"], df["privacy_index"], marker="o", label="Relative privacy protection")
    ax.set_title("Privacy-Utility Trade-off", color=HEADING, fontweight="bold")
    ax.set_xlabel("Gaussian noise added to model updates")
    ax.set_ylabel("Relative score")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    _save(fig, path)


def feature_importance_from_correlation(df: pd.DataFrame, path="figures/feature_importance.png"):
    vals = []
    for f in FEATURES:
        vals.append((f, abs(np.corrcoef(df[f].values, df["fault_label"].values)[0, 1])))
    imp = pd.DataFrame(vals, columns=["feature", "importance"]).sort_values("importance", ascending=True).tail(8)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp["feature"], imp["importance"])
    ax.set_title("Sensor Importance Proxy", color=HEADING, fontweight="bold")
    ax.set_xlabel("Absolute correlation with fault label")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, path)


def confusion_matrix_plot(cm, path="figures/confusion_matrix.png"):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm)
    ax.set_title("Federated Model Confusion Matrix", color=HEADING, fontweight="bold")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1], ["Normal", "Fault"])
    ax.set_yticks([0, 1], ["Normal", "Fault"])
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, str(val), ha="center", va="center", fontweight="bold", color="white" if val > cm.max()/2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, path)
