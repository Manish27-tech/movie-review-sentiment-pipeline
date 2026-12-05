"""Global and per-review feature contributions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import clean_text


def _weights(model) -> tuple[np.ndarray, np.ndarray] | None:
    feature_union = model.named_steps["features"]
    classifier = model.named_steps["clf"]
    names = feature_union.get_feature_names_out()
    if hasattr(classifier, "coef_"):
        weights = np.asarray(classifier.coef_).ravel()
    elif hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    else:
        return None
    return names, weights


def top_global_terms(model, top_n: int = 15) -> list[dict]:
    result = _weights(model)
    if result is None:
        return []
    names, weights = result
    order = np.argsort(weights)
    selected = list(order[-top_n:][::-1]) + list(order[:top_n])
    return [
        {
            "term": str(names[index]).replace("word__", "").replace("char__", ""),
            "weight": round(float(weights[index]), 4),
            "direction": "positive" if weights[index] >= 0 else "negative",
        }
        for index in selected
    ]


def top_text_terms(model, text: str, top_n: int = 8) -> list[dict]:
    result = _weights(model)
    if result is None:
        return []
    names, weights = result
    matrix = model.named_steps["features"].transform([clean_text(text)])
    if "scale" in model.named_steps:
        matrix = model.named_steps["scale"].transform(matrix)
    values = matrix.toarray().ravel() if hasattr(matrix, "toarray") else np.asarray(matrix).ravel()
    contributions = values * weights
    order = np.argsort(contributions)
    selected = list(order[-top_n:][::-1]) + list(order[:top_n])
    seen = set()
    output = []
    for index in selected:
        if contributions[index] == 0 or index in seen:
            continue
        seen.add(index)
        output.append(
            {
                "term": str(names[index]).replace("word__", "").replace("char__", ""),
                "weight": round(float(contributions[index]), 4),
            }
        )
    return output[:top_n]


def save_top_features(terms: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(terms).to_csv(output, index=False)
    return output


def save_top_features_plot(terms: list[dict], path: str | Path, top_n: int = 20) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected = terms[:top_n][::-1]
    colors = ["#2f7d76" if item["weight"] >= 0 else "#b2602f" for item in selected]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([item["term"] for item in selected], [item["weight"] for item in selected], color=colors, alpha=0.85)
    ax.axvline(0, color="#6d6257", linewidth=1)
    ax.set_xlabel("Coefficient / log-probability difference")
    ax.set_title("Most influential sentiment terms")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
