"""Pruebas de las métricas de desempeño y de la estadística."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from leao_replica.evaluation import classification_metrics, geometric_mean, positive_scores
from leao_replica.stats import average_ranks, friedman_test, holm_adjust, holm_vs_control


# ---------------------------------------------------------------- métricas
def test_geometric_mean_known_values() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0])
    y_pred = np.array([1, 0, 0, 0, 0, 1])  # TPR = 1/2, TNR = 3/4
    assert geometric_mean(y_true, y_pred) == pytest.approx(np.sqrt(0.5 * 0.75))
    assert geometric_mean(y_true, np.zeros(6)) == 0.0


def test_classification_metrics_perfect_classifier() -> None:
    y = np.array([0, 0, 0, 1, 1])
    m = classification_metrics(y, y, scores=y.astype(float))
    assert m["auc"] == m["gmean"] == m["fmeasure"] == m["recall"] == m["specificity"] == 1.0


@pytest.mark.parametrize("model", [SVC(), LogisticRegression()])
def test_positive_scores_rank_positive_class_higher(model: object) -> None:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (40, 2)), rng.normal(2, 1, (40, 2))])
    y = np.array([0] * 40 + [1] * 40)
    model.fit(X, y)  # type: ignore[attr-defined]
    scores = positive_scores(model, X)
    assert scores[y == 1].mean() > scores[y == 0].mean()


# ---------------------------------------------------------------- estadística
def test_average_ranks_with_ties() -> None:
    scores = pd.DataFrame({"A": [0.9, 0.8], "B": [0.7, 0.8], "C": [0.5, 0.6]})
    ranks = average_ranks(scores)
    assert ranks["A"] == pytest.approx(1.25)
    assert ranks["B"] == pytest.approx(1.75)
    assert ranks["C"] == pytest.approx(3.0)


def test_holm_adjust_known_values() -> None:
    adjusted = holm_adjust(np.array([0.01, 0.04, 0.03]))
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


def test_holm_vs_control_detects_clear_winner() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 0.6, size=(30, 1))
    scores = pd.DataFrame(
        np.hstack([base + 0.3, base, base - 0.01]), columns=["best", "mid", "worst"]
    )
    result = holm_vs_control(scores, control="best")
    assert (result["p_holm"] < 0.05).all()
    _, p = friedman_test(scores)
    assert p < 0.05


def test_holm_vs_control_rejects_unknown_control() -> None:
    with pytest.raises(ValueError):
        holm_vs_control(pd.DataFrame({"A": [1.0], "B": [2.0]}), control="Z")
