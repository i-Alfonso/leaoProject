"""Métricas de desempeño para clasificación binaria desbalanceada.

La clase minoritaria se trata como positiva en todas las métricas.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_auc_score


def geometric_mean(y_true: np.ndarray, y_pred: np.ndarray, positive_label: object = 1) -> float:
    """G-mean: raíz del producto de la sensibilidad (TPR) y la especificidad (TNR)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    is_pos = y_true == positive_label
    tpr = float(np.mean(y_pred[is_pos] == positive_label)) if is_pos.any() else 0.0
    tnr = float(np.mean(y_pred[~is_pos] != positive_label)) if (~is_pos).any() else 0.0
    return float(np.sqrt(tpr * tnr))


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    positive_label: object = 1,
) -> dict[str, float]:
    """Calcula AUC, G-mean, F-measure, sensibilidad y especificidad.

    Parameters
    ----------
    y_true : etiquetas reales.
    y_pred : etiquetas predichas.
    scores : puntaje continuo de la clase positiva (``predict_proba`` o ``decision_function``).
    positive_label : etiqueta de la clase minoritaria.
    """
    y_true = np.asarray(y_true)
    is_pos = (y_true == positive_label).astype(int)
    return {
        "auc": float(roc_auc_score(is_pos, scores)),
        "gmean": geometric_mean(y_true, y_pred, positive_label),
        "fmeasure": float(f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "specificity": float(np.mean(np.asarray(y_pred)[is_pos == 0] != positive_label)),
    }


def positive_scores(model: object, X: np.ndarray, positive_label: object = 1) -> np.ndarray:
    """Puntaje continuo de la clase positiva para cualquier clasificador de scikit-learn."""
    classes = list(model.classes_)  # type: ignore[attr-defined]
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, classes.index(positive_label)]  # type: ignore[attr-defined]
        except AttributeError:
            pass  # SVC sin probability=True expone predict_proba pero falla al usarlo.
    decision = model.decision_function(X)  # type: ignore[attr-defined]
    return decision if classes.index(positive_label) == 1 else -decision
