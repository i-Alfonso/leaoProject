"""Estimación de la probabilidad de pertenecer a la clase minoritaria y entropía local.

Corresponde a la Ec. (1) del artículo original. Las probabilidades se estiman *fuera de
muestra* (out-of-bag o validación cruzada interna): si se estimaran sobre los mismos datos
con los que se entrena el modelo, los árboles del Bagging memorizarían los datos y casi
todas las probabilidades serían 0 o 1, con lo que la entropía sería casi nula en todos
los puntos.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier

ProbMethod = Literal["bagging", "knn", "logistic", "naive_bayes"]


def binary_entropy(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Entropía binaria (en nats) de la probabilidad ``p``.

    Se usa la definición estándar, con signo negativo, ``-[q log q + (1-q) log(1-q)]``.
    La Ec. (1) del artículo omite el signo, lo que se considera una errata. ``p`` se
    recorta a ``[eps, 1 - eps]`` para evitar ``log(0)``.

    Parameters
    ----------
    p : array de forma (n,)
        Probabilidad de pertenecer a la clase minoritaria.
    eps : float
        Constante pequeña para estabilidad numérica.

    Returns
    -------
    array de forma (n,) con valores en ``[0, ln 2]``.
    """
    q = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return -(q * np.log(q) + (1.0 - q) * np.log(1.0 - q))


def estimate_minority_probability(
    X: np.ndarray,
    y: np.ndarray,
    minority_label: object,
    method: ProbMethod = "bagging",
    random_state: int | np.random.Generator | None = None,
    n_estimators: int = 50,
    n_neighbors: int = 5,
    cv_folds: int = 5,
) -> np.ndarray:
    """Estima, fuera de muestra, la probabilidad de que cada instancia sea minoritaria.

    Parameters
    ----------
    X : array de forma (n, d)
    y : array de forma (n,)
    minority_label : etiqueta de la clase minoritaria.
    method : {"bagging", "knn", "logistic", "naive_bayes"}
        - ``bagging``: predicciones out-of-bag de un Bagging de árboles (opción del artículo).
        - ``knn``: proporción de minoritarios entre los vecinos, excluyendo al propio punto.
        - ``logistic`` / ``naive_bayes``: validación cruzada estratificada interna.
    random_state : semilla o generador.
    n_estimators : número de árboles del Bagging.
    n_neighbors : vecinos para ``knn``.
    cv_folds : particiones para ``logistic`` y ``naive_bayes``.

    Returns
    -------
    array de forma (n,) con probabilidades en ``[0, 1]``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    is_minority = y == minority_label
    seed = _as_int_seed(random_state)

    if method == "bagging":
        model = BaggingClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=n_estimators,
            oob_score=True,
            random_state=seed,
        )
        with warnings.catch_warnings():
            # Aviso esperado cuando algún punto nunca queda fuera de la bolsa.
            warnings.simplefilter("ignore", UserWarning)
            model.fit(X, is_minority)
        positive_col = int(np.flatnonzero(model.classes_ == True)[0])  # noqa: E712
        proba = model.oob_decision_function_[:, positive_col]
        missing = np.isnan(proba)
        if missing.any():
            proba[missing] = model.predict_proba(X[missing])[:, positive_col]
        return proba

    if method == "knn":
        k = min(n_neighbors, len(X) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
        _, idx = nn.kneighbors(X)
        return is_minority[idx[:, 1:]].mean(axis=1)

    if method in ("logistic", "naive_bayes"):
        estimator = LogisticRegression(max_iter=1000) if method == "logistic" else GaussianNB()
        n_splits = max(2, min(cv_folds, int(is_minority.sum()), int((~is_minority).sum())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        proba = cross_val_predict(estimator, X, is_minority, cv=cv, method="predict_proba")
        return proba[:, 1]

    raise ValueError(f"Método de probabilidad desconocido: {method!r}")


def _as_int_seed(random_state: int | np.random.Generator | None) -> int | None:
    """Convierte un generador de numpy en una semilla entera para scikit-learn."""
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**31 - 1))
    return random_state
