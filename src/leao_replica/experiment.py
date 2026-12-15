"""Infraestructura común de los experimentos con validación cruzada.

Protocolo por partición (ver ``Plan/plan_proyecto.md``, sección 7):

1. Estandarización ajustada solo con entrenamiento.
2. Sobremuestreo solo de entrenamiento.
3. Métricas de ubicación de los sintéticos contra el entrenamiento original.
4. Entrenamiento de cada clasificador y evaluación en prueba.

Las semillas dependen solo de la repetición y la partición, así que cualquier método
evaluado con estas funciones ve exactamente las mismas particiones y semillas.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from leao_replica.config import RANDOM_SEED
from leao_replica.evaluation import classification_metrics, positive_scores
from leao_replica.leao import LEAO, STOP_EQUILIBRIUM, STOP_MAX_ITERS, STOP_RANDOM
from leao_replica.placement import placement_summary
from leao_replica.probability import binary_entropy, estimate_minority_probability
from leao_replica.stats import average_ranks, friedman_test, holm_vs_control

MINORITY = 1
CLASSIFIERS: tuple[str, ...] = ("SVM", "RF")
METRICS: tuple[str, ...] = ("auc", "gmean", "fmeasure")

#: Recibe una semilla y devuelve un muestreador con ``fit_resample`` (o ``None``).
SamplerFactory = Callable[[int], Any]


@dataclass
class ExperimentResults:
    """Resultados por partición de un experimento."""

    performance: pd.DataFrame
    placement: pd.DataFrame
    optimization: pd.DataFrame


# ------------------------------------------------------------------------- piezas
def make_classifier(name: str, seed: int) -> Any:
    """Clasificadores con parámetros por defecto de scikit-learn, como en el artículo."""
    if name == "SVM":
        return SVC()
    if name == "RF":
        return RandomForestClassifier(random_state=seed)
    raise ValueError(f"Clasificador desconocido: {name!r}")


def fold_seed(repeat: int, fold: int) -> int:
    """Semilla de una partición; idéntica para todos los métodos."""
    return RANDOM_SEED + 1000 * repeat + fold


def iter_folds(
    y: np.ndarray, n_repeats: int, n_folds: int
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Particiones estratificadas repetidas: (repetición, partición, train, test)."""
    for repeat in range(n_repeats):
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED + repeat)
        for fold, (train_idx, test_idx) in enumerate(cv.split(np.zeros(len(y)), y)):
            yield repeat, fold, train_idx, test_idx


def leao_optimization_stats(sampler: LEAO, X_train: np.ndarray) -> dict[str, float]:
    """Cómo terminó la optimización de cada sintético de LEAO."""
    reasons = sampler.stop_reasons_
    displacement = np.linalg.norm(
        sampler.synthetic_samples_ - X_train[sampler.seed_indices_], axis=1
    )
    return {
        "n_synthetic": float(len(reasons)),
        "equilibrium": float(np.mean(reasons == STOP_EQUILIBRIUM)),
        "random_stop": float(np.mean(reasons == STOP_RANDOM)),
        "max_iters": float(np.mean(reasons == STOP_MAX_ITERS)),
        "no_step": float(np.mean(sampler.n_steps_taken_ == 0)),
        "mean_steps": float(sampler.n_steps_taken_.mean()),
        "mean_displacement": float(displacement.mean()),
    }


def run_fold(
    dataset: str,
    X: np.ndarray,
    y: np.ndarray,
    repeat: int,
    fold: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    samplers: dict[str, SamplerFactory],
    classifiers: tuple[str, ...] = CLASSIFIERS,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Evalúa todos los muestreadores y clasificadores sobre una partición."""
    seed = fold_seed(repeat, fold)
    ids = {"dataset": dataset, "repeat": repeat, "fold": fold}

    scaler = StandardScaler().fit(X[train_idx])
    X_train, X_test = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])
    y_train, y_test = y[train_idx], y[test_idx]

    # Entropía de referencia común a todos los métodos para las métricas de ubicación.
    entropy_ref = binary_entropy(
        estimate_minority_probability(X_train, y_train, MINORITY, random_state=seed)
    )

    perf_rows: list[dict] = []
    placement_rows: list[dict] = []
    optim_rows: list[dict] = []

    for method, factory in samplers.items():
        sampler = factory(seed)
        start = time.perf_counter()
        if sampler is None:
            X_res, y_res = X_train, y_train
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                X_res, y_res = sampler.fit_resample(X_train, y_train)
        elapsed = time.perf_counter() - start

        if sampler is not None:
            X_syn = X_res[len(X_train) :]
            summary = placement_summary(X_train, y_train, X_syn, entropy_ref, MINORITY)
            placement_rows.append({**ids, "method": method, "time_s": elapsed, **summary})
        if isinstance(sampler, LEAO):
            optim_rows.append(
                {**ids, "method": method, **leao_optimization_stats(sampler, X_train)}
            )

        for clf_name in classifiers:
            model = make_classifier(clf_name, seed).fit(X_res, y_res)
            metrics = classification_metrics(
                y_test, model.predict(X_test), positive_scores(model, X_test, MINORITY), MINORITY
            )
            perf_rows.append({**ids, "method": method, "classifier": clf_name, **metrics})

    return perf_rows, placement_rows, optim_rows


def run_experiment(
    data: dict[str, tuple[np.ndarray, np.ndarray]],
    samplers: dict[str, SamplerFactory],
    n_repeats: int = 3,
    n_folds: int = 5,
    classifiers: tuple[str, ...] = CLASSIFIERS,
    n_jobs: int = -1,
) -> ExperimentResults:
    """Ejecuta el protocolo completo en paralelo sobre todas las particiones."""
    tasks = [
        delayed(run_fold)(name, X, y, r, f, tr, te, samplers, classifiers)
        for name, (X, y) in data.items()
        for r, f, tr, te in iter_folds(y, n_repeats, n_folds)
    ]
    outputs = Parallel(n_jobs=n_jobs)(tasks)
    return ExperimentResults(
        performance=pd.DataFrame([row for out in outputs for row in out[0]]),
        placement=pd.DataFrame([row for out in outputs for row in out[1]]),
        optimization=pd.DataFrame([row for out in outputs for row in out[2]]),
    )


# ------------------------------------------------------------------------- resúmenes
def summarize_performance(perf: pd.DataFrame, metrics: tuple[str, ...] = METRICS) -> pd.DataFrame:
    """Media y desviación por dataset, clasificador y método."""
    summary = perf.groupby(["dataset", "classifier", "method"])[list(metrics)].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    return summary.reset_index()


def win_tie_loss(scores: pd.DataFrame, control: str, tol: float = 1e-4) -> pd.Series:
    """Victorias/empates/derrotas del control frente a cada método, por dataset."""
    out = {}
    for method in scores.columns.drop(control):
        diff = scores[control] - scores[method]
        out[method] = f"{(diff > tol).sum()}/{(diff.abs() <= tol).sum()}/{(diff < -tol).sum()}"
    return pd.Series(out, name="W/T/L")


def rankings_tables(
    perf: pd.DataFrame,
    methods: tuple[str, ...],
    control: str,
    classifiers: tuple[str, ...] = CLASSIFIERS,
    metrics: tuple[str, ...] = METRICS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ranking promedio, Holm contra el control, W/T/L y Friedman (como la Tabla 2)."""
    rank_rows, friedman_rows = [], []
    means = perf.groupby(["classifier", "dataset", "method"])[list(metrics)].mean()
    for clf in classifiers:
        for metric in metrics:
            scores = means.loc[clf, metric].unstack("method")[list(methods)]
            ranks = average_ranks(scores)
            holm = holm_vs_control(scores, control)
            wtl = win_tie_loss(scores, control)
            for method in methods:
                is_control = method == control
                rank_rows.append(
                    {
                        "classifier": clf,
                        "metric": metric,
                        "method": method,
                        "avg_rank": ranks[method],
                        f"p_holm_vs_{control}": np.nan
                        if is_control
                        else holm.loc[method, "p_holm"],
                        f"W/T/L_{control}": "" if is_control else wtl[method],
                    }
                )
            stat, p = friedman_test(scores)
            friedman_rows.append({"classifier": clf, "metric": metric, "chi2": stat, "p_value": p})
    return pd.DataFrame(rank_rows), pd.DataFrame(friedman_rows)
