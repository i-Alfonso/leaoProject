"""Pruebas de la infraestructura de experimentos."""

from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE

from leao_replica.experiment import iter_folds, rankings_tables, run_experiment
from leao_replica.leao import LEAO
from leao_replica.synthetic_data import make_overlap_dataset

SAMPLERS = {
    "Original": lambda seed: None,
    "SMOTE": lambda seed: SMOTE(random_state=seed),
    "LEAO": lambda seed: LEAO(random_state=seed),
}


def _data() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "a": make_overlap_dataset("low", n_majority=150, imbalance_ratio=6, random_state=0),
        "b": make_overlap_dataset("high", n_majority=150, imbalance_ratio=6, random_state=1),
        "c": make_overlap_dataset("medium", n_majority=150, imbalance_ratio=6, random_state=2),
    }


def test_iter_folds_covers_every_sample_once_per_repeat() -> None:
    y = np.array([0] * 40 + [1] * 10)
    folds = list(iter_folds(y, n_repeats=2, n_folds=5))
    assert len(folds) == 10
    for repeat in (0, 1):
        test = np.concatenate([te for r, _, _, te in folds if r == repeat])
        np.testing.assert_array_equal(np.sort(test), np.arange(len(y)))


def test_run_experiment_shapes_and_reproducibility() -> None:
    data = _data()
    res = run_experiment(data, SAMPLERS, n_repeats=1, n_folds=3, n_jobs=1)
    n_folds_total = 3 * 1 * 3  # datasets × repeticiones × particiones
    assert len(res.performance) == n_folds_total * len(SAMPLERS) * 2
    assert len(res.placement) == n_folds_total * 2  # sin "Original"
    assert len(res.optimization) == n_folds_total  # solo LEAO
    assert res.performance[["auc", "gmean", "fmeasure"]].notna().all().all()

    again = run_experiment(data, SAMPLERS, n_repeats=1, n_folds=3, n_jobs=1)
    np.testing.assert_allclose(res.performance["auc"], again.performance["auc"])

    rankings, friedman = rankings_tables(res.performance, tuple(SAMPLERS), "LEAO")
    assert len(friedman) == 6
    assert set(rankings["method"]) == set(SAMPLERS)
