"""Pruebas de las métricas de ubicación, los datos sintéticos y el cargador de KEEL."""

from __future__ import annotations

import numpy as np
import pytest

from leao_replica.datasets import parse_keel_dat
from leao_replica.placement import (
    entropy_level,
    instance_types,
    invasion_rate,
    majority_neighbor_counts,
    placement_summary,
)
from leao_replica.synthetic_data import make_overlap_dataset


# ---------------------------------------------------------------- métricas de ubicación
def test_instance_types_follow_napierala_thresholds() -> None:
    types = instance_types(np.array([0, 1, 2, 3, 4, 5]), k=5)
    assert list(types) == ["safe", "safe", "borderline", "borderline", "rare", "outlier"]


def _two_blobs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X_maj = rng.normal(loc=0.0, scale=0.3, size=(50, 2))
    X_min = rng.normal(loc=5.0, scale=0.3, size=(20, 2))
    return np.vstack([X_maj, X_min]), np.array([0] * 50 + [1] * 20)


def test_invasion_detects_points_inside_majority() -> None:
    X, y = _two_blobs()
    inside_majority = np.zeros((10, 2))
    inside_minority = np.full((10, 2), 5.0)
    assert invasion_rate(X, y, inside_majority, minority_label=1) == 1.0
    assert invasion_rate(X, y, inside_minority, minority_label=1) == 0.0


def test_neighbor_counts_exclude_self() -> None:
    X, y = _two_blobs()
    counts = majority_neighbor_counts(X, y, X[y == 1], minority_label=1, exclude_self=True)
    assert np.all(counts == 0)


def test_entropy_levels() -> None:
    ln2 = np.log(2)
    assert list(entropy_level(np.array([0.0, 0.5 * ln2, ln2]))) == ["low", "medium", "high"]


def test_placement_summary_proportions_sum_to_one() -> None:
    X, y = _two_blobs()
    entropy = np.random.default_rng(1).uniform(0, np.log(2), len(y))
    X_syn = np.vstack([np.zeros((5, 2)), np.full((5, 2), 5.0)])
    s = placement_summary(X, y, X_syn, entropy, minority_label=1)
    assert s["invasion"] == pytest.approx(0.5)
    types_total = sum(s[f"type_{t}"] for t in ("safe", "borderline", "rare", "outlier"))
    entropy_total = sum(s[f"source_entropy_{lvl}"] for lvl in ("low", "medium", "high"))
    assert types_total == pytest.approx(1.0)
    assert entropy_total == pytest.approx(1.0)


# ---------------------------------------------------------------- datos sintéticos
@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_synthetic_dataset_shape_and_ratio(level: str) -> None:
    X, y = make_overlap_dataset(level, n_majority=300, imbalance_ratio=10, random_state=0)  # type: ignore[arg-type]
    assert X.shape == (330, 2)
    assert (y == 0).sum() == 300
    assert (y == 1).sum() == 30


def test_higher_level_means_more_overlap() -> None:
    rates = []
    for level in ("low", "medium", "high"):
        X, y = make_overlap_dataset(level, random_state=0)  # type: ignore[arg-type]
        counts = majority_neighbor_counts(X, y, X[y == 1], minority_label=1, exclude_self=True)
        rates.append(counts.mean())
    assert rates[0] < rates[1] < rates[2]


# ---------------------------------------------------------------- cargador de KEEL
KEEL_SAMPLE = """@relation toy
@attribute A1 real [0.0, 10.0]
@attribute A2 real [0.0, 10.0]
@attribute Class {positive, negative}
@inputs A1, A2
@outputs Class
@data
1.0, 2.0, positive
3.5, 4.0, negative
5.0, 6.0, negative
"""


def test_parse_keel_dat() -> None:
    X, y, names = parse_keel_dat(KEEL_SAMPLE)
    np.testing.assert_allclose(X, [[1.0, 2.0], [3.5, 4.0], [5.0, 6.0]])
    np.testing.assert_array_equal(y, [1, 0, 0])
    assert names == ["A1", "A2"]


def test_parse_keel_rejects_empty() -> None:
    with pytest.raises(ValueError):
        parse_keel_dat("@relation empty\n@attribute A real\n")
