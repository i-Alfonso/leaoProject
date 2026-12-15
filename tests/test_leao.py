"""Pruebas de la implementación de LEAO."""

from __future__ import annotations

import numpy as np
import pytest

from leao_replica.leao import (
    LEAO,
    STOP_EQUILIBRIUM,
    STOP_MAX_ITERS,
    STOP_RANDOM,
    adversarial_gradient,
    adversarial_objective,
    allocate_counts,
    entropy_weights,
    mahalanobis_rows,
)
from leao_replica.probability import binary_entropy
from leao_replica.synthetic_data import make_overlap_dataset


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    return make_overlap_dataset("medium", n_majority=200, imbalance_ratio=8, random_state=0)


# ---------------------------------------------------------------- funciones matemáticas
def test_binary_entropy_is_max_at_half_and_zero_at_extremes() -> None:
    h = binary_entropy(np.array([0.0, 0.5, 1.0]))
    assert h[1] == pytest.approx(np.log(2))
    assert h[0] < 1e-4
    assert h[2] < 1e-4
    assert np.all(h >= 0)


def test_mahalanobis_reduces_to_euclidean_with_identity() -> None:
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(10, 3)), rng.normal(size=(10, 3))
    np.testing.assert_allclose(mahalanobis_rows(A, B, np.eye(3)), np.linalg.norm(A - B, axis=1))


def test_gradient_matches_finite_differences() -> None:
    """El gradiente analítico (Ec. 3) debe coincidir con la derivada numérica de la Ec. 2."""
    rng = np.random.default_rng(1)
    n, d = 6, 3
    M = rng.normal(size=(d, d))
    S_inv = M @ M.T + d * np.eye(d)
    x, x_min, x_maj = rng.normal(size=(n, d)), rng.normal(size=(n, d)), rng.normal(size=(n, d))
    h_min, h_maj = rng.uniform(0.1, 0.7, n), rng.uniform(0.1, 0.7, n)
    alpha, step = 1.3, 1e-6

    analytic = adversarial_gradient(x, x_min, x_maj, h_min, h_maj, alpha, S_inv)
    numeric = np.zeros_like(x)
    for j in range(d):
        e = np.zeros(d)
        e[j] = step
        up = adversarial_objective(x + e, x_min, x_maj, h_min, h_maj, alpha, S_inv)
        down = adversarial_objective(x - e, x_min, x_maj, h_min, h_maj, alpha, S_inv)
        numeric[:, j] = (up - down) / (2 * step)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)


def test_entropy_weights_sum_to_one_and_fallback_to_uniform() -> None:
    w = entropy_weights(np.array([0.1, 0.3, 0.6]))
    assert w.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(entropy_weights(np.zeros(4)), np.full(4, 0.25))


@pytest.mark.parametrize("n_total", [0, 1, 7, 100, 1001])
def test_allocate_counts_sums_exactly(n_total: int) -> None:
    w = entropy_weights(np.random.default_rng(2).uniform(size=13))
    counts = allocate_counts(w, n_total)
    assert counts.sum() == n_total
    assert np.all(counts >= 0)


# ---------------------------------------------------------------- muestreador
def test_fit_resample_balances_classes(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    X_res, y_res = LEAO(random_state=0).fit_resample(X, y)
    _, counts = np.unique(y_res, return_counts=True)
    assert counts[0] == counts[1]
    np.testing.assert_array_equal(X_res[: len(X)], X)


def test_fitted_attributes_are_consistent(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    sampler = LEAO(random_state=0)
    sampler.fit_resample(X, y)
    n_new = int((y == 0).sum() - (y == 1).sum())
    assert sampler.synthetic_samples_.shape == (n_new, X.shape[1])
    assert sampler.n_synthetic_per_seed_.sum() == n_new
    assert np.all(y[sampler.seed_indices_] == 1)
    assert np.all(y[sampler.partner_indices_] == 0)
    assert set(np.unique(sampler.stop_reasons_)) <= {STOP_EQUILIBRIUM, STOP_RANDOM, STOP_MAX_ITERS}
    assert np.all(np.isfinite(sampler.synthetic_samples_))


def test_is_reproducible_with_same_seed(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    a, _ = LEAO(random_state=7).fit_resample(X, y)
    b, _ = LEAO(random_state=7).fit_resample(X, y)
    c, _ = LEAO(random_state=8).fit_resample(X, y)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_without_random_stop_points_move_or_reach_equilibrium(
    data: tuple[np.ndarray, np.ndarray],
) -> None:
    X, y = data
    sampler = LEAO(stop_prob=0.0, random_state=0)
    sampler.fit_resample(X, y)
    assert STOP_RANDOM not in sampler.stop_reasons_
    assert np.all(sampler.n_steps_taken_ >= 1)


def test_trajectories_are_recorded(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    sampler = LEAO(n_iters=10, record_trajectories=True, random_state=0)
    sampler.fit_resample(X, y)
    traj = sampler.trajectories_
    assert traj is not None
    assert traj.shape == (len(sampler.synthetic_samples_), 11, X.shape[1])
    last = traj[np.arange(len(traj)), sampler.n_steps_taken_]
    np.testing.assert_allclose(last, sampler.synthetic_samples_)


def test_works_with_string_labels(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    y_str = np.where(y == 1, "pos", "neg")
    _, y_res = LEAO(random_state=0).fit_resample(X, y_str)
    assert set(np.unique(y_res)) == {"pos", "neg"}


@pytest.mark.parametrize("method", ["bagging", "knn", "logistic", "naive_bayes"])
def test_all_probability_methods_run(data: tuple[np.ndarray, np.ndarray], method: str) -> None:
    X, y = data
    sampler = LEAO(prob_method=method, random_state=0)  # type: ignore[arg-type]
    sampler.fit_resample(X, y)
    assert np.all((sampler.entropy_ >= 0) & (sampler.entropy_ <= np.log(2) + 1e-9))


def test_rejects_multiclass_and_bad_params(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    with pytest.raises(ValueError, match="binarios"):
        LEAO().fit_resample(X, np.arange(len(y)) % 3)
    with pytest.raises(ValueError, match="stop_prob"):
        LEAO(stop_prob=1.0).fit_resample(X, y)


def test_constant_feature_does_not_explode(data: tuple[np.ndarray, np.ndarray]) -> None:
    """Regresión: un atributo constante (p. ej. en una partición de ecoli) no debe hacer
    que los sintéticos salten lejos de su semilla ni que cambien ese atributo."""
    X, y = data
    X_const = np.column_stack([X, np.zeros(len(X))])
    sampler = LEAO(random_state=0)
    sampler.fit_resample(X_const, y)
    displacement = np.linalg.norm(
        sampler.synthetic_samples_ - X_const[sampler.seed_indices_], axis=1
    )
    assert displacement.max() < 5.0
    np.testing.assert_array_equal(sampler.synthetic_samples_[:, -1], 0.0)


def test_balanced_input_returns_copy() -> None:
    X = np.random.default_rng(0).normal(size=(20, 2))
    y = np.array([0, 1] * 10)
    X_res, y_res = LEAO(random_state=0).fit_resample(X, y)
    np.testing.assert_array_equal(X_res, X)
    np.testing.assert_array_equal(y_res, y)
