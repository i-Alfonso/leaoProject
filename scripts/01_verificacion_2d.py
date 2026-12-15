"""Fase 2: verificación de LEAO en datos sintéticos 2D.

Genera:
- ``fig_entropia_2d``: mapa de entropía local (equivalente a la Fig. 2 del artículo).
- ``fig_funcion_adversarial``: superficie y contornos de la función adversarial para un par
  semilla/vecino, con trayectorias de sintéticos (equivalente a la Fig. 3).
- ``fig_comparacion_2d``: original, SMOTE, Borderline-SMOTE y LEAO en los tres niveles
  de traslape (equivalente ampliado de las Figs. 1 y 4).
- ``ubicacion_2d.csv``: métricas de ubicación por nivel y método.
- ``leao_paradas_2d.csv``: por qué se detiene la optimización de cada sintético.

Uso:
    .venv/bin/python scripts/01_verificacion_2d.py
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from sklearn.preprocessing import StandardScaler

from leao_replica.config import LEAO_DEFAULTS, LOGS_DIR, RANDOM_SEED, TABLES_DIR, ensure_output_dirs
from leao_replica.leao import (
    LEAO,
    adversarial_gradient,
    adversarial_objective,
    regularized_inverse_covariance,
)
from leao_replica.placement import placement_summary
from leao_replica.plotting import COLORS, save_figure, scatter_classes, set_style
from leao_replica.probability import binary_entropy, estimate_minority_probability
from leao_replica.synthetic_data import MINORITY_LABEL, make_overlap_dataset

LEVELS = ("low", "medium", "high")
LEVEL_NAMES = {"low": "Traslape bajo", "medium": "Traslape medio", "high": "Traslape alto"}

logger = logging.getLogger("verificacion_2d")


def load_scenario(level: str) -> tuple[np.ndarray, np.ndarray]:
    """Escenario 2D estandarizado (como se hará con los datos reales)."""
    X, y = make_overlap_dataset(level, random_state=RANDOM_SEED)  # type: ignore[arg-type]
    return StandardScaler().fit_transform(X), y


def make_samplers() -> dict[str, object]:
    return {
        "SMOTE": SMOTE(random_state=RANDOM_SEED),
        "Borderline-SMOTE": BorderlineSMOTE(random_state=RANDOM_SEED),
        "LEAO": LEAO(**LEAO_DEFAULTS, random_state=RANDOM_SEED),  # type: ignore[arg-type]
    }


# ------------------------------------------------------------------------- figuras
def figure_entropy_map(X: np.ndarray, y: np.ndarray, entropy: np.ndarray) -> None:
    """Círculos con radio proporcional a la entropía local (Fig. 2 del artículo)."""
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    rel = entropy / np.log(2)
    for label, color in ((0, COLORS["majority"]), (MINORITY_LABEL, COLORS["minority"])):
        mask = y == label
        ax.scatter(*X[mask].T, s=250 * rel[mask] ** 2, c=color, alpha=0.18, lw=0)
    scatter_classes(ax, X, y, point_size=8)
    ax.legend(loc="upper right", frameon=False)
    ax.set_title("Entropía local (radio ∝ entropía)")
    save_figure(fig, "fig_entropia_2d")


def simulate_pair(
    a: np.ndarray,
    b: np.ndarray,
    h_a: float,
    h_b: float,
    S_inv: np.ndarray,
    n_points: int = 25,
    n_iters: int = 50,
    alpha: float = 1.0,
) -> list[np.ndarray]:
    """Trayectorias de varios sintéticos desde la semilla ``a`` frente al vecino ``b``.

    Se omite la parada aleatoria para mostrar el recorrido completo hasta el equilibrio.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    paths = []
    for _ in range(n_points):
        x = a + 1e-3 * rng.standard_normal(2)
        step = rng.uniform(0.01, 0.5)
        path = [x.copy()]
        for _ in range(n_iters):
            args = (x[None], a[None], b[None], np.array([h_a]), np.array([h_b]), alpha, S_inv)
            x = x - step * adversarial_gradient(*args)[0]
            path.append(x.copy())
            if adversarial_objective(x[None], *args[1:])[0] <= 0:
                break
        paths.append(np.array(path))
    return paths


def figure_adversarial_function(X: np.ndarray, y: np.ndarray, entropy: np.ndarray) -> None:
    """Superficie y contornos de L(x) para un par A/B (Fig. 3 del artículo)."""
    S_inv = regularized_inverse_covariance(X)
    min_idx = np.flatnonzero(y == MINORITY_LABEL)
    maj_idx = np.flatnonzero(y != MINORITY_LABEL)

    # Semilla A: la minoritaria de mayor entropía. Vecino B: el mayoritario más cercano a
    # una distancia de al menos 0.5 (para que la figura sea legible), con entropía > 0.
    a_idx = min_idx[np.argmax(entropy[min_idx])]
    dist = np.linalg.norm(X[maj_idx] - X[a_idx], axis=1)
    candidates = np.flatnonzero((dist >= 0.5) & (entropy[maj_idx] > 0.1))
    b_idx = maj_idx[candidates[np.argmin(dist[candidates])]]
    a, b = X[a_idx], X[b_idx]
    h_a, h_b = entropy[a_idx], entropy[b_idx]
    logger.info("Par A/B: H(A)=%.3f, H(B)=%.3f, distancia=%.3f", h_a, h_b, np.linalg.norm(a - b))

    # La rejilla cubre A, B y todas las trayectorias simuladas.
    paths = simulate_pair(a, b, h_a, h_b, S_inv)
    points = np.vstack([a, b, *paths])
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    half = 0.55 * (points.max(axis=0) - points.min(axis=0)).max()
    g = np.linspace(-half, half, 250)
    GX, GY = np.meshgrid(center[0] + g, center[1] + g)
    grid = np.column_stack([GX.ravel(), GY.ravel()])
    n = len(grid)
    L = adversarial_objective(
        grid, np.tile(a, (n, 1)), np.tile(b, (n, 1)), np.full(n, h_a), np.full(n, h_b), 1.0, S_inv
    ).reshape(GX.shape)

    fig = plt.figure(figsize=(7.0, 3.0))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.plot_surface(GX, GY, L, cmap="RdBu_r", linewidth=0, antialiased=True, alpha=0.9)
    ax3d.set_title("(a) Función adversarial L(x)")
    ax3d.set_zlabel("L(x)")
    ax3d.set_xticks([])
    ax3d.set_yticks([])

    ax = fig.add_subplot(1, 2, 2)
    limit = np.abs(L).max()
    cs = ax.contourf(GX, GY, L, levels=21, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.contour(GX, GY, L, levels=[0.0], colors="k", linewidths=1.0)
    for path in paths:
        ax.plot(*path.T, c=COLORS["synthetic"], lw=0.8)
        ax.scatter(*path[-1], s=10, c=COLORS["synthetic"], marker="^", zorder=3)
    ax.scatter(*a, s=40, c=COLORS["minority"], edgecolors="k", zorder=4)
    ax.scatter(*b, s=40, c=COLORS["majority"], edgecolors="k", zorder=4)
    ax.annotate("A", a, xytext=(4, 4), textcoords="offset points")
    ax.annotate("B", b, xytext=(4, 4), textcoords="offset points")
    ax.set_title("(b) Contornos, L = 0 y trayectorias")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(cs, ax=ax, shrink=0.8)
    save_figure(fig, "fig_funcion_adversarial")


def figure_comparison(results: dict[str, dict[str, tuple]]) -> None:
    """Rejilla niveles × métodos con los sintéticos de cada método."""
    methods = ["Original", "SMOTE", "Borderline-SMOTE", "LEAO"]
    fig, axes = plt.subplots(len(LEVELS), len(methods), figsize=(7.0, 5.4))
    for i, level in enumerate(LEVELS):
        X, y, synthetic = results[level]["data"]
        for j, method in enumerate(methods):
            X_syn = None if method == "Original" else synthetic[method]
            scatter_classes(axes[i, j], X, y, X_syn=X_syn, point_size=5)
            if i == 0:
                axes[i, j].set_title(method)
        axes[i, 0].set_ylabel(LEVEL_NAMES[level])
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, "fig_comparacion_2d")


# ------------------------------------------------------------------------- principal
def main() -> None:
    ensure_output_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_DIR / "01_verificacion_2d.log", mode="w"),
        ],
    )
    set_style()

    placement_rows: list[dict[str, object]] = []
    stop_rows: list[dict[str, object]] = []
    results: dict[str, dict[str, tuple]] = {}

    for level in LEVELS:
        X, y = load_scenario(level)
        # Entropía de referencia común a todos los métodos para las métricas de ubicación.
        entropy_ref = binary_entropy(
            estimate_minority_probability(X, y, MINORITY_LABEL, random_state=RANDOM_SEED)
        )
        synthetic: dict[str, np.ndarray] = {}
        for name, sampler in make_samplers().items():
            X_res, _ = sampler.fit_resample(X, y)  # type: ignore[attr-defined]
            synthetic[name] = X_res[len(X) :]
            summary = placement_summary(X, y, synthetic[name], entropy_ref, MINORITY_LABEL)
            placement_rows.append({"level": level, "method": name, **summary})

            if isinstance(sampler, LEAO):
                reasons, counts = np.unique(sampler.stop_reasons_, return_counts=True)
                row: dict[str, object] = {"level": level, "n_synthetic": len(synthetic[name])}
                row.update({r: c / counts.sum() for r, c in zip(reasons, counts, strict=True)})
                row["mean_steps_taken"] = float(sampler.n_steps_taken_.mean())
                row["mean_displacement"] = float(
                    np.linalg.norm(synthetic[name] - X[sampler.seed_indices_], axis=1).mean()
                )
                stop_rows.append(row)

        results[level] = {"data": (X, y, synthetic)}
        if level == "medium":
            figure_entropy_map(X, y, entropy_ref)
            figure_adversarial_function(X, y, entropy_ref)

    figure_comparison(results)

    placement = pd.DataFrame(placement_rows)
    stops = pd.DataFrame(stop_rows).fillna(0.0)
    placement.to_csv(TABLES_DIR / "ubicacion_2d.csv", index=False)
    stops.to_csv(TABLES_DIR / "leao_paradas_2d.csv", index=False)

    with pd.option_context(
        "display.width", 220, "display.max_columns", None, "display.precision", 3
    ):
        logger.info("Métricas de ubicación:\n%s", placement)
        logger.info("Paradas de LEAO:\n%s", stops)


if __name__ == "__main__":
    main()
