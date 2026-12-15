"""Utilidades de graficación con un estilo uniforme para todas las figuras del artículo."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from leao_replica.config import FIGURES_DIR

COLORS: dict[str, str] = {
    "majority": "#2b6cb0",
    "minority": "#c53030",
    "synthetic": "#ed8936",
}


def set_style() -> None:
    """Estilo común: fuente serif y tamaños adecuados para un artículo a dos columnas."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def scatter_classes(
    ax: Axes,
    X: np.ndarray,
    y: np.ndarray,
    minority_label: object = 1,
    X_syn: np.ndarray | None = None,
    title: str | None = None,
    point_size: float = 10.0,
) -> None:
    """Dibuja las clases originales y, opcionalmente, los puntos sintéticos."""
    is_min = np.asarray(y) == minority_label
    ax.scatter(
        *X[~is_min].T, s=point_size, c=COLORS["majority"], alpha=0.55, lw=0, label="Mayoritaria"
    )
    if X_syn is not None and len(X_syn):
        ax.scatter(
            *X_syn.T,
            s=point_size,
            c=COLORS["synthetic"],
            alpha=0.7,
            marker="^",
            lw=0,
            label="Sintética",
        )
    ax.scatter(
        *X[is_min].T,
        s=point_size * 1.4,
        c=COLORS["minority"],
        edgecolors="k",
        lw=0.3,
        label="Minoritaria",
    )
    if title:
        ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")


def save_figure(fig: Figure, name: str, directory: Path = FIGURES_DIR) -> list[Path]:
    """Guarda la figura en PNG (vista rápida) y PDF (para el artículo)."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{name}.{ext}" for ext in ("png", "pdf")]
    for path in paths:
        fig.savefig(path)
    plt.close(fig)
    return paths
