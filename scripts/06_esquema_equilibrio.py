"""Esquema didáctico: dónde queda el equilibrio L = 0 sobre el segmento semilla–vecino.

Muestra los dos términos de la Ec. 2 a lo largo de la recta que une la semilla minoritaria
(posición 0) con su vecino mayoritario (posición D). El equilibrio es el punto donde
ambas curvas se cruzan:

- (a) misma entropía: el cruce está en el punto medio;
- (b) semilla con más entropía (el caso que LEAO favorece): el cruce se desplaza hacia
  el vecino mayoritario.

Pensado para la presentación; se guarda en ``results/figures/fig_esquema_equilibrio``.

Uso:
    .venv/bin/python scripts/06_esquema_equilibrio.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from leao_replica.config import ensure_output_dirs
from leao_replica.plotting import COLORS, save_figure, set_style

D = 2.0
ALPHA = 1.0
CASES = (
    ("(a) Misma entropía", 0.5, 0.5),
    ("(b) Semilla con más entropía", 0.6, 0.2),
)


def main() -> None:
    ensure_output_dirs()
    set_style()
    s = np.linspace(0.0, D, 400)  # posición sobre el segmento
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (title, h_min, h_maj) in zip(axes, CASES, strict=True):
        attract = h_min * np.exp(-ALPHA * s)
        repel = h_maj * np.exp(-ALPHA * (D - s))
        c = np.log(h_min / h_maj) / ALPHA
        s_eq = (D + c) / 2

        ax.plot(s, attract, color=COLORS["minority"], label="Término de la semilla")
        ax.plot(s, repel, color=COLORS["majority"], label="Término del vecino")
        ax.axvline(D / 2, color="0.6", ls=":", lw=1)
        ax.axvline(s_eq, color="k", lw=1.2)
        y_top = ax.get_ylim()[1]
        ax.annotate("punto\nmedio", (D / 2, y_top * 0.92), ha="right", fontsize=7, color="0.4")
        ax.annotate(" L = 0", (s_eq, y_top * 0.8), ha="left", fontsize=8)
        ax.scatter(
            [0], [0], s=60, color=COLORS["minority"], edgecolors="k", zorder=3, clip_on=False
        )
        ax.scatter(
            [D], [0], s=60, color=COLORS["majority"], edgecolors="k", zorder=3, clip_on=False
        )
        ax.set_xticks([0, D], ["Semilla\nminoritaria", "Vecino\nmayoritario"])
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Valor del término")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save_figure(fig, "fig_esquema_equilibrio")


if __name__ == "__main__":
    main()
