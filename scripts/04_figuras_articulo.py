"""Fase 5: figuras finales y análisis de P3 a partir de las tablas de resultados.

Requiere haber ejecutado ``02_experimento_principal.py`` y ``03_ablacion_stop_prob.py``.

Genera en ``results/figures/``:

- ``fig_invasion_real``       (a) invasión por dataset y método; (b) tipos de sintéticos
- ``fig_p3_invasion_vs_auc``  diferencia de invasión contra diferencia de desempeño
                              (LEAO − SMOTE) por partición
- ``fig_ablacion_stop_prob``  efecto de ``stop_prob`` en la optimización, la ubicación y
                              el desempeño

y en ``results/tables/``:

- ``exp_p3_correlacion.csv``  correlación de Spearman de P3 por clasificador y métrica

Uso:
    .venv/bin/python scripts/04_figuras_articulo.py
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from leao_replica.config import LOGS_DIR, TABLES_DIR, ensure_output_dirs
from leao_replica.datasets import DATASETS
from leao_replica.experiment import CLASSIFIERS
from leao_replica.placement import INSTANCE_TYPES
from leao_replica.plotting import save_figure, set_style

OVERSAMPLERS = ("SMOTE", "Borderline-SMOTE", "LEAO")
METHOD_COLORS = {"SMOTE": "#718096", "Borderline-SMOTE": "#a0aec0", "LEAO": "#ed8936"}
TYPE_COLORS = dict(zip(INSTANCE_TYPES, ("#48bb78", "#ecc94b", "#ed8936", "#c53030"), strict=True))
TYPE_NAMES = {"safe": "Safe", "borderline": "Borderline", "rare": "Rare", "outlier": "Outlier"}
DATASET_ORDER = tuple(DATASETS)  # de menor a mayor traslape
P3_METRICS = {"auc": "AUC", "gmean": "G-mean"}

logger = logging.getLogger("figuras_articulo")


# ------------------------------------------------------------------------- figura 4
def figure_invasion(placement: pd.DataFrame) -> None:
    """(a) Invasión por dataset y método; (b) distribución de tipos de sintéticos."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [2.2, 1]}
    )

    inv = placement.pivot(index="dataset", columns="method", values="invasion")
    inv = inv.loc[list(DATASET_ORDER), list(OVERSAMPLERS)] * 100
    x = np.arange(len(inv))
    width = 0.26
    for i, method in enumerate(OVERSAMPLERS):
        ax_a.bar(x + (i - 1) * width, inv[method], width, label=method, color=METHOD_COLORS[method])
    overlap_es = {"low": "bajo", "medium": "medio", "high": "alto"}
    ax_a.set_xticks(
        x, [f"{d}\n({overlap_es[DATASETS[d].overlap]})" for d in inv.index], fontsize=6.5
    )
    ax_a.set_xlabel("Conjunto (nivel de traslape)", fontsize=7)
    ax_a.set_ylabel("Invasión (%)")
    ax_a.set_title("(a) Sintéticos en zona mayoritaria")
    ax_a.legend(frameon=False, fontsize=7)
    ax_a.spines[["top", "right"]].set_visible(False)

    types = placement.groupby("method")[[f"type_{t}" for t in INSTANCE_TYPES]].mean()
    types = types.loc[list(OVERSAMPLERS)] * 100
    bottom = np.zeros(len(types))
    for t in INSTANCE_TYPES:
        ax_b.bar(
            range(len(types)),
            types[f"type_{t}"],
            bottom=bottom,
            color=TYPE_COLORS[t],
            label=TYPE_NAMES[t],
            width=0.6,
        )
        bottom += types[f"type_{t}"].to_numpy()
    ax_b.set_xticks(range(len(types)), ["SMOTE", "Border.", "LEAO"], fontsize=7)
    ax_b.set_ylabel("Sintéticos (%)")
    ax_b.set_title("(b) Tipo de sintético")
    ax_b.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax_b.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save_figure(fig, "fig_invasion_real")


# ------------------------------------------------------------------------- figura 5 (P3)
def paired_differences(perf: pd.DataFrame, placement: pd.DataFrame) -> pd.DataFrame:
    """Diferencias LEAO − SMOTE por partición en invasión y desempeño."""
    keys = ["dataset", "repeat", "fold"]
    inv = placement.pivot_table(index=keys, columns="method", values="invasion")
    d_inv = (inv["LEAO"] - inv["SMOTE"]).rename("d_invasion")
    rows = []
    for clf in CLASSIFIERS:
        sub = perf[perf.classifier == clf]
        for metric in P3_METRICS:
            p = sub.pivot_table(index=keys, columns="method", values=metric)
            diff = (p["LEAO"] - p["SMOTE"]).rename("d_metric")
            frame = pd.concat([d_inv, diff], axis=1).reset_index()
            frame["classifier"], frame["metric"] = clf, metric
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def p3_correlations(diffs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (clf, metric), g in diffs.groupby(["classifier", "metric"], sort=False):
        rho, p = stats.spearmanr(g["d_invasion"], g["d_metric"])
        out.append(
            {
                "classifier": clf,
                "metric": metric,
                "spearman_rho": rho,
                "p_value": p,
                "n_folds": len(g),
                "mean_d_invasion": g["d_invasion"].mean(),
                "mean_d_metric": g["d_metric"].mean(),
                "share_leao_invades_more": float((g["d_invasion"] > 0).mean()),
            }
        )
    return pd.DataFrame(out)


def figure_p3(diffs: pd.DataFrame, corr: pd.DataFrame) -> None:
    markers = dict(zip(DATASET_ORDER, "osD^vP", strict=True))
    cmap = plt.get_cmap("viridis", len(DATASET_ORDER))
    fig, axes = plt.subplots(len(P3_METRICS), len(CLASSIFIERS), figsize=(7.0, 4.6), sharex=True)
    for i, (metric, metric_name) in enumerate(P3_METRICS.items()):
        for j, clf in enumerate(CLASSIFIERS):
            ax = axes[i, j]
            g = diffs[(diffs.classifier == clf) & (diffs.metric == metric)]
            for k, dataset in enumerate(DATASET_ORDER):
                d = g[g.dataset == dataset]
                ax.scatter(
                    d["d_invasion"] * 100,
                    d["d_metric"],
                    s=14,
                    alpha=0.75,
                    marker=markers[dataset],
                    color=cmap(k),
                    label=dataset,
                    lw=0,
                )
            ax.axhline(0, color="k", lw=0.5)
            ax.axvline(0, color="k", lw=0.5)
            c = corr[(corr.classifier == clf) & (corr.metric == metric)].iloc[0]
            ax.set_title(f"{clf} · {metric_name}  (ρ = {c.spearman_rho:.2f}, p = {c.p_value:.3f})")
            if j == 0:
                ax.set_ylabel(f"Δ {metric_name} (LEAO − SMOTE)")
            ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Δ invasión en puntos porcentuales (LEAO − SMOTE)", y=0.07, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, "fig_p3_invasion_vs_auc")


# ------------------------------------------------------------------------- figura 6
def figure_ablation(ablation: pd.DataFrame) -> None:
    """Efecto de stop_prob en la optimización, la ubicación y el desempeño."""
    smote = ablation[ablation.method == "SMOTE"].iloc[0]
    leao = ablation[ablation.method.str.startswith("LEAO")].copy()
    leao["stop_prob"] = leao.method.str.extract(r"=([\d.]+)").astype(float)
    leao = leao.sort_values("stop_prob")
    sp = leao["stop_prob"].to_numpy()

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.0, 2.9))
    below = {"frameon": False, "fontsize": 6, "loc": "upper center", "bbox_to_anchor": (0.5, -0.3)}

    reasons = {
        "equilibrium": "Equilibrio L ≤ 0",
        "random_stop": "Parada aleatoria",
        "max_iters": "Límite de iteraciones",
    }
    bottom = np.zeros(len(leao))
    colors = ("#48bb78", "#a0aec0", "#c53030")
    for (col, name), color in zip(reasons.items(), colors, strict=True):
        ax_a.bar(range(len(sp)), leao[col] * 100, bottom=bottom, label=name, color=color, width=0.6)
        bottom += leao[col].to_numpy() * 100
    ax_a.set_xticks(range(len(sp)), [f"{v:g}" for v in sp])
    ax_a.set_xlabel("stop_prob")
    ax_a.set_ylabel("Sintéticos (%)")
    ax_a.set_title("(a) Motivo de parada")
    ax_a.legend(**below)

    ax_b.plot(sp, leao["invasion"] * 100, "o-", color=METHOD_COLORS["LEAO"], label="LEAO")
    ax_b.axhline(smote["invasion"] * 100, ls="--", color=METHOD_COLORS["SMOTE"], label="SMOTE")
    ax_b.set_xlabel("stop_prob")
    ax_b.set_ylabel("Invasión (%)")
    ax_b.set_title("(b) Invasión")
    ax_b.legend(**below)

    for clf, style in zip(CLASSIFIERS, ("o-", "s-"), strict=True):
        line = ax_c.plot(sp, leao[f"{clf}_gmean"], style, label=f"LEAO · {clf}")[0]
        ax_c.axhline(
            smote[f"{clf}_gmean"], ls="--", color=line.get_color(), lw=0.8, label=f"SMOTE · {clf}"
        )
    ax_c.set_xlabel("stop_prob")
    ax_c.set_ylabel("G-mean")
    ax_c.set_title("(c) Desempeño")
    ax_c.legend(**below, ncol=2)

    for ax in (ax_a, ax_b, ax_c):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, "fig_ablacion_stop_prob")


# ------------------------------------------------------------------------- principal
def main() -> None:
    ensure_output_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_DIR / "04_figuras_articulo.log", mode="w"),
        ],
    )
    set_style()

    perf = pd.read_csv(TABLES_DIR / "exp_desempeno_folds.csv")
    placement_folds = pd.read_csv(TABLES_DIR / "exp_ubicacion_folds.csv")
    placement = pd.read_csv(TABLES_DIR / "exp_ubicacion_resumen.csv")
    ablation = pd.read_csv(TABLES_DIR / "abl_resumen.csv")

    figure_invasion(placement)

    diffs = paired_differences(perf, placement_folds)
    corr = p3_correlations(diffs)
    corr.to_csv(TABLES_DIR / "exp_p3_correlacion.csv", index=False)
    figure_p3(diffs, corr)

    figure_ablation(ablation)

    with pd.option_context("display.width", 200, "display.max_columns", None):
        logger.info("Correlaciones P3:\n%s", corr.round(4))


if __name__ == "__main__":
    main()
