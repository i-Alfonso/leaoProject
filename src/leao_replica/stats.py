"""Comparación estadística de varios métodos sobre varios datasets (Demšar, 2006).

- Ranking promedio de cada método (1 = mejor).
- Prueba de Friedman sobre los rankings.
- Post-hoc de Holm con un método de control (como la Tabla 2 del artículo original).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def average_ranks(scores: pd.DataFrame) -> pd.Series:
    """Ranking promedio por método.

    Parameters
    ----------
    scores : DataFrame con datasets en filas y métodos en columnas; mayor es mejor.
        Los empates reciben el ranking promedio.
    """
    ranks = scores.rank(axis=1, ascending=False, method="average")
    return ranks.mean(axis=0)


def friedman_test(scores: pd.DataFrame) -> tuple[float, float]:
    """Estadístico y valor p de la prueba de Friedman (requiere al menos 3 métodos)."""
    statistic, p_value = stats.friedmanchisquare(*[scores[c].to_numpy() for c in scores.columns])
    return float(statistic), float(p_value)


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Valores p ajustados por Holm (escalonado descendente), en el orden original."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def holm_vs_control(scores: pd.DataFrame, control: str) -> pd.DataFrame:
    """Post-hoc de Holm comparando cada método contra el de control.

    Usa el estadístico ``z = (R_i - R_c) / sqrt(k(k+1) / (6N))`` sobre rankings promedio,
    con ``k`` métodos y ``N`` datasets (Demšar, 2006).

    Returns
    -------
    DataFrame con ranking, z, p sin ajustar y p ajustado de Holm por método.
    """
    if control not in scores.columns:
        raise ValueError(f"El método de control {control!r} no está en las columnas.")
    n_datasets, k = scores.shape
    ranks = average_ranks(scores)
    se = np.sqrt(k * (k + 1) / (6.0 * n_datasets))
    others = [c for c in scores.columns if c != control]
    z = np.array([(ranks[c] - ranks[control]) / se for c in others])
    p = 2.0 * stats.norm.sf(np.abs(z))
    return pd.DataFrame(
        {"rank": ranks[others].to_numpy(), "z": z, "p_value": p, "p_holm": holm_adjust(p)},
        index=pd.Index(others, name="method"),
    )
