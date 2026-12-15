"""Métricas de ubicación de las instancias sintéticas.

Miden *dónde* coloca un método de sobremuestreo sus instancias sintéticas respecto a los
datos originales. Todas se calculan contra los datos originales de entrenamiento (sin
los sintéticos), para que un método no "se valide a sí mismo".

- **Tipo de instancia** (Napierala y Stefanowski, 2016), con ``k = 5`` vecinos:
  0–1 mayoritarios = *safe*, 2–3 = *borderline*, 4 = *rare*, 5 = *outlier*.
- **Invasión**: proporción de sintéticos con al menos ``threshold`` vecinos mayoritarios
  de ``k`` (por defecto 4 de 5, es decir, *rare* + *outlier*).
- **Perfil de entropía de origen**: entropía de la instancia minoritaria original más
  cercana a cada sintético, agrupada en baja/media/alta. Se usa la más cercana en vez
  de la semilla real para poder comparar con métodos que no exponen sus semillas
  (p. ej. SMOTE en imbalanced-learn).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

INSTANCE_TYPES: tuple[str, ...] = ("safe", "borderline", "rare", "outlier")
ENTROPY_LEVELS: tuple[str, ...] = ("low", "medium", "high")


def majority_neighbor_counts(
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    X_query: np.ndarray,
    minority_label: object,
    k: int = 5,
    exclude_self: bool = False,
) -> np.ndarray:
    """Cuenta cuántos de los ``k`` vecinos de referencia de cada consulta son mayoritarios.

    Parameters
    ----------
    exclude_self : bool
        Usar ``True`` cuando ``X_query`` es el propio ``X_ref`` (se descarta el vecino 0).
    """
    offset = 1 if exclude_self else 0
    nn = NearestNeighbors(n_neighbors=k + offset).fit(X_ref)
    _, idx = nn.kneighbors(X_query)
    is_majority = np.asarray(y_ref) != minority_label
    return is_majority[idx[:, offset:]].sum(axis=1)


def instance_types(majority_counts: np.ndarray, k: int = 5) -> np.ndarray:
    """Clasifica según Napierala y Stefanowski a partir del conteo de vecinos mayoritarios.

    Los umbrales se definen para ``k = 5`` y se escalan proporcionalmente para otro ``k``.
    """
    frac = np.asarray(majority_counts, dtype=float) / k
    types = np.full(frac.shape, "borderline", dtype=object)
    types[frac <= 1 / 5] = "safe"
    types[(frac > 3 / 5) & (frac < 1.0)] = "rare"
    types[frac >= 1.0] = "outlier"
    return types.astype(str)


def type_proportions(types: np.ndarray) -> dict[str, float]:
    """Proporción de cada tipo de instancia (suma 1)."""
    types = np.asarray(types)
    n = max(types.size, 1)
    return {t: float((types == t).sum()) / n for t in INSTANCE_TYPES}


def invasion_rate(
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    X_syn: np.ndarray,
    minority_label: object,
    k: int = 5,
    threshold: int = 4,
) -> float:
    """Proporción de sintéticos con al menos ``threshold`` de ``k`` vecinos mayoritarios."""
    if len(X_syn) == 0:
        return float("nan")
    counts = majority_neighbor_counts(X_ref, y_ref, X_syn, minority_label, k=k)
    return float(np.mean(counts >= threshold))


def entropy_level(entropy: np.ndarray) -> np.ndarray:
    """Agrupa entropías (en nats) en tercios del máximo ``ln 2``: baja, media o alta."""
    rel = np.asarray(entropy, dtype=float) / np.log(2.0)
    levels = np.full(rel.shape, "medium", dtype=object)
    levels[rel < 1 / 3] = "low"
    levels[rel >= 2 / 3] = "high"
    return levels.astype(str)


def source_entropy_profile(
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    X_syn: np.ndarray,
    entropy_ref: np.ndarray,
    minority_label: object,
) -> dict[str, float]:
    """Proporción de sintéticos cuyo minoritario original más cercano tiene entropía
    baja, media o alta.
    """
    if len(X_syn) == 0:
        return dict.fromkeys(ENTROPY_LEVELS, float("nan"))
    min_mask = np.asarray(y_ref) == minority_label
    nn = NearestNeighbors(n_neighbors=1).fit(X_ref[min_mask])
    _, idx = nn.kneighbors(X_syn)
    levels = entropy_level(np.asarray(entropy_ref)[min_mask][idx[:, 0]])
    return {lvl: float(np.mean(levels == lvl)) for lvl in ENTROPY_LEVELS}


def placement_summary(
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    X_syn: np.ndarray,
    entropy_ref: np.ndarray,
    minority_label: object,
    k: int = 5,
) -> dict[str, float]:
    """Resumen con todas las métricas de ubicación para un conjunto de sintéticos."""
    counts = majority_neighbor_counts(X_ref, y_ref, X_syn, minority_label, k=k)
    types = instance_types(counts, k=k)
    summary: dict[str, float] = {
        "n_synthetic": float(len(X_syn)),
        "invasion": float(np.mean(counts >= round(0.8 * k))) if len(X_syn) else float("nan"),
    }
    summary.update({f"type_{t}": v for t, v in type_proportions(types).items()})
    profile = source_entropy_profile(X_ref, y_ref, X_syn, entropy_ref, minority_label)
    summary.update({f"source_entropy_{lvl}": v for lvl, v in profile.items()})
    return summary


def summaries_to_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Convierte una lista de resúmenes (con columnas de identificación) en un DataFrame."""
    return pd.DataFrame(rows)
