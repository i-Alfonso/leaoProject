"""Generación de conjuntos de datos 2D desbalanceados con traslape controlado.

La clase mayoritaria es una gaussiana centrada en el origen. La clase minoritaria está
formada por varios subgrupos pequeños (sub-conceptos) colocados alrededor; cuanto más
cerca del origen están, mayor es el traslape. Esto imita la situación de la Fig. 1 del
artículo original.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.utils import check_random_state

OverlapLevel = Literal["low", "medium", "high"]

# Distancia de los subgrupos minoritarios al centro de la clase mayoritaria
# (en desviaciones estándar de la clase mayoritaria).
OVERLAP_DISTANCES: dict[str, float] = {"low": 3.2, "medium": 2.0, "high": 1.1}

MAJORITY_LABEL = 0
MINORITY_LABEL = 1


def make_overlap_dataset(
    level: OverlapLevel = "medium",
    n_majority: int = 500,
    imbalance_ratio: float = 10.0,
    n_subconcepts: int = 3,
    subconcept_std: float = 0.35,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Crea un conjunto 2D binario desbalanceado.

    Parameters
    ----------
    level : {"low", "medium", "high"}
        Nivel de traslape entre clases.
    n_majority : int
        Instancias de la clase mayoritaria.
    imbalance_ratio : float
        Razón mayoritaria/minoritaria.
    n_subconcepts : int
        Número de subgrupos de la clase minoritaria.
    subconcept_std : float
        Desviación estándar de cada subgrupo minoritario.
    random_state : semilla o generador.

    Returns
    -------
    X : array (n, 2)
    y : array (n,) con 0 = mayoritaria y 1 = minoritaria.
    """
    if level not in OVERLAP_DISTANCES:
        raise ValueError(f"Nivel de traslape desconocido: {level!r}")
    rng = check_random_state(random_state)

    n_minority = max(n_subconcepts, round(n_majority / imbalance_ratio))
    X_maj = rng.standard_normal((n_majority, 2))

    radius = OVERLAP_DISTANCES[level]
    angles = np.linspace(0.0, 2.0 * np.pi, n_subconcepts, endpoint=False) + np.pi / 6
    centers = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    sizes = np.full(n_subconcepts, n_minority // n_subconcepts)
    sizes[: n_minority % n_subconcepts] += 1
    X_min = np.vstack(
        [
            c + subconcept_std * rng.standard_normal((s, 2))
            for c, s in zip(centers, sizes, strict=True)
        ]
    )

    X = np.vstack([X_maj, X_min])
    y = np.concatenate([np.full(n_majority, MAJORITY_LABEL), np.full(n_minority, MINORITY_LABEL)])
    return X, y
