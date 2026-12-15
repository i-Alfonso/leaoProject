"""Dónde queda la curva de equilibrio L = 0 de cada par semilla–vecino mayoritario.

Con d1 = d_M(x, x_min) y d2 = d_M(x, x_maj), la Ec. 2 vale cero cuando

    d1 − d2 = c,   con   c = ln(H(x_min) / H(x_maj)) / α.

Si c > 0 (la semilla tiene más entropía que su vecino), el equilibrio queda más cerca de
x_maj que de x_min; sobre el segmento que los une está a d1 = (D + c) / 2 > D / 2, con
D = d_M(x_min, x_maj). Si c ≥ D, la curva no existe: por la desigualdad del triángulo,
d1 − d2 ≤ D, así que L > 0 en todo el espacio y el sintético nunca alcanza el equilibrio.

Para cada partición del experimento principal se ajusta LEAO sobre el entrenamiento y se
calculan, sobre todos los pares usados para generar sintéticos:

- ``share_hmin_gt_hmaj``  proporción de pares con c > 0
- ``share_no_equilibrium`` proporción de pares con c ≥ D
- ``median_eq_position``  mediana de la posición del equilibrio sobre el segmento,
                          (D + c) / (2D) recortada a [0, 1]: 0.5 es el punto medio y 1 es x_maj

Salida: ``results/tables/exp_equilibrio.csv`` (promedio por dataset y fila "Promedio").

Uso:
    .venv/bin/python scripts/05_analisis_equilibrio.py
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from leao_replica.config import LEAO_DEFAULTS, LOGS_DIR, TABLES_DIR, ensure_output_dirs
from leao_replica.datasets import DATASETS, load_keel_dataset
from leao_replica.experiment import MINORITY, fold_seed, iter_folds
from leao_replica.leao import LEAO, mahalanobis_rows, regularized_inverse_covariance

logger = logging.getLogger("analisis_equilibrio")


def equilibrium_stats(sampler: LEAO, X: np.ndarray) -> dict[str, float]:
    """Posición de la curva L = 0 para los pares semilla–vecino de un LEAO ajustado."""
    seeds, partners = sampler.seed_indices_, sampler.partner_indices_
    H = sampler.entropy_
    S_inv = regularized_inverse_covariance(X, sampler.covariance_reg)
    D = mahalanobis_rows(X[seeds], X[partners], S_inv)
    c = np.log(H[seeds] / H[partners]) / sampler.alpha

    valid = D > 0  # pares con semilla y vecino en el mismo punto no definen un segmento
    position = np.clip((D[valid] + c[valid]) / (2 * D[valid]), 0.0, 1.0)
    return {
        "share_hmin_gt_hmaj": float(np.mean(c > 0)),
        "share_no_equilibrium": float(np.mean(c[valid] >= D[valid])),
        "median_eq_position": float(np.median(position)),
    }


def main() -> None:
    ensure_output_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_DIR / "05_analisis_equilibrio.log", mode="w"),
        ],
    )

    rows = []
    for name in DATASETS:
        X, y = load_keel_dataset(name)
        for repeat, fold, train_idx, _ in iter_folds(y, n_repeats=3, n_folds=5):
            X_train = StandardScaler().fit_transform(X[train_idx])
            y_train = y[train_idx]
            assert (y_train == MINORITY).sum() < (y_train != MINORITY).sum()
            sampler = LEAO(**LEAO_DEFAULTS, random_state=fold_seed(repeat, fold))  # type: ignore[arg-type]
            sampler.fit_resample(X_train, y_train)
            rows.append({"dataset": name, **equilibrium_stats(sampler, X_train)})

    by_dataset = pd.DataFrame(rows).groupby("dataset", sort=False).mean()
    by_dataset.loc["Promedio"] = by_dataset.mean()
    by_dataset.reset_index().to_csv(TABLES_DIR / "exp_equilibrio.csv", index=False)
    logger.info("Posición del equilibrio L = 0:\n%s", by_dataset.round(3))


if __name__ == "__main__":
    main()
