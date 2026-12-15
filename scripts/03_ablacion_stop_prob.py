"""Análisis de la parada aleatoria (``stop_prob``) de LEAO.

Pregunta: ¿la mayor invasión de LEAO se debe a que la parada aleatoria impide llegar al
equilibrio, o a que elige semillas en la frontera? Con ``stop_prob = 0`` los sintéticos
solo se detienen al alcanzar ``L <= 0`` o al agotar las iteraciones.

Se evalúa ``stop_prob`` ∈ {0, 0.1, 0.3, 0.5} (0.3 es el valor recomendado por el
artículo, cuyo análisis de sensibilidad cubrió de 0.1 a 0.5), con SMOTE como referencia.
Las particiones y semillas son las mismas del experimento principal, así que la variante
0.3 reproduce exactamente el LEAO de ``02_experimento_principal.py``.

Salidas en ``results/tables/`` (prefijo ``abl_``):

- ``abl_desempeno_folds.csv``, ``abl_ubicacion_folds.csv``, ``abl_optim_folds.csv``
- ``abl_resumen.csv``           promedio sobre datasets por variante
- ``abl_resumen_dataset.csv``   promedio por dataset y variante

Uso:
    .venv/bin/python scripts/03_ablacion_stop_prob.py
"""

from __future__ import annotations

import logging
import time
from functools import partial

import pandas as pd
from imblearn.over_sampling import SMOTE

from leao_replica.config import LEAO_DEFAULTS, LOGS_DIR, TABLES_DIR, ensure_output_dirs
from leao_replica.datasets import DATASETS, load_keel_dataset
from leao_replica.experiment import METRICS, SamplerFactory, run_experiment
from leao_replica.leao import LEAO

STOP_PROBS = (0.0, 0.1, 0.3, 0.5)

logger = logging.getLogger("ablacion_stop_prob")


def leao_variant(seed: int, stop_prob: float) -> LEAO:
    params = {**LEAO_DEFAULTS, "stop_prob": stop_prob}
    return LEAO(**params, random_state=seed)  # type: ignore[arg-type]


def variant_name(stop_prob: float) -> str:
    return f"LEAO (stop_prob={stop_prob:g})"


SAMPLERS: dict[str, SamplerFactory] = {
    "SMOTE": lambda seed: SMOTE(random_state=seed),
    **{variant_name(p): partial(leao_variant, stop_prob=p) for p in STOP_PROBS},
}


def summarize(
    perf: pd.DataFrame, placement: pd.DataFrame, optim: pd.DataFrame, by: list[str]
) -> pd.DataFrame:
    """Une desempeño (por clasificador), ubicación y optimización en una sola tabla."""
    perf_wide = perf.pivot_table(index=[*by, "method"], columns="classifier", values=list(METRICS))
    perf_wide.columns = [f"{clf}_{metric}" for metric, clf in perf_wide.columns]
    place_cols = ["invasion", "type_safe", "type_rare", "type_outlier", "source_entropy_high"]
    place = placement.groupby([*by, "method"])[place_cols].mean()
    optim_cols = ["equilibrium", "random_stop", "max_iters", "no_step", "mean_steps"]
    optim_cols.append("mean_displacement")
    opt = optim.groupby([*by, "method"])[optim_cols].mean()
    return perf_wide.join(place).join(opt).reset_index()


def main() -> None:
    ensure_output_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_DIR / "03_ablacion_stop_prob.log", mode="w"),
        ],
    )

    data = {name: load_keel_dataset(name) for name in DATASETS}
    start = time.perf_counter()
    results = run_experiment(data, SAMPLERS)
    logger.info("Terminado en %.1f s", time.perf_counter() - start)

    perf, placement, optim = results.performance, results.placement, results.optimization
    perf.to_csv(TABLES_DIR / "abl_desempeno_folds.csv", index=False)
    placement.to_csv(TABLES_DIR / "abl_ubicacion_folds.csv", index=False)
    optim.to_csv(TABLES_DIR / "abl_optim_folds.csv", index=False)

    by_dataset = summarize(perf, placement, optim, by=["dataset"])
    overall = by_dataset.drop(columns="dataset").groupby("method", sort=False).mean()
    overall = overall.reindex(list(SAMPLERS)).reset_index()
    by_dataset.to_csv(TABLES_DIR / "abl_resumen_dataset.csv", index=False)
    overall.to_csv(TABLES_DIR / "abl_resumen.csv", index=False)

    with pd.option_context(
        "display.width", 250, "display.max_columns", None, "display.precision", 3
    ):
        logger.info("Resumen (promedio sobre datasets):\n%s", overall)


if __name__ == "__main__":
    main()
