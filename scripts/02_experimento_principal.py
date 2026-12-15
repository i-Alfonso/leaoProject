"""Fase 4: experimento principal con datasets reales de KEEL.

Compara Original (sin sobremuestreo), SMOTE, Borderline-SMOTE y LEAO con SVM y Random
Forest, en validación cruzada estratificada 5×3. El protocolo está en
``leao_replica.experiment``.

Salidas en ``results/tables/`` (prefijo ``exp_``):

- ``exp_desempeno_folds.csv``     una fila por dataset, repetición, partición, método y clasificador
- ``exp_ubicacion_folds.csv``     métricas de ubicación por partición y método
- ``exp_leao_optim_folds.csv``    comportamiento de la optimización de LEAO por partición
- ``exp_desempeno_resumen.csv``   media y desviación por dataset, clasificador y método
- ``exp_rankings.csv``            ranking promedio, Holm (control = LEAO) y W/T/L
- ``exp_friedman.csv``            prueba de Friedman por clasificador y métrica
- ``exp_ubicacion_resumen.csv``   métricas de ubicación promedio por dataset y método
- ``exp_tiempos.csv``             tiempo medio de sobremuestreo por dataset y método
- ``exp_leao_optim_resumen.csv``  paradas, pasos y desplazamiento de LEAO por dataset

Uso:
    .venv/bin/python scripts/02_experimento_principal.py
"""

from __future__ import annotations

import logging
import time

import pandas as pd
from imblearn.over_sampling import SMOTE, BorderlineSMOTE

from leao_replica.config import LEAO_DEFAULTS, LOGS_DIR, TABLES_DIR, ensure_output_dirs
from leao_replica.datasets import DATASETS, load_keel_dataset
from leao_replica.experiment import (
    SamplerFactory,
    rankings_tables,
    run_experiment,
    summarize_performance,
)
from leao_replica.leao import LEAO

CONTROL = "LEAO"

# "Original" = sin sobremuestreo (el artículo lo llama "None"; ese texto se lee como NaN en CSV).
SAMPLERS: dict[str, SamplerFactory] = {
    "Original": lambda seed: None,
    "SMOTE": lambda seed: SMOTE(random_state=seed),
    "Borderline-SMOTE": lambda seed: BorderlineSMOTE(random_state=seed),
    "LEAO": lambda seed: LEAO(**LEAO_DEFAULTS, random_state=seed),  # type: ignore[arg-type]
}
METHODS = tuple(SAMPLERS)

logger = logging.getLogger("experimento_principal")


def main() -> None:
    ensure_output_dirs()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_DIR / "02_experimento_principal.log", mode="w"),
        ],
    )

    data = {name: load_keel_dataset(name) for name in DATASETS}
    logger.info("Ejecutando %d datasets × 15 particiones...", len(data))
    start = time.perf_counter()
    results = run_experiment(data, SAMPLERS)
    logger.info("Terminado en %.1f s", time.perf_counter() - start)

    perf, placement, optim = results.performance, results.placement, results.optimization
    perf.to_csv(TABLES_DIR / "exp_desempeno_folds.csv", index=False)
    placement.to_csv(TABLES_DIR / "exp_ubicacion_folds.csv", index=False)
    optim.to_csv(TABLES_DIR / "exp_leao_optim_folds.csv", index=False)

    rankings, friedman = rankings_tables(perf, METHODS, CONTROL)
    id_cols = ["dataset", "repeat", "fold", "method"]
    placement_cols = [c for c in placement.columns if c not in id_cols]
    placement_summary = placement.groupby(["dataset", "method"])[placement_cols].mean()
    times = placement.pivot_table(index="dataset", columns="method", values="time_s")
    optim_summary = optim.drop(columns=["repeat", "fold", "method"]).groupby("dataset").mean()

    summarize_performance(perf).to_csv(TABLES_DIR / "exp_desempeno_resumen.csv", index=False)
    rankings.to_csv(TABLES_DIR / "exp_rankings.csv", index=False)
    friedman.to_csv(TABLES_DIR / "exp_friedman.csv", index=False)
    placement_summary.reset_index().to_csv(TABLES_DIR / "exp_ubicacion_resumen.csv", index=False)
    times.to_csv(TABLES_DIR / "exp_tiempos.csv")
    optim_summary.reset_index().to_csv(TABLES_DIR / "exp_leao_optim_resumen.csv", index=False)

    with pd.option_context(
        "display.width", 220, "display.max_columns", None, "display.precision", 3
    ):
        logger.info("Rankings:\n%s", rankings)
        logger.info("Friedman:\n%s", friedman)
        logger.info("Ubicación:\n%s", placement_summary)
        logger.info("Tiempos (s):\n%s", times)
        logger.info("Optimización de LEAO:\n%s", optim_summary)


if __name__ == "__main__":
    main()
