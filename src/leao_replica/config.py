"""Configuración central del proyecto: rutas, semillas y parámetros por defecto."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
KEEL_DIR: Path = DATA_DIR / "raw" / "keel"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TABLES_DIR: Path = RESULTS_DIR / "tables"
LOGS_DIR: Path = RESULTS_DIR / "logs"

RANDOM_SEED: int = 42

# Parámetros por defecto de LEAO recomendados en el artículo original (Sección 4.2).
LEAO_DEFAULTS: dict[str, object] = {
    "n_iters": 50,
    "alpha": 1.0,
    "k_neighbors": 3,
    "stop_prob": 0.3,
    "prob_method": "bagging",
}

# Vecindario usado para las métricas de ubicación (Napierala y Stefanowski, 2016).
PLACEMENT_K: int = 5


def ensure_output_dirs() -> None:
    """Crea las carpetas de resultados si no existen."""
    for directory in (FIGURES_DIR, TABLES_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
