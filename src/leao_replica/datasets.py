"""Carga de los datasets desbalanceados de KEEL usados en el estudio.

Los archivos ``.dat`` deben estar en ``data/raw/keel/`` (instrucciones en
``data/raw/keel/README.md``). La clase ``positive`` de KEEL es la minoritaria y se
codifica como 1; ``negative`` se codifica como 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from leao_replica.config import KEEL_DIR


@dataclass(frozen=True)
class DatasetInfo:
    """Metadatos de un dataset según la Tabla 1 del artículo original."""

    name: str
    n_instances: int
    n_features: int
    imbalance_ratio: float
    safe_pct: float
    overlap: str


# Seleccionados de la Tabla 1 del artículo: dos por nivel de traslape.
DATASETS: dict[str, DatasetInfo] = {
    d.name: d
    for d in (
        DatasetInfo("new-thyroid2", 215, 5, 5.14, 60.00, "low"),
        DatasetInfo("ecoli4", 336, 7, 15.80, 70.00, "low"),
        DatasetInfo("pima", 768, 8, 1.87, 32.09, "medium"),
        DatasetInfo("ecoli3", 336, 7, 8.60, 28.57, "medium"),
        DatasetInfo("haberman", 306, 3, 2.78, 9.88, "high"),
        DatasetInfo("yeast4", 1484, 8, 28.10, 5.88, "high"),
    )
}

POSITIVE_TOKENS = {"positive", "1", "yes", "true"}


def parse_keel_dat(text: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Interpreta el contenido de un archivo ``.dat`` de KEEL con atributos numéricos.

    Returns
    -------
    X : array (n, d) de floats
    y : array (n,) con 1 = positive (minoritaria) y 0 = negative
    feature_names : nombres de los atributos de entrada
    """
    attributes: list[str] = []
    output_name: str | None = None
    rows: list[list[str]] = []
    in_data = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        lower = line.lower()
        if in_data:
            rows.append([v.strip() for v in line.split(",")])
        elif lower.startswith("@attribute"):
            attributes.append(line.split()[1].split("{")[0].split("[")[0])
        elif lower.startswith("@output"):
            output_name = line.split(maxsplit=1)[1].strip()
        elif lower.startswith("@data"):
            in_data = True

    if not rows:
        raise ValueError("El archivo no contiene la sección @data o está vacío.")

    # Si no hay @output, KEEL coloca la clase en la última columna.
    data = np.array(rows, dtype=object)
    target_pos = attributes.index(output_name) if output_name in attributes else data.shape[1] - 1
    labels = np.char.lower(data[:, target_pos].astype(str))
    features = np.delete(data, target_pos, axis=1)
    feature_names = [a for i, a in enumerate(attributes) if i != target_pos]

    try:
        X = features.astype(float)
    except ValueError as exc:
        raise ValueError("Se encontraron atributos no numéricos; no están soportados.") from exc
    y = np.isin(labels, list(POSITIVE_TOKENS)).astype(int)
    return X, y, feature_names


def load_keel_dataset(name: str, data_dir: Path = KEEL_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Carga un dataset de KEEL por nombre (busca ``<name>.dat`` en ``data_dir``)."""
    path = Path(data_dir) / f"{name}.dat"
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}. Consulte data/raw/keel/README.md para descargarlo."
        )
    X, y, _ = parse_keel_dat(path.read_text(encoding="utf-8", errors="replace"))
    return X, y
