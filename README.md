# ¿Dónde genera LEAO sus ejemplos sintéticos?

Replicación y análisis espacial de **LEAO** (*Local Entropy-Adversarial Oversampling*), un método de sobremuestreo para clasificación desbalanceada propuesto en:

> L. Tao, *Local entropy-adversarial oversampling for imbalanced datasets*, Neurocomputing 661 (2026) 131959. https://doi.org/10.1016/j.neucom.2025.131959

**Objetivo:** verificar, con una implementación propia, si LEAO genera sus ejemplos sintéticos en mejores lugares que SMOTE (sin invadir la zona de la clase mayoritaria) y si eso se traduce en un mejor desempeño de clasificación.

Proyecto de la materia *Análisis de Patrones* — Maestría, Benemérita Universidad Autónoma de Puebla (BUAP).
Autor: Alfonso Pérez García.

- Artículo resultante: [articulo/main.pdf](articulo/main.pdf) (fuente en [articulo/main.tex](articulo/main.tex))
- Plan del proyecto: [Plan/plan_proyecto.md](Plan/plan_proyecto.md)
- Bitácora de avances y hallazgos: [Plan/bitacora.md](Plan/bitacora.md)
- Explicación detallada del artículo original: [referencias/articulo_original/LEAO_explicado.md](referencias/articulo_original/LEAO_explicado.md)

## Resultados principales

Comparación de LEAO con SMOTE y Borderline-SMOTE en tres escenarios 2D con traslape controlado y en seis datasets de KEEL (SVM y Random Forest, validación cruzada estratificada 5×3):

- **Los pesos por entropía funcionan como se describe:** el 69 % de los sintéticos de LEAO queda junto a minoritarios de entropía alta, contra el 47 % de SMOTE.
- **LEAO no invade menos la zona mayoritaria:** 13.9 % de invasión contra 11.8 % de SMOTE. Sin la parada aleatoria (`stop_prob = 0`) la invasión sube a 19.9 %.
- **Explicación analítica:** la curva de equilibrio `L = 0` queda más cerca del vecino mayoritario que de la semilla siempre que la semilla tenga más entropía, lo que ocurre en el 67 % de los pares.
- **Desempeño:** con los parámetros recomendados la optimización da en promedio dos pasos, y el desempeño de LEAO no se distingue estadísticamente del de SMOTE (Friedman + Holm).

Las tablas completas están en [results/tables/](results/tables/) y las figuras en [results/figures/](results/figures/).

## Estructura

```text
.
├── Plan/                     Plan del proyecto y bitácora
├── referencias/
│   └── articulo_original/    Explicación del artículo de LEAO y sus figuras
├── src/leao_replica/         Paquete de Python (código reutilizable)
│   ├── config.py             Rutas, semilla y parámetros por defecto
│   ├── probability.py        Estimación de p(x) y entropía local (Ec. 1)
│   ├── leao.py               Implementación de LEAO (Ecs. 2–6, Algoritmo 1)
│   ├── placement.py          Métricas de ubicación de los sintéticos
│   ├── synthetic_data.py     Escenarios 2D con traslape controlado
│   ├── datasets.py           Cargador de datasets de KEEL
│   ├── evaluation.py         Métricas de desempeño (AUC, G-mean, F-measure)
│   ├── stats.py              Rankings, Friedman y Holm
│   ├── experiment.py         Protocolo de validación cruzada común a los experimentos
│   └── plotting.py           Estilo y utilidades de figuras
├── scripts/                  Experimentos ejecutables, numerados por orden
├── tests/                    Pruebas automáticas (pytest)
├── data/raw/keel/            Datasets de KEEL (no se versionan; ver su README)
├── results/
│   ├── figures/              Figuras en PNG y PDF
│   ├── tables/               Tablas en CSV
│   └── logs/                 Registros de ejecución (no se versionan)
├── articulo/                 Artículo en LaTeX (main.tex, referencias.bib, main.pdf)
└── diapositivas/             Guiones de la presentación, explicación sencilla e imágenes
```

### Scripts

| Script | Qué hace |
|---|---|
| `01_verificacion_2d.py` | Verifica LEAO en datos sintéticos 2D (mapa de entropía, función adversarial, comparación con SMOTE). |
| `02_experimento_principal.py` | Experimento principal con KEEL: Original, SMOTE, Borderline-SMOTE y LEAO con SVM y RF. |
| `03_ablacion_stop_prob.py` | Ablación de la parada aleatoria (`stop_prob`) de LEAO. |
| `04_figuras_articulo.py` | Figuras finales y análisis de invasión vs. AUC (requiere 02 y 03). |
| `05_analisis_equilibrio.py` | Ubicación de la curva de equilibrio `L = 0` en cada par semilla–vecino mayoritario. |
| `06_esquema_equilibrio.py` | Figura didáctica del equilibrio para la presentación. |

## Instalación

Requiere Python 3.11 o superior.

```bash
git clone https://github.com/i-Alfonso/leaoProject.git
cd leaoProject
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Las versiones exactas usadas en los experimentos están en [requirements-lock.txt](requirements-lock.txt).

### Datos

Los datasets de KEEL no se incluyen en el repositorio. Las instrucciones para descargarlos y verificarlos están en [data/raw/keel/README.md](data/raw/keel/README.md). Solo los necesita `02_experimento_principal.py` (y los scripts que dependen de sus resultados).

## Uso

```bash
# Pruebas automáticas
.venv/bin/python -m pytest

# Estilo de código
.venv/bin/ruff check src scripts tests
.venv/bin/ruff format src scripts tests

# Experimentos
.venv/bin/python scripts/01_verificacion_2d.py
.venv/bin/python scripts/02_experimento_principal.py   # requiere los datos de KEEL
.venv/bin/python scripts/03_ablacion_stop_prob.py
.venv/bin/python scripts/04_figuras_articulo.py        # requiere 02 y 03
.venv/bin/python scripts/05_analisis_equilibrio.py
.venv/bin/python scripts/06_esquema_equilibrio.py      # figura didáctica para la presentación

# Artículo (requiere una distribución de LaTeX con latexmk)
cd articulo && latexmk -pdf main.tex
```

Ejemplo de uso de LEAO en código propio:

```python
from leao_replica import LEAO

sampler = LEAO(random_state=42)
X_res, y_res = sampler.fit_resample(X, y)

sampler.synthetic_samples_   # instancias generadas
sampler.stop_reasons_        # por qué se detuvo cada una
```

`LEAO` sigue la interfaz `fit_resample` de imbalanced-learn, por lo que funciona dentro de `imblearn.pipeline.Pipeline`.

## Convenciones

- Código e identificadores en inglés; documentación, comentarios y figuras en español.
- Todo resultado se genera con un script de `scripts/` y semilla fija (`config.RANDOM_SEED = 42`).
- Las figuras se guardan en PNG (revisión) y PDF (artículo).
- Ningún resultado se edita a mano: si cambia algo, se vuelve a ejecutar el script.

## Nota sobre el artículo original

El PDF del artículo de Tao (2026) y su transcripción completa no se incluyen en el repositorio por derechos de autor de la editorial. Puede consultarse en su DOI: https://doi.org/10.1016/j.neucom.2025.131959
