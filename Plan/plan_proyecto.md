# Plan del proyecto: Artículo sobre LEAO

**Artículo base:** L. Tao, *Local entropy-adversarial oversampling for imbalanced datasets*, Neurocomputing 661 (2026) 131959.
**Material de referencia:** [../referencias/articulo_original/](../referencias/articulo_original/) (PDF, transcripción y figuras)
**Bitácora de avances y hallazgos:** [bitacora.md](bitacora.md)

**Extensión objetivo:** 8 páginas (dos columnas, formato IEEE) · **Esfuerzo:** 18 a 22 horas · **Duración:** 3 a 4 semanas

---

## 1. Objetivo

### 1.1. Objetivo principal

> **Verificar, con una implementación propia, si LEAO realmente genera sus ejemplos sintéticos en mejores lugares que SMOTE (sin invadir la zona de la clase mayoritaria) y si eso se traduce en un mejor desempeño de clasificación.**

El artículo original afirma que LEAO coloca los puntos nuevos "cerca de la frontera sin cruzarla" y "en las zonas difíciles", pero solo lo muestra con figuras. Nuestro aporte es **medirlo con números**.

### 1.2. Objetivos específicos

1. Implementar LEAO a partir del artículo y documentar las decisiones necesarias donde la descripción es incompleta.
2. Comparar el desempeño de LEAO contra SMOTE y Borderline-SMOTE en un conjunto reducido de datasets.
3. Medir dónde coloca cada método sus ejemplos sintéticos y relacionarlo con el desempeño.

### 1.3. Título tentativo

*"¿Dónde genera LEAO sus ejemplos sintéticos? Replicación y análisis espacial de un método de sobremuestreo basado en entropía"*

---

## 2. Preguntas de investigación e hipótesis

| ID | Pregunta | Hipótesis (lo que afirma el artículo original) |
|---|---|---|
| **P1** | ¿LEAO supera a SMOTE y Borderline-SMOTE en AUC, G-mean y F-measure? | LEAO obtiene el mejor ranking promedio. |
| **P2** | ¿Los puntos de LEAO invaden menos la zona mayoritaria? | LEAO tiene menor invasión y menos sintéticos de tipo *rare/outlier*. |
| **P3** | ¿Una mejor ubicación explica un mejor desempeño? | Donde LEAO invade menos que SMOTE, gana más AUC. |

Cualquier resultado (confirmar o refutar) es reportable.

---

## 3. Alcance

| Elemento | Qué se usa |
|---|---|
| Métodos | Sin balancear, SMOTE, Borderline-SMOTE y LEAO |
| Clasificadores | SVM (`SVC`, kernel RBF) y Random Forest, con parámetros por defecto de scikit-learn |
| Métricas de desempeño | AUC, G-mean y F-measure de la clase minoritaria |
| Métricas de ubicación | Invasión, tipo de instancia y entropía de origen (sección 6) |
| Datos sintéticos | 3 escenarios 2D: traslape bajo, medio y alto |
| Datos reales | 6 datasets de KEEL (sección 4.2) |
| Validación | 5 particiones estratificadas, repetidas 3 veces |
| Parámetros de LEAO | Los del artículo: `n_iters=50`, `α=1`, `k=3`, `stop_prob=0.3`, Bagging |

**Fuera de alcance:** multiclase, datasets grandes, búsqueda de hiperparámetros, métodos sin código público (NCLO, ASRDO, NCLWO, MLOS, ENU, FW-SMOTE).

---

## 4. Datos

### 4.1. Escenarios 2D (`src/leao_replica/synthetic_data.py`)

- Clase mayoritaria: gaussiana estándar centrada en el origen (500 puntos).
- Clase minoritaria: 3 subgrupos gaussianos (desviación 0.35), razón de desbalance 10:1 (50 puntos).
- El traslape se controla con la distancia de los subgrupos al origen: 3.2 (bajo), 2.0 (medio) y 1.1 (alto).
- Todo se estandariza antes de aplicar los métodos, igual que con los datos reales.

### 4.2. Datasets reales (`src/leao_replica/datasets.py`)

Tomados de la Tabla 1 del artículo original; dos por nivel de traslape según el porcentaje de minoritarios *safe*:

| Dataset | Instancias | Atributos | IR | safe (%) | Traslape |
|---|---|---|---|---|---|
| new-thyroid2 | 215 | 5 | 5.14 | 60.00 | Bajo |
| ecoli4 | 336 | 7 | 15.8 | 70.00 | Bajo |
| pima | 768 | 8 | 1.87 | 32.09 | Medio |
| ecoli3 | 336 | 7 | 8.6 | 28.57 | Medio |
| haberman | 306 | 3 | 2.78 | 9.88 | Alto |
| yeast4 | 1484 | 8 | 28.1 | 5.88 | Alto |

Instrucciones de descarga: [../data/raw/keel/README.md](../data/raw/keel/README.md).

---

## 5. Implementación de LEAO (`src/leao_replica/leao.py`)

### 5.1. Correspondencia con el artículo

| Artículo | Código |
|---|---|
| Ec. (1) entropía local | `probability.binary_entropy`, `probability.estimate_minority_probability` |
| Ec. (2) función adversarial | `leao.adversarial_objective` |
| Ec. (3) gradiente | `leao.adversarial_gradient` (verificado con diferencias finitas en las pruebas) |
| Ec. (4) actualización | `LEAO._optimize` |
| Ec. (5) pesos | `leao.entropy_weights` |
| Ec. (6) sintéticos por semilla | `leao.allocate_counts` |
| Algoritmo 1 | `LEAO.fit_resample` |

### 5.2. Decisiones de implementación

| # | Punto | Lo que dice el artículo | Decisión |
|---|---|---|---|
| D1 | Signo de la entropía | Sin signo negativo | Entropía binaria estándar: $-[p\log p + (1-p)\log(1-p)]$ |
| D2 | Estimación de `p(x)` | "Bagging" | Bagging de 50 árboles con predicciones *out-of-bag* |
| D3 | `ε` | No se da | $10^{-6}$, usado para recortar `p` a $[\epsilon, 1-\epsilon]$ |
| D4 | Primera iteración | División entre cero en la Ec. 3 | Perturbación inicial de $10^{-3}$ desviaciones estándar, nula en atributos constantes |
| D5 | Fin antes de `L ≤ 0` | No se define | Se toma la posición actual |
| D6 | Momento de evaluar `L` | Ambiguo | Después de actualizar, en $x^{t+1}$ |
| D7 | Parada aleatoria | "break with probability stop_prob" dentro del bucle | Se evalúa al inicio de cada iteración, como en el Algoritmo 1 |
| D8 | Paso `η` | "Aleatorio", sin rango | Uniforme en [0.01, 0.5] por sintético |
| D9 | Vecinos mayoritarios | Métrica no especificada | Mahalanobis, coherente con el resto del método |
| D10 | Covarianza `S` | De todos los datos | Solo con los datos de entrenamiento, regularizada ($S + 10^{-6} I$) |
| D11 | Redondeo de `N(x)` | No se da | Mayor residuo, para que el total sea exactamente $\lvert X_{maj}\rvert - \lvert X_{min}\rvert$ |
| D12 | `X'_maj` (línea 29) | No se explica | `X_maj` sin cambios: el texto dice que LEAO no elimina datos |

---

## 6. Métricas

### 6.1. Desempeño (`scripts/02_...`, por implementar)

Calculadas sobre la partición de prueba, con la clase minoritaria como positiva:

- **AUC:** área bajo la curva ROC, con los puntajes de `predict_proba` (RF) y `decision_function` (SVM).
- **G-mean:** $\sqrt{TPR \cdot TNR}$.
- **F-measure:** $F_1$ de la clase minoritaria.

### 6.2. Ubicación (`src/leao_replica/placement.py`)

Calculadas contra los datos **originales** de entrenamiento, con $k = 5$ vecinos:

| Métrica | Definición |
|---|---|
| **Invasión** | % de sintéticos con al menos 4 de sus 5 vecinos reales en la clase mayoritaria |
| **Tipo de instancia** | Napierala y Stefanowski: 0–1 vecinos mayoritarios = *safe*, 2–3 = *borderline*, 4 = *rare*, 5 = *outlier* |
| **Entropía de origen** | % de sintéticos cuyo minoritario original más cercano tiene entropía baja ($< \ln 2/3$), media o alta ($\geq 2\ln 2/3$) |

Además, solo para LEAO: proporción de sintéticos detenidos por equilibrio, por parada aleatoria o por límite de iteraciones; pasos dados; y desplazamiento promedio respecto a la semilla.

---

## 7. Protocolo experimental

Para cada dataset, repetición (3) y partición (5):

1. Dividir en entrenamiento y prueba con `StratifiedKFold(n_splits=5, shuffle=True)`; semilla = 42 + número de repetición.
2. Ajustar `StandardScaler` **solo con entrenamiento** y transformar ambas partes.
3. Aplicar el método de sobremuestreo **solo a entrenamiento**.
4. Calcular las métricas de ubicación de los sintéticos (contra el entrenamiento original).
5. Entrenar SVM y RF con el entrenamiento sobremuestreado.
6. Calcular AUC, G-mean y F-measure sobre la prueba.
7. Guardar una fila por (dataset, repetición, partición, método, clasificador) en un CSV.

**Análisis estadístico:** promedio y desviación por dataset; ranking promedio de cada método por clasificador y métrica (como la Tabla 2 del artículo). Con solo 6 datasets, las pruebas de Friedman y Holm tienen poca potencia; se reportan como descriptivas.

---

## 8. Fases y tareas

Estado: ✅ terminado · 🔄 en curso · ⏳ pendiente · ⛔ bloqueado

### Fase 0. Organización del proyecto ✅

- [x] Estructura de carpetas, `pyproject.toml`, `.gitignore`, `README.md`
- [x] Entorno virtual con dependencias
- [x] Material del artículo original movido a `referencias/`

### Fase 1. Implementación ✅

- [x] `probability.py`: entropía y estimación de `p(x)` (Bagging OOB, KNN, logística, NB)
- [x] `leao.py`: LEAO completo y vectorizado, compatible con imbalanced-learn
- [x] `placement.py`: métricas de ubicación
- [x] `synthetic_data.py`: escenarios 2D
- [x] `datasets.py`: cargador de KEEL
- [x] Pruebas automáticas (32), incluida la verificación numérica del gradiente

### Fase 2. Verificación en 2D ✅

- [x] `scripts/01_verificacion_2d.py`
- [x] Figura del mapa de entropía (equivalente a la Fig. 2 del artículo)
- [x] Figura de la función adversarial con trayectorias (equivalente a la Fig. 3)
- [x] Figura comparativa 3 niveles × 4 métodos (equivalente a las Figs. 1 y 4)
- [x] Tablas `ubicacion_2d.csv` y `leao_paradas_2d.csv`
- [x] Primeros hallazgos registrados en la bitácora

### Fase 3. Datos reales ✅

- [x] Descargar los 6 datasets de KEEL (descarga manual a `DataSets/`, extraídos en `data/raw/keel/`)
- [x] Verificar contra la Tabla 1 del artículo: instancias, atributos, IR y % *safe* coinciden exactamente

### Fase 4. Experimento principal ✅

- [x] `evaluation.py` y `stats.py`, con pruebas
- [x] `scripts/02_experimento_principal.py` con el protocolo de la sección 7
- [x] Tabla de desempeño (P1) y rankings promedio (`exp_rankings.csv`, `exp_desempeno_resumen.csv`)
- [x] Tabla de ubicación en datos reales (P2) (`exp_ubicacion_resumen.csv`)
- [x] Tabla de tiempos de ejecución (`exp_tiempos.csv`)
- [x] Corregido el manejo de atributos constantes en la perturbación inicial (ver bitácora)

### Fase 5. Análisis y figuras finales ✅

- [x] `src/leao_replica/experiment.py`: infraestructura común de experimentos (resultados idénticos a los anteriores)
- [x] `scripts/03_ablacion_stop_prob.py`: efecto de `stop_prob` ∈ {0, 0.1, 0.3, 0.5}
- [x] `scripts/04_figuras_articulo.py`
- [x] Figura de invasión por método y dataset, y tipos de sintéticos
- [x] Figura de invasión contra ganancia de desempeño (P3) y tabla de correlaciones
- [x] Figura del efecto de `stop_prob`

### Fase 6. Redacción 🔄

- [x] Plantilla IEEE de dos columnas en `articulo/` (LaTeX, `main.tex` + `referencias.bib`)
- [x] Marco teórico, método y metodología
- [x] Resultados, discusión y conclusiones (primer borrador completo, 8 páginas)
- [x] Análisis extra para la discusión: posición del equilibrio `L = 0` (`scripts/05_analisis_equilibrio.py`, Tabla VII)
- [ ] Revisión del autor: nombre, correo, redacción y formato que pida el profesor

---

## 9. Figuras y tablas del artículo

| # | Contenido | Archivo | Estado |
|---|---|---|---|
| Fig. 1 | Mapa de entropía en 2D | `results/figures/fig_entropia_2d` | ✅ |
| Fig. 2 | Función adversarial y trayectorias | `results/figures/fig_funcion_adversarial` | ✅ |
| Fig. 3 | Comparación 2D: 3 niveles × 4 métodos | `results/figures/fig_comparacion_2d` | ✅ |
| Fig. 4 | Invasión por método y dataset; tipos de sintéticos | `results/figures/fig_invasion_real` | ✅ |
| Fig. 5 | Invasión contra ganancia de desempeño (P3) | `results/figures/fig_p3_invasion_vs_auc` | ✅ |
| Fig. 6 | Efecto de `stop_prob` | `results/figures/fig_ablacion_stop_prob` | ✅ |
| Tabla 1 | Datasets | sección 4.2 de este plan | ✅ |
| Tabla 2 | Decisiones de implementación | sección 5.2 de este plan | ✅ |
| Tabla 3 | AUC, G-mean y F-measure; rankings y Holm | `exp_desempeno_resumen.csv`, `exp_rankings.csv` | ✅ |
| Tabla 4 | Métricas de ubicación (2D y reales) | `ubicacion_2d.csv`, `exp_ubicacion_resumen.csv` | ✅ |
| Tabla 5 | Comportamiento de la optimización de LEAO y tiempos | `leao_paradas_2d.csv`, `exp_leao_optim_resumen.csv`, `exp_tiempos.csv` | ✅ |

---

## 10. Estructura del artículo y reparto de páginas

| Sección | Contenido | Páginas |
|---|---|---|
| **Resumen** | Objetivo, método y hallazgos principales | ¼ |
| **1. Introducción** | Desbalance y traslape, motivación, objetivo y contribuciones | ¾ |
| **2. Marco teórico** | Desbalance; SMOTE y Borderline-SMOTE; traslape; tipos de instancias; entropía; Mahalanobis | 1¼ |
| **3. El método LEAO** | Tres ideas del método, ecuaciones, Tabla 2 de decisiones, Figs. 1 y 2 | 1¾ |
| **4. Metodología** | Datos (Tabla 1), escenarios 2D, protocolo, clasificadores y métricas | 1 |
| **5. Resultados** | Desempeño (Tabla 3), 2D (Fig. 3), ubicación real (Fig. 4, Tabla 4), ubicación contra desempeño (Fig. 5), optimización y efecto de `stop_prob` (Tabla 5, Fig. 6) | 2½ |
| **6. Discusión** | Qué se confirma, qué no, dificultades de replicación y limitaciones | ½ |
| **7. Conclusiones** | Respuestas a P1–P3 y trabajo futuro | ¼ |
| **Referencias** | 15 a 20 referencias | ½ |
| | **Total** | **8½** |

**Ajuste de extensión:** el análisis de `stop_prob` ya está incluido (½ página). Si sobra, recortar el marco teórico o dejar una sola figura 2D.

---

## 11. Calendario

| Semana | Fases | Horas |
|---|---|---|
| 1 | Fases 0, 1, 2 y 3 (✅) | 5–6 |
| 2 | Fases 4 y 5 | 4–5 |
| 3 | Fase 6: marco teórico, método y metodología | 4–5 |
| 3–4 | Fase 6: resultados, discusión, conclusiones y revisión | 5–6 |
| | **Total** | **18–22 h** |

---

## 12. Riesgos

| Riesgo | Plan B |
|---|---|
| El sitio de KEEL sigue sin certificado válido | Descarga manual desde el navegador. Si no es posible, usar los mismos datasets desde un espejo público y documentarlo. |
| LEAO no supera a SMOTE | Es un resultado válido; el análisis de ubicación ayuda a explicarlo. |
| Los resultados dependen mucho del rango de `η` | Reportarlo como limitación y, si hay tiempo, mostrar el efecto con 2 o 3 rangos. |
| Falta tiempo | Quitar RF y dejar solo SVM. El análisis de ubicación no se recorta. |

---

## 13. Convenciones de trabajo

- Código en `src/leao_replica/` (reutilizable y con pruebas) y experimentos en `scripts/` (numerados por orden de ejecución).
- Ningún número del artículo se copia a mano: todo sale de `results/tables/`.
- Semilla fija (`config.RANDOM_SEED = 42`) en todos los experimentos.
- Antes de dar por buena una fase: `pytest` y `ruff check` sin errores.
- Cada hallazgo se anota en la [bitácora](bitacora.md) con fecha y archivo de origen.
