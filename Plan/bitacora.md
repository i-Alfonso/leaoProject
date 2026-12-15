# Bitácora del proyecto

Registro de avances, decisiones y hallazgos. Las entradas más recientes van arriba.

---

## 2026-11-28 — Fase 6: primer borrador del artículo

### Avances

- Artículo en LaTeX (plantilla IEEE de conferencia, dos columnas) en `articulo/main.tex`, con 22 referencias en `articulo/referencias.bib`. Compila con `latexmk -pdf main.tex` y ocupa **8 páginas**.
- Usa las 6 figuras de `results/figures/` directamente (PDF) y 7 tablas con los números de `results/tables/`.
- Nombre y correo del autor quedan como marcadores `[Nombre del autor]` y `[correo electrónico]`.

### H6. El equilibrio `L = 0` queda del lado mayoritario

Fuente: `scripts/05_analisis_equilibrio.py`, `exp_equilibrio.csv`.

`L(x) = 0` equivale a `d_M(x, x_min) − d_M(x, x_maj) = c`, con `c = ln(H_min / H_maj) / α`. Si la semilla tiene más entropía que su vecino (`c > 0`), el equilibrio queda más allá del punto medio, del lado del vecino mayoritario. Si `c ≥ D = d_M(x_min, x_maj)`, el equilibrio no existe (desigualdad del triángulo) y `L > 0` en todo el espacio.

| Dataset | c > 0 | Sin equilibrio | Posición mediana (0.5 = punto medio, 1 = vecino) |
|---|---|---|---|
| new-thyroid2 | 76.6 % | 50.8 % | 0.91 |
| ecoli4 | 89.6 % | 74.1 % | 1.00 |
| pima | 57.1 % | 8.6 % | 0.51 |
| ecoli3 | 54.0 % | 17.3 % | 0.54 |
| haberman | 61.1 % | 19.4 % | 0.54 |
| yeast4 | 61.8 % | 24.3 % | 0.56 |
| **Promedio** | **66.7 %** | **32.4 %** | 0.68 |

- Explica H5 (más optimización → más invasión) y por qué ecoli4 casi nunca alcanza el equilibrio (1 %).
- El descenso de gradiente mueve el punto **lejos de la semilla y hacia el vecino mayoritario**; lo único que lo detiene es llegar a `L = 0`.

---

## 2026-11-28 — Análisis de `stop_prob` y Fase 5: figuras finales

### Avances

- La lógica común de los experimentos se movió a `src/leao_replica/experiment.py` (con pruebas). Se comprobó que el experimento principal da **exactamente** los mismos resultados que antes del cambio.
- `scripts/03_ablacion_stop_prob.py`: LEAO con `stop_prob` ∈ {0, 0.1, 0.3, 0.5} y SMOTE de referencia, con las mismas particiones y semillas. Control: la variante 0.3 reproduce exactamente el LEAO del experimento principal.
- `scripts/04_figuras_articulo.py`: figuras `fig_invasion_real`, `fig_p3_invasion_vs_auc` y `fig_ablacion_stop_prob`, y tabla `exp_p3_correlacion.csv`.
- 43 pruebas pasan.

### H5. La optimización de LEAO es lo que empuja los puntos hacia la zona mayoritaria

Fuente: `abl_resumen.csv`, `fig_ablacion_stop_prob`. Promedio sobre los 6 datasets.

| stop_prob | Invasión | Outliers | Equilibrio | Límite de iteraciones | Sin moverse | Pasos | Desplazamiento | G-mean SVM | G-mean RF |
|---|---|---|---|---|---|---|---|---|---|
| 0 | **19.9 %** | 4.3 % | 44.6 % | 55.4 % | 0 % | 31.7 | 1.07 | **0.821** | 0.714 |
| 0.1 | 16.1 % | 1.6 % | 24.5 % | 0.2 % | 9.8 % | 6.8 | 0.54 | 0.811 | 0.713 |
| 0.3 (artículo) | 13.9 % | 0.5 % | 12.1 % | 0 % | 29.5 % | 2.1 | 0.28 | 0.804 | 0.712 |
| 0.5 | 13.0 % | 0.2 % | 6.5 % | 0 % | 49.4 % | 0.9 | 0.16 | 0.799 | 0.711 |
| SMOTE | 11.8 % | 0.7 % | — | — | — | — | — | 0.798 | 0.758 |

- **La hipótesis original era la contraria:** se esperaba que, sin parada aleatoria, los puntos llegaran al equilibrio y quedaran mejor ubicados. Ocurre lo opuesto: cuanto más se optimiza, más invaden. La parada aleatoria no perjudica a LEAO; lo **frena**.
- *Explicación:* minimizar `L` aleja el punto de su semilla y lo acerca al vecino mayoritario hasta que `L = 0`. En zonas de traslape (justo donde LEAO pone sus semillas), esa curva de equilibrio queda dentro del territorio mayoritario. "No cruzar `L = 0`" no equivale a "no cruzar la frontera entre clases".
- Incluso sin parada aleatoria, el 55 % de los puntos agota las 50 iteraciones sin alcanzar el equilibrio: son los que salen en dirección contraria al vecino mayoritario (H2) y se alejan. Por eso los *outliers* suben al 4.3 %.
- **Efecto en el desempeño:** con SVM, más optimización sube ligeramente el G-mean (0.80 → 0.82), porque puntos más agresivos en la frontera aumentan la sensibilidad. Con RF no cambia y sigue por debajo de SMOTE (0.71 contra 0.76).
- La recomendación del artículo (`stop_prob = 0.3`) es razonable en la práctica, pero por una razón distinta a la que da: funciona porque **limita** la optimización.

### P3. La ubicación no explica el desempeño

Fuente: `exp_p3_correlacion.csv`, `fig_p3_invasion_vs_auc`. Diferencias LEAO − SMOTE en 90 particiones.

| Clasificador | Métrica | ρ de Spearman | p | Δ invasión media | Δ métrica media |
|---|---|---|---|---|---|
| SVM | AUC | 0.09 | 0.39 | +2.1 pp | +0.001 |
| SVM | G-mean | 0.12 | 0.26 | +2.1 pp | +0.006 |
| RF | AUC | 0.05 | 0.64 | +2.1 pp | −0.002 |
| RF | G-mean | 0.11 | 0.29 | +2.1 pp | −0.046 |

- LEAO invade más que SMOTE en el 66 % de las particiones.
- No hay correlación significativa entre invadir más y rendir mejor o peor. Las diferencias de desempeño parecen depender sobre todo del dataset y del clasificador (yeast4 y haberman concentran la variación).
- **Respuesta a P3:** no. En estos datos, las diferencias de ubicación entre LEAO y SMOTE son pequeñas (≈2 pp) y no se traducen en diferencias de desempeño.

### Conclusión de trabajo (para el artículo)

1. El mecanismo de pesos por entropía funciona como se describe: LEAO concentra sus sintéticos en la frontera.
2. El mecanismo adversarial no evita la invasión de la zona mayoritaria; cuanto más actúa, más invade.
3. Con los parámetros recomendados, la optimización casi no actúa (≈2 pasos), y LEAO rinde de forma comparable a SMOTE, sin la superioridad que reporta el artículo.

---

## 2026-11-28 — Fase 4: experimento principal

### Avances

- Nuevos módulos con pruebas: `evaluation.py` (AUC, G-mean, F-measure) y `stats.py` (rankings, Friedman, Holm). 41 pruebas pasan.
- `scripts/02_experimento_principal.py`: 6 datasets × 3 repeticiones × 5 particiones × 4 métodos × 2 clasificadores. Corre en unos 7 s en paralelo.
- Resultados en `results/tables/exp_*.csv`.

### Error encontrado y corregido

En la primera corrida, los sintéticos de LEAO en ecoli3 y ecoli4 se alejaban en promedio 8–9 desviaciones de su semilla (hasta 209). **Causa:** el atributo `chg` de ecoli vale 1.0 en un solo ejemplo; cuando ese ejemplo cae en prueba, el atributo queda constante en entrenamiento. Nuestra perturbación inicial (D4) movía los puntos en esa dirección sin varianza y, como `S⁻¹` es enorme ahí, el gradiente los lanzaba lejos. **Corrección:** la perturbación es nula en atributos constantes. Se agregó una prueba de regresión. Los resultados de abajo ya son los corregidos.

*Para la discusión:* aunque el error era nuestro, muestra una fragilidad real del método tal como está escrito. El gradiente de la Ec. 3 multiplica por `S⁻¹`, así que en direcciones de varianza casi nula los pasos se vuelven enormes. El artículo no menciona regularización ni manejo de atributos casi constantes.

### Resultados

**P1. Desempeño: LEAO no supera claramente a SMOTE.**

Ranking promedio (1 = mejor; fuente: `exp_rankings.csv`):

| Clasificador | Métrica | Original | SMOTE | Borderline | LEAO |
|---|---|---|---|---|---|
| SVM | AUC | 2.00 | 2.17 | 3.83 | **2.00** |
| SVM | G-mean | 3.67 | 2.25 | 2.42 | **1.67** |
| SVM | F-measure | 3.00 | 2.42 | **2.08** | 2.50 |
| RF | AUC | 2.17 | **2.00** | 3.50 | 2.33 |
| RF | G-mean | 3.50 | **1.67** | 2.83 | 2.00 |
| RF | F-measure | 3.33 | **1.50** | 3.17 | 2.00 |

- Con SVM, LEAO queda primero en G-mean y empatado en AUC. Con RF, SMOTE es el mejor en las tres métricas.
- Las diferencias promedio entre los tres métodos de sobremuestreo son muy pequeñas: AUC dentro de ±0.01.
- Holm (control = LEAO) solo es significativo contra Borderline-SMOTE en AUC con SVM (p = 0.042) y contra Original en G-mean con SVM (p = 0.022). **Contra SMOTE nunca es significativo** (p ≥ 0.50).
- Con 6 datasets la potencia estadística es baja; los resultados deben leerse como descriptivos.
- **No se reproduce** la superioridad clara de LEAO de la Tabla 2 del artículo.

**P2. Ubicación: LEAO invade un poco más que SMOTE, no menos.**

Promedio sobre los 6 datasets (fuente: `exp_ubicacion_resumen.csv`):

| Métrica | SMOTE | Borderline | LEAO |
|---|---|---|---|
| Invasión (≥4 de 5 vecinos mayoritarios) | 11.8 % | 12.0 % | **13.9 %** |
| Sintéticos *safe* | 47.7 % | 30.3 % | 38.1 % |
| Sintéticos junto a minoritarios de entropía alta | 47.3 % | 56.2 % | **69.4 %** |

- LEAO invade más que SMOTE en 4 de 6 datasets (ecoli3, ecoli4, pima, new-thyroid2) y casi igual en los otros 2.
- Se confirma lo visto en 2D (H3 y H4): LEAO concentra sus sintéticos en la frontera, como dice el artículo, pero eso **no** reduce la invasión; la aumenta ligeramente.

**Optimización de LEAO en datos reales** (fuente: `exp_leao_optim_resumen.csv`): se confirma H1.

- Parada aleatoria: entre el 76 % y el 99 % de los sintéticos.
- Equilibrio `L ≤ 0` alcanzado: solo entre el 1 % y el 24 %.
- Entre el 28 % y el 31 % no da ningún paso (quedan sobre su semilla).
- Pasos promedio: 1.7 a 2.4. Desplazamiento promedio: 0.22 a 0.31 desviaciones estándar.

**Tiempo:** LEAO tarda unos 0.1 s por partición, contra unos 0.003 s de SMOTE (≈ 40 veces más), sobre todo por el Bagging que estima `p(x)`.

### Pendiente

- Fase 5: figuras de invasión y de invasión contra ganancia de AUC (P3).

---

## 2026-11-28 — Fase 3: datos reales

- Los 6 datasets se descargaron a mano en `DataSets/` (zip) y se extrajeron en `data/raw/keel/`.
- `newthyroid2.dat` se renombró a `new-thyroid2.dat` para coincidir con el nombre del artículo.
- Verificación contra la Tabla 1 del artículo: **coinciden exactamente** instancias, atributos, razón de desbalance y porcentaje de minoritarios *safe*.

| Dataset | n | d | IR | safe % (nuestro, datos crudos) | safe % (artículo) |
|---|---|---|---|---|---|
| new-thyroid2 | 215 | 5 | 5.14 | 60.00 | 60.00 |
| ecoli4 | 336 | 7 | 15.80 | 70.00 | 70.00 |
| pima | 768 | 8 | 1.87 | 32.09 | 32.09 |
| ecoli3 | 336 | 7 | 8.60 | 28.57 | 28.57 |
| haberman | 306 | 3 | 2.78 | 9.88 | 9.88 |
| yeast4 | 1484 | 8 | 28.10 | 5.88 | 5.88 |

**Nota metodológica:** que el % *safe* coincida confirma que nuestra implementación de la tipología de Napierala y Stefanowski es la misma que usó el artículo, y que el artículo la calculó **sobre datos sin estandarizar**. En nuestro experimento los datos se estandarizan antes de sobremuestrear, lo que cambia ligeramente el % *safe* en new-thyroid2 (68.57), pima (29.85) y haberman (4.94). Se debe mencionar en la metodología.

---

## 2026-11-28 — Fases 0, 1 y 2: organización, implementación y verificación en 2D

### Avances

- Proyecto organizado (ver [README](../README.md)). El material del artículo original se movió a `referencias/articulo_original/`.
- LEAO implementado en `src/leao_replica/leao.py`, vectorizado y compatible con imbalanced-learn.
- 32 pruebas automáticas pasan. Entre ellas, el gradiente analítico (Ec. 3) coincide con la derivada numérica de la Ec. 2, lo que confirma que **la Ec. 3 del artículo es correcta**.
- `scripts/01_verificacion_2d.py` reproduce el equivalente de las Figs. 1–4 del artículo y calcula las métricas de ubicación.

### Bloqueo

- El sitio de KEEL tiene el certificado SSL vencido y la descarga automática falla. Hay que descargar los datasets a mano (instrucciones en `data/raw/keel/README.md`).

### Hallazgos preliminares (solo datos 2D, una semilla)

**Fuente:** `results/tables/ubicacion_2d.csv`, `results/tables/leao_paradas_2d.csv`, `results/figures/`.

**H1. La parada aleatoria domina la optimización.**
Entre el 66 % y el 92 % de los sintéticos de LEAO se detienen por la parada aleatoria (`stop_prob = 0.3`), no por alcanzar el equilibrio `L ≤ 0`. En promedio dan solo 1.6 a 2 pasos de gradiente y se alejan unas 0.18 desviaciones estándar de su semilla.

| Traslape | Equilibrio | Parada aleatoria | Pasos promedio | Desplazamiento |
|---|---|---|---|---|
| Bajo | 8 % | 92 % | 2.0 | 0.20 |
| Medio | 29 % | 71 % | 1.6 | 0.18 |
| Alto | 34 % | 66 % | 1.6 | 0.17 |

*Por qué:* como la parada se evalúa en cada iteración, la probabilidad de seguir después de `t` iteraciones es $0.7^t$. Además, el 30 % de los sintéticos se detiene **antes del primer paso**, así que quedan prácticamente encima de su semilla.

*Implicación:* en la práctica, la "búsqueda del equilibrio" que describe el artículo ocurre poco. LEAO se comporta más como un generador de ruido local alrededor de semillas elegidas por entropía.

**H2. La dirección inicial es aleatoria y algunos sintéticos se escapan.**
En `fig_funcion_adversarial`, los sintéticos parten de A en direcciones aleatorias (por la perturbación inicial). Los que van hacia B llegan a la frontera `L = 0`. Los que salen en dirección contraria **nunca alcanzan el equilibrio** y se alejan de ambas clases mientras no los detenga la parada aleatoria. Esto explica la "nube" de sintéticos alrededor de los grupos minoritarios en `fig_comparacion_2d`.

**H3. En 2D, LEAO no invade menos que SMOTE; en general invade más.**

| Traslape | SMOTE | Borderline-SMOTE | LEAO |
|---|---|---|---|
| Bajo | 0.2 % | 0.9 % | 7.8 % |
| Medio | 8.4 % | 10.9 % | 10.7 % |
| Alto | 38.9 % | 27.8 % | 47.1 % |

Esto **contradice** la afirmación central del artículo. Posible explicación: LEAO elige como semillas sobre todo los minoritarios de alta entropía (los que están en la frontera) y los mueve poco (H1), así que sus sintéticos quedan en la frontera. SMOTE, en cambio, interpola entre minoritarios y reparte los sintéticos por todo el grupo.

**H4. LEAO sí concentra sus sintéticos en zonas de alta entropía, como dice el artículo.**
Con traslape bajo, el 46 % de los sintéticos de LEAO están junto a un minoritario de entropía alta, contra el 7 % de SMOTE. El mecanismo de pesos por entropía (Ec. 5) funciona como se describe.

### Pendiente de confirmar

- Que H1–H4 se mantengan con varias semillas y en los datasets reales.
- Si la mayor invasión de LEAO perjudica o no el desempeño (P3).
- Posible análisis extra si faltan páginas: repetir la Tabla H3 con `stop_prob = 0`, para separar el efecto de la parada aleatoria del de la selección de semillas.
