# ¿Dónde genera LEAO sus ejemplos sintéticos?

Guion para la presentación del proyecto. Cada sección es una diapositiva:

- **En la diapositiva:** lo que va escrito (pocas palabras).
- **Imagen:** qué figura poner (todas están en `imagenes/`).
- **Qué decir:** la explicación en voz alta, en lenguaje sencillo.

Al final hay un glosario y preguntas que podrían hacerte, con su respuesta.

---

## Diapositiva 1. Portada

**En la diapositiva:**

- ¿Dónde genera LEAO sus ejemplos sintéticos?
- Alfonso Pérez García · Materia · BUAP · Fecha

**Qué decir:**
"Vamos a revisar un método reciente para clasificar datos desbalanceados, LEAO. Lo implementamos nosotros mismos y comprobamos si de verdad hace lo que promete."

---

## Diapositiva 2. El problema: clases desbalanceadas

**En la diapositiva:**

- En muchos problemas una clase es muy rara: fraudes, fallas, enfermedades poco comunes.
- Un clasificador normal aprende a ignorar a la clase rara.
- Ejemplo: si 95 de cada 100 casos son "sano", decir siempre "sano" da 95 % de acierto… y no detecta a ningún enfermo.

**Qué decir:**
"A la clase rara le llamamos **minoritaria** y a la común **mayoritaria**. El problema no es solo que haya pocos datos de la minoritaria; es que el modelo puede verse bien en porcentaje de acierto y aun así no servir para lo que nos importa."

---

## Diapositiva 3. La solución más usada: SMOTE

**En la diapositiva:**

- **Sobremuestreo:** inventar ejemplos nuevos de la clase minoritaria hasta equilibrar.
- **SMOTE (2002):** toma un punto minoritario y uno de sus vecinos minoritarios, y crea un punto nuevo en la línea entre ellos.
- **Su debilidad:** no mira a la otra clase, así que puede poner puntos donde no debe.

**Qué decir:**
"SMOTE es como rellenar huecos entre puntos de la misma clase. Funciona bien cuando las clases están separadas. Pero cuando se **traslapan**, es decir, cuando se mezclan en una zona, SMOTE puede meter puntos minoritarios en medio de la clase mayoritaria y confundir más al clasificador. A esos puntos mal puestos les llamamos **invasión**."

**Variante que también comparamos:** *Borderline-SMOTE*, que solo usa como semillas los puntos minoritarios que están en la frontera.

---

## Diapositiva 4. El método que estudiamos: LEAO

**En la diapositiva:**

- Propuesto por L. Tao, *Neurocomputing*, 2026.
- Promete generar puntos "en zonas separables, sin invadir la clase mayoritaria".
- Reporta que es **el mejor frente a 12 métodos** en 48 conjuntos de datos.
- Tiene tres ideas:
  1. Elegir semillas según su **entropía** (incertidumbre).
  2. Mover cada punto nuevo con una función **"adversarial"** (atracción/repulsión).
  3. Detener el movimiento al azar (**parada aleatoria**).

**Imagen:** `imagenes/original_fig3_modelo_adversarial.jpg` (figura del artículo original).

**Qué decir:**
"La promesa de LEAO es justo resolver la debilidad de SMOTE: en vez de solo interpolar, mueve cada punto nuevo para que quede del lado correcto de la frontera."

---

## Diapositiva 5. Idea 1: la entropía local

**En la diapositiva:**

- Se estima la probabilidad `p(x)` de que cada punto sea minoritario.
- **Entropía** = qué tan "dudoso" es el punto.
  - `p = 0.5` → máxima duda (frontera).
  - `p ≈ 0` o `p ≈ 1` → sin duda (zona segura).
- LEAO genera **más puntos alrededor de los minoritarios con más entropía**.

**Imagen:** `imagenes/fig_entropia_2d.png`

**Qué decir:**
"En la figura, cada círculo es más grande cuanto más dudoso es el punto. Fíjense que los círculos grandes están donde las clases se mezclan. LEAO concentra su trabajo ahí, que es donde el clasificador se equivoca."

---

## Diapositiva 6. Idea 2: la función adversarial

**En la diapositiva:**

- Para cada punto nuevo hay una **semilla A** (minoritaria) y un **vecino B** (mayoritario).
- La función `L(x)` es positiva cerca de A y negativa cerca de B.
- El punto nuevo se mueve con descenso de gradiente hasta que `L = 0` (la línea negra).
- Idea del autor: "atracción de la minoría, repulsión de la mayoría".

**Imagen:** `imagenes/fig_funcion_adversarial.png`

**Qué decir:**
"Las líneas naranjas son los caminos de los puntos nuevos. Salen de A y se detienen en la línea negra, que es el 'equilibrio'. **Detalle importante, que retomaremos:** el movimiento va *desde* la semilla *hacia* el vecino mayoritario, no al revés. Lo único que lo detiene es llegar a la línea negra. Y noten que la línea negra queda **más cerca de B que de A**."

---

## Diapositiva 7. Objetivo y preguntas

**En la diapositiva:**

> **Objetivo:** verificar, con una implementación propia, si LEAO genera sus ejemplos sintéticos en mejores lugares que SMOTE (sin invadir la zona mayoritaria) y si eso se traduce en mejor clasificación.

- **P1.** ¿LEAO clasifica mejor que SMOTE y Borderline-SMOTE?
- **P2.** ¿Los puntos de LEAO invaden menos la zona mayoritaria?
- **P3.** ¿Las diferencias de ubicación explican las diferencias de desempeño?

**Qué decir:**
"El artículo original solo midió el resultado final de clasificación. Nadie había comprobado directamente **dónde** quedan los puntos. Eso es lo que aporta este trabajo."

---

## Diapositiva 8. Qué hicimos: implementación

**En la diapositiva:**

- El artículo **no publica código** → lo programamos desde cero en Python.
- Varios detalles no estaban especificados → los resolvimos y documentamos (11 decisiones).
  - Ejemplo: la fórmula de entropía venía sin el signo negativo (errata).
  - Ejemplo: en el primer paso el gradiente divide entre cero → pequeña perturbación inicial.
- 43 pruebas automáticas, incluida la verificación numérica del gradiente.

**Qué decir:**
"Replicar un artículo no es copiar fórmulas: hay huecos que hay que llenar. Los documentamos todos. También comprobamos con derivadas numéricas que el gradiente del artículo es correcto."

**Anécdota útil:** "En dos conjuntos (ecoli3 y ecoli4) un atributo queda constante en algunas particiones. Con eso, la fórmula del método lanzaba puntos a más de 200 desviaciones estándar de su semilla. Lo corregimos, pero muestra que el método es frágil cuando un atributo casi no varía, y el artículo no lo menciona."

---

## Diapositiva 9. Qué hicimos: experimentos

**En la diapositiva:**

| | |
|---|---|
| **Datos 2D** | 3 escenarios artificiales con traslape bajo, medio y alto (para *ver* los puntos) |
| **Datos reales** | 6 conjuntos de KEEL, tomados del artículo original (2 de traslape bajo, 2 medio, 2 alto) |
| **Métodos** | Sin sobremuestreo, SMOTE, Borderline-SMOTE, LEAO |
| **Clasificadores** | SVM y Random Forest |
| **Métricas** | AUC, G-mean, F-measure |
| **Validación** | 5 particiones × 3 repeticiones = 90 particiones en total |

**Qué decir:**
"Verificamos que nuestros 6 conjuntos coinciden exactamente con los del artículo: mismo número de instancias, atributos y desbalance. Todos los métodos usan las mismas particiones y semillas, para que la comparación sea justa."

---

## Diapositiva 10. ¿Cómo medimos "dónde quedan" los puntos?

**En la diapositiva:**

- Para cada punto nuevo miramos sus **5 vecinos más cercanos** en los datos originales.
- Si **4 o 5 son mayoritarios** → el punto **invadió** la zona mayoritaria.
- **Tasa de invasión** = % de puntos nuevos que invadieron.
- También medimos cuántos puntos quedan junto a minoritarios de **entropía alta** (frontera).

**Qué decir:**
"Es la misma idea con la que el artículo clasifica sus datos (tipos *safe*, *borderline*, *rare* y *outlier*), pero aplicada a los puntos sintéticos. Así podemos medir directamente la promesa del método."

---

## Diapositiva 11. Resultado P1: desempeño

**En la diapositiva:**

| Clasificador | Métrica | Mejor ranking |
|---|---|---|
| SVM | AUC | LEAO = Original (empate) |
| SVM | G-mean | **LEAO** |
| SVM | F-measure | Borderline-SMOTE |
| RF | AUC | SMOTE |
| RF | G-mean | SMOTE |
| RF | F-measure | SMOTE |

- Diferencias de AUC entre métodos: **menos de 0.02**.
- LEAO contra SMOTE: **ninguna diferencia significativa** (Holm, p ≥ 0.50).

**Qué decir:**
"LEAO es competitivo, a la par de SMOTE, pero **no lo supera**. No reproducimos la superioridad que reporta el artículo. Ojo: con 6 conjuntos las pruebas estadísticas tienen poca potencia, así que esto es una tendencia, no una sentencia."

---

## Diapositiva 12. Resultado P2: lo que se ve en 2D

**En la diapositiva:**

- Naranja = puntos nuevos.
- SMOTE rellena el interior de los grupos.
- LEAO forma una **nube más ancha** alrededor de los grupos, también hacia afuera.

**Imagen:** `imagenes/fig_comparacion_2d.png`

**Qué decir:**
"Las filas van de poco a mucho traslape. Comparen la columna de SMOTE con la de LEAO: LEAO sí se concentra en las orillas, como promete, pero su nube se mete más en la zona azul (mayoritaria)."

---

## Diapositiva 13. Resultado P2: datos reales

**En la diapositiva:**

| | SMOTE | Borderline | LEAO |
|---|---|---|---|
| Puntos junto a la frontera (entropía alta) | 47 % | 56 % | **69 %** ✔ |
| **Invasión** de la zona mayoritaria | **11.8 %** | 12.0 % | 13.9 % ✘ |

- LEAO invade más que SMOTE en 4 de 6 conjuntos y casi igual en los otros 2.

**Imagen:** `imagenes/fig_invasion_real.png`

**Qué decir:**
"Aquí está el resultado central. La idea de la entropía **funciona**: LEAO pone el 69 % de sus puntos en la frontera. Pero la promesa de no invadir **no se cumple**: invade un poco más que SMOTE, no menos."

**Respuesta a P2: No.**

---

## Diapositiva 14. Resultado P3: ¿la ubicación explica el desempeño?

**En la diapositiva:**

- Comparamos LEAO contra SMOTE en cada una de las 90 particiones.
- Eje x: cuánto más invade LEAO. Eje y: cuánto mejor o peor clasifica.
- Correlación casi nula: ρ entre 0.05 y 0.12 (p ≥ 0.26).

**Imagen:** `imagenes/fig_p3_invasion_vs_auc.png`

**Qué decir:**
"Si invadir fuera muy malo, veríamos los puntos bajando hacia la derecha. No hay ningún patrón. Lo que más decide si LEAO gana o pierde es el conjunto de datos y el clasificador, no dónde quedan los puntos. Curiosamente, las correlaciones son ligeramente **positivas**: si acaso, invadir un poco ayuda."

**Respuesta a P3: No.**

---

## Diapositiva 15. ¿Por qué LEAO invade? Primera pista: casi no se mueve

**En la diapositiva:**

- Con la parada aleatoria recomendada (`stop_prob = 0.3`):
  - El **30 %** de los puntos se detiene **antes del primer paso**.
  - En promedio dan solo **~2 pasos**.
  - Solo entre el 1 % y el 24 % llega al equilibrio.
- En la práctica, LEAO se parece a "poner ruido alrededor de semillas de la frontera".

**Qué decir:**
"Nuestra primera hipótesis fue: 'la parada aleatoria no deja que los puntos lleguen a su lugar; si la quitamos, LEAO invadirá menos'. Así que hicimos el experimento."

---

## Diapositiva 16. Experimento extra: quitar la parada aleatoria

**En la diapositiva:**

| `stop_prob` | Pasos promedio | Invasión |
|---|---|---|
| 0 (sin parada) | 31.7 | **19.9 %** |
| 0.1 | 6.8 | 16.1 % |
| 0.3 (recomendado) | 2.1 | 13.9 % |
| 0.5 | 0.9 | 13.0 % |
| SMOTE | — | 11.8 % |

**Imagen:** `imagenes/fig_ablacion_stop_prob.png`

**Qué decir:**
"Pasó **lo contrario** de lo esperado: cuanto más se mueven los puntos, **más** invaden, y eso ocurre en los seis conjuntos. Es decir, la optimización de LEAO es la que empuja los puntos hacia la clase mayoritaria. La parada aleatoria no estorba: **frena** el problema."

---

## Diapositiva 17. La explicación: dónde está el equilibrio

**En la diapositiva:**

- El equilibrio (`L = 0`) es donde los dos términos de la fórmula se igualan.
- **(a)** Si semilla y vecino tienen la misma entropía → equilibrio en el **punto medio**.
- **(b)** Si la semilla tiene **más** entropía → el equilibrio se corre **hacia el vecino mayoritario**.
- LEAO elige justo semillas de entropía alta → casi siempre estamos en el caso (b).

**Imagen:** `imagenes/fig_esquema_equilibrio.png`

**Fórmula (opcional, para quien quiera el detalle):**

```text
L = 0   ⇔   d(x, semilla) − d(x, vecino) = ln(H_semilla / H_vecino) / α
```

**Qué decir:**
"Esta es la aportación principal del trabajo. LEAO elige semillas dudosas, de entropía alta, y sus vecinos mayoritarios suelen estar seguros de su clase. Por eso el equilibrio queda del lado de la clase mayoritaria. Lo medimos en los datos reales:"

- En el **67 %** de los pares, la semilla tiene más entropía que su vecino.
- En el **32 %**, el equilibrio **ni siquiera existe**: el punto nunca se detiene por sí solo.

**Frase para cerrar la diapositiva:** "No cruzar `L = 0` **no es lo mismo** que no cruzar la frontera entre clases."

---

## Diapositiva 18. Un matiz: invadir no siempre es malo

**En la diapositiva:**

- Un punto que invade mueve la frontera del clasificador hacia la clase mayoritaria.
- Eso **sube la sensibilidad** (detectar más minoritarios) a costa de algunos errores.
- Con SVM, la variante que más invade tiene el **mejor G-mean** (0.821 contra 0.798 de SMOTE).

**Qué decir:**
"Esto explica por qué en P3 no encontramos que invadir perjudique. La tasa de invasión dice dónde quedan los puntos, pero no basta para decidir si eso es bueno o malo para el clasificador."

---

## Diapositiva 19. Conclusiones

**En la diapositiva:**

| Pregunta | Respuesta |
|---|---|
| **P1.** ¿Clasifica mejor? | No; está a la par de SMOTE |
| **P2.** ¿Invade menos? | No; invade un poco más (13.9 % contra 11.8 %) |
| **P3.** ¿La ubicación explica el desempeño? | No; no hay correlación |

- ✔ La selección por **entropía** funciona como se describe.
- ✘ La **optimización adversarial** aumenta la invasión en vez de reducirla.
- La **parada aleatoria** es la que, en la práctica, contiene el problema.
- Además, LEAO es unas **50 veces más lento** que SMOTE.

**Qué decir:**
"De las tres ideas de LEAO, una funciona, otra hace lo contrario de lo que promete y la tercera compensa a la segunda. El resultado final es un método razonable, pero no por las razones que da su autor."

---

## Diapositiva 20. Trabajo futuro y limitaciones

**En la diapositiva:**

**Posibles mejoras al método:**

- Normalizar las entropías de cada par → equilibrio en el punto medio.
- Usar un `α` más grande → acerca el equilibrio al punto medio.

**Limitaciones de nuestro estudio:**

- Solo 6 conjuntos (poca potencia estadística).
- 2 clasificadores de los 4 del artículo original.
- Escenarios 2D con una sola semilla (son ilustrativos).

**Qué decir:**
"Nuestra fórmula del equilibrio no solo explica el problema, también sugiere cómo arreglarlo. Ese sería el siguiente paso."

---

## Diapositiva 21. Gracias / Preguntas

- Código, datos y scripts para reproducir todo: carpeta del proyecto.
- Artículo completo: `articulo/main.pdf`.

---

## Glosario rápido

| Término | Significado sencillo |
|---|---|
| Clase minoritaria / mayoritaria | La clase rara / la clase común |
| Sobremuestreo | Crear ejemplos artificiales de la clase rara |
| Ejemplo sintético | Un punto inventado por el método |
| Traslape | Zona donde las dos clases se mezclan |
| Invasión | Punto sintético rodeado casi solo de la otra clase (4 o 5 de 5 vecinos) |
| Entropía | Qué tan dudoso es un punto (máxima en p = 0.5) |
| Semilla | Punto minoritario original a partir del cual se crea uno nuevo |
| Descenso de gradiente | Moverse paso a paso en la dirección en que baja una función |
| `stop_prob` | Probabilidad de detener el movimiento en cada paso |
| AUC | Qué tan bien ordena el modelo a positivos sobre negativos (1 = perfecto) |
| G-mean | Promedio geométrico de acertar en ambas clases; castiga ignorar a una |
| F-measure | Equilibrio entre precisión y sensibilidad para la clase rara |
| Validación cruzada | Repetir el experimento con distintas divisiones entrenamiento/prueba |
| Friedman / Holm | Pruebas estadísticas para comparar varios métodos en varios conjuntos |
| Spearman (ρ) | Correlación: 0 = sin relación, 1 = relación perfecta |

---

## Preguntas que podrían hacerte

**¿Entonces el artículo original está mal?**
No necesariamente. Usamos 6 conjuntos y no 48, y comparamos con 2 métodos y no con 12. Además, el autor no publicó su código, así que alguna decisión nuestra podría diferir de la suya. Lo que sí mostramos es que el **mecanismo** no hace lo que se describe: eso no depende del número de conjuntos.

**¿Cómo sabes que tu implementación es correcta?**
Tiene 43 pruebas automáticas; el gradiente coincide con la derivada numérica, y las estadísticas de los datos coinciden exactamente con las del artículo. Además, la explicación del equilibrio es matemática: no depende de nuestro código.

**¿Por qué solo SVM y Random Forest?**
Son dos formas muy distintas de construir la frontera de decisión, y el artículo original reporta mejoras significativas de LEAO con ambos. Era un proyecto acotado.

**¿Por qué no se notan diferencias en AUC?**
La AUC mide cómo ordena el modelo los puntos, y el sobremuestreo casi no cambia ese orden. G-mean y F-measure sí cambian, porque dependen del umbral de decisión.

**¿Qué aporta este trabajo que no estuviera en el artículo?**
Medimos directamente dónde quedan los puntos (el artículo solo midió el desempeño), probamos qué pasa sin la parada aleatoria y encontramos una explicación matemática de por qué el equilibrio cae del lado de la clase mayoritaria.

---

## Orden sugerido y tiempos (unos 15 minutos)

| Bloque | Diapositivas | Tiempo |
|---|---|---|
| Problema y contexto | 1–4 | 3 min |
| Cómo funciona LEAO | 5–6 | 2 min |
| Objetivo y metodología | 7–10 | 3 min |
| Resultados | 11–14 | 3 min |
| Explicación (lo más importante) | 15–18 | 3 min |
| Cierre | 19–21 | 1 min |

Si te piden una versión más corta, puedes quitar las diapositivas 8, 10 y 18 sin perder la historia principal.
