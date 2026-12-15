# ¿Dónde genera LEAO sus ejemplos sintéticos? (versión 2)

Guion de presentación en **28 diapositivas**, pensado para un público que no domina el tema. Tiene cuatro partes:

1. **El problema** (diapositivas 1–6): qué es el desbalance de clases y por qué cuesta resolverlo.
2. **El artículo original** (diapositivas 7–16): qué propone LEAO, cómo funciona y qué resultados reporta su autor.
3. **Nuestro trabajo** (diapositivas 17–21): qué quisimos comprobar y cómo lo hicimos.
4. **Resultados y conclusiones** (diapositivas 22–28): qué encontramos y qué significa.

Cada diapositiva tiene tres apartados:

- **En la diapositiva:** el texto que va escrito (pocas palabras).
- **Imagen:** la figura que se pone. Todas están en la carpeta `imagenes/`.
- **Qué decir:** la explicación en voz alta, con lenguaje sencillo.

Al final hay un glosario, posibles preguntas con su respuesta y una tabla de tiempos.

---

# PARTE 1. EL PROBLEMA

---

## Diapositiva 1. Portada

**En la diapositiva:**

- **¿Dónde genera LEAO sus ejemplos sintéticos?**
- Revisión y replicación parcial de un método de sobremuestreo para datos desbalanceados
- Alfonso Pérez García · Materia · BUAP · Fecha

**Qué decir:**
"Les voy a presentar un artículo de 2026 que propone un método llamado LEAO para un problema muy común en aprendizaje automático: cuando una clase es mucho más rara que la otra. Primero les explico qué propone el artículo, y luego les cuento cómo lo programamos nosotros para comprobar si de verdad hace lo que promete."

---

## Diapositiva 2. De qué trata esta presentación

**En la diapositiva:**

1. ¿Cuál es el problema?
2. ¿Qué propone el artículo original (LEAO)?
3. ¿Qué hicimos nosotros para verificarlo?
4. ¿Qué encontramos?

**Qué decir:**
"La idea es que al final entiendan tres cosas: qué problema se quiere resolver, cómo lo resuelve LEAO según su autor y qué pasó cuando lo pusimos a prueba. No hace falta saber mucho de aprendizaje automático; voy a explicar cada concepto conforme aparezca."

---

## Diapositiva 3. Clasificar cuando una clase es rara

**En la diapositiva:**

- **Clasificar** = enseñarle a una computadora a decidir a qué grupo pertenece algo.
- Ejemplo: un hospital con **1000 pacientes**: **950 sanos** y **50 enfermos**.
- Si el modelo dice siempre "sano", acierta el **95 %**… y **no detecta a ningún enfermo**.
- Clase rara = **minoritaria**. Clase común = **mayoritaria**.

**Qué decir:**
"Un clasificador aprende con ejemplos. Si casi todos los ejemplos son de pacientes sanos, el modelo aprende que lo más seguro es decir siempre 'sano'. Su porcentaje de acierto se ve muy bien, pero es inútil, porque justamente nos interesaba encontrar a los enfermos. A esto se le llama **desbalance de clases**, y aparece en fraudes bancarios, fallas de máquinas, enfermedades raras y muchos otros casos."

---

## Diapositiva 4. El verdadero problema: el traslape

**En la diapositiva:**

```text
  Sin traslape                    Con traslape
  ○ ○ ○ ○        ● ●              ○ ○ ○ ● ○ ●
  ○ ○ ○ ○       ● ● ●             ○ ● ○ ○ ● ●
  ○ ○ ○ ○        ● ●              ○ ○ ● ○ ● ○
  Fácil de separar                Difícil: las clases se mezclan
```

- **Traslape** = zona donde las dos clases se mezclan.
- El desbalance **más** el traslape es lo que de verdad complica las cosas.

**Qué decir:**
"Si los enfermos estuvieran todos en una esquina y los sanos en otra, aunque fueran pocos, sería fácil separarlos. El problema serio aparece cuando hay pacientes sanos y enfermos con valores muy parecidos: ahí las clases se mezclan. Varios estudios muestran que el traslape daña más al clasificador que el desbalance por sí solo. Esta zona mezclada es la que le importa al artículo."

---

## Diapositiva 5. La solución clásica: SMOTE

**En la diapositiva:**

- **Sobremuestreo** = inventar ejemplos nuevos de la clase rara hasta igualar a la común.
- A los ejemplos inventados se les llama **sintéticos**.
- **SMOTE (2002):** toma un punto raro, elige otro punto raro cercano y crea uno nuevo **en la línea que los une**.

```text
  ●───────✚───────●
semilla  nuevo   vecino
```

- **Su debilidad:** no mira a la otra clase. Si entre los dos puntos hay sanos, mete el nuevo punto en medio de ellos.

**Qué decir:**
"Si tengo pocos enfermos, una idea natural es fabricar más. SMOTE lo hace rellenando huecos entre enfermos cercanos. Funciona muy bien y es el método más usado desde hace más de 20 años. Pero no se fija en dónde están los sanos, así que en zonas de traslape puede poner enfermos inventados dentro del territorio de los sanos. A eso le vamos a llamar **invasión**, y es el concepto clave de toda la presentación."

---

## Diapositiva 6. Lo que ya existía y sus fallas

**En la diapositiva:**

El autor de LEAO critica a los métodos anteriores por tres fallas:

1. **Ignorar a la otra clase** (SMOTE y sus variantes) → los sintéticos invaden.
2. **Usar formas rígidas** (por ejemplo, esferas alrededor de cada punto) → no se adaptan a fronteras irregulares.
3. **Borrar ejemplos de la clase común** para "limpiar" la frontera → se deforma la distribución original.

**Imagen:** `imagenes/original_fig1_metodos_previos.jpg`

![Figura 1 del artículo original](imagenes/original_fig1_metodos_previos.jpg)

**Qué decir:**
"Esta es la Figura 1 del artículo. Arriba a la izquierda están los datos originales y en los demás recuadros, lo que generan otros métodos. Los puntos rojos son la clase rara. Fíjense cómo en algunos métodos los rojos se meten en la nube azul, y en otros quedan amontonados en racimos. El autor concluye que hace falta un método que **se adapte a la forma de la frontera**, **sin formas fijas** y **sin borrar datos**. Esa es la motivación de LEAO."

---

# PARTE 2. EL ARTÍCULO ORIGINAL

---

## Diapositiva 7. LEAO en una frase

**En la diapositiva:**

- **Artículo:** L. Tao, "Local entropy-adversarial oversampling for imbalanced datasets", *Neurocomputing* 661 (2026).
- **LEAO** = *Local Entropy-Adversarial Oversampling*.
- **Promesa:** generar sintéticos en zonas con frontera clara, **sin invadir** la clase común.
- **Tres ideas:**
  1. **Entropía local:** detectar qué puntos están en la zona difícil.
  2. **Reparto por entropía:** generar más sintéticos donde hay más duda.
  3. **Modelo adversarial:** mover cada sintético con una fórmula de atracción y repulsión.

**Qué decir:**
"LEAO quiere resolver justo la debilidad de SMOTE. En vez de solo rellenar huecos, primero busca dónde está la zona difícil, genera más puntos ahí y luego **mueve** cada punto nuevo para que quede en un buen lugar. Vamos a ver cada idea por separado."

---

## Diapositiva 8. Idea 1: la entropía, un "medidor de duda"

**En la diapositiva:**

- Un clasificador auxiliar estima la probabilidad `p` de que cada punto sea de la clase rara.
- La **entropía** mide qué tan dudosa es esa respuesta:

| `p` (probabilidad de ser raro) | ¿Qué tan seguros estamos? | Entropía |
|---|---|---|
| 0.50 | Nada: 50 y 50 | **0.69** (máxima) |
| 0.20 | Algo | 0.50 |
| 0.05 | Bastante | 0.20 |
| 0 o 1 | Totalmente | **0** |

- Entropía alta = el punto está en la **frontera**.

**Imagen:** `imagenes/original_fig2_entropia.jpg`

![Figura 2 del artículo original](imagenes/original_fig2_entropia.jpg)

**Qué decir:**
"La entropía es como una moneda. Si la moneda es normal, no sabes qué va a salir: máxima duda. Si está cargada y casi siempre sale águila, hay poca duda. Aquí pasa lo mismo: un punto rodeado de su propia clase tiene entropía casi cero, y uno en medio de la mezcla tiene entropía alta. En la figura del artículo, el tamaño del círculo es la entropía: los círculos grandes aparecen justo donde se mezclan las clases. Para calcular `p`, el autor usa **Bagging**, que es un conjunto de muchos árboles de decisión que votan."

**Dato para quien pregunte:** la fórmula es `H = −[p·ln p + (1−p)·ln(1−p)]`. En el artículo aparece sin el signo menos, lo cual es una errata.

---

## Diapositiva 9. Idea 2: repartir los sintéticos según la duda

**En la diapositiva:**

- Cada punto raro (**semilla**) genera sintéticos **en proporción a su entropía**.
- Ejemplo: hacen falta 100 sintéticos y hay 3 semillas:

| Semilla | Entropía | Sintéticos que genera |
|---|---|---|
| 1 (en la frontera) | 0.69 | **50** |
| 2 (algo de duda) | 0.50 | **36** |
| 3 (zona segura) | 0.20 | **14** |

**Qué decir:**
"SMOTE trata a todas las semillas por igual. LEAO, en cambio, pone más esfuerzo donde está la dificultad: una semilla en la frontera genera muchos sintéticos y una en zona segura genera pocos. Es como un maestro que dedica más tiempo a los temas donde los alumnos tienen más dudas."

---

## Diapositiva 10. Idea 3: el modelo adversarial (los "imanes")

**En la diapositiva:**

- Para cada sintético se toman dos puntos:
  - **A** = la semilla (clase rara).
  - **B** = un vecino cercano de la clase común.
- Se define una función `L(x)`:
  - **positiva** cerca de A, como una colina;
  - **negativa** cerca de B, como un hoyo;
  - **igual a 0** en una línea intermedia: el **equilibrio**.
- Según el autor, A "atrae" y B "repele" al sintético.

**Imagen:** `imagenes/original_fig3_modelo_adversarial.jpg`

![Figura 3 del artículo original](imagenes/original_fig3_modelo_adversarial.jpg)

**Qué decir:**
"Esta es la idea central del artículo. Imaginen un terreno: una colina roja sobre la semilla A y un hoyo azul sobre el vecino B. En medio hay una franja blanca donde el terreno está al nivel cero. El autor quiere que los sintéticos queden **sobre esa franja**: ni pegados a la semilla, ni dentro del territorio de la otra clase. El tamaño de la colina y del hoyo depende de la entropía de cada punto."

**Dato para quien pregunte:** `L(x) = H(A)·e^(−α·d(x,A)) − H(B)·e^(−α·d(x,B))`. La distancia `d` es la de **Mahalanobis**, que toma en cuenta la escala y la correlación de los atributos.

---

## Diapositiva 11. Cómo se mueve cada sintético

**En la diapositiva:**

- Cada sintético **empieza en la semilla** y se mueve **paso a paso** con **descenso de gradiente**: "bajar la colina".
- Se detiene cuando llega al equilibrio (`L ≤ 0`).
- Dos fuentes de azar, para que los sintéticos no se amontonen:
  - **Paso aleatorio:** cada sintético avanza con un tamaño de paso distinto.
  - **Parada aleatoria (`stop_prob = 0.3`):** en cada paso hay un 30 % de probabilidad de detenerse.

**Qué decir:**
"Piensen en una pelota que se suelta en la cima de la colina y rueda hacia abajo. El método la detiene cuando llega al nivel cero. Si todas las pelotas rodaran igual, quedarían en el mismo lugar; por eso el autor le da a cada una un paso distinto y, además, en cada paso lanza una moneda cargada: con 30 % de probabilidad la pelota se detiene ahí mismo. Así unas quedan cerca de la semilla y otras más lejos. **Esta parada aleatoria va a ser muy importante en nuestros resultados.**"

---

## Diapositiva 12. El algoritmo completo y lo que se espera

**En la diapositiva:**

1. Calcular la entropía de cada punto.
2. Repartir los sintéticos: más para las semillas más dudosas.
3. Para cada sintético: partir de la semilla, elegir un vecino de la clase común y bajar la colina hasta el equilibrio o hasta la parada aleatoria.
4. Juntar los datos originales con los sintéticos.

- LEAO **no borra** ningún dato.

**Imagen:** `imagenes/original_fig4_resultado_leao.jpg`

![Figura 4 del artículo original](imagenes/original_fig4_resultado_leao.jpg)

**Qué decir:**
"Este es el resultado que muestra el autor: a la izquierda los datos originales y a la derecha después de aplicar LEAO. Según él, los sintéticos se concentran en las zonas difíciles, se adaptan a la forma de la frontera y respetan la estructura original de la clase rara."

---

## Diapositiva 13. Cómo lo evaluó el autor

**En la diapositiva:**

| | |
|---|---|
| **Datos** | 48 conjuntos para comparar (más 8 para ajustar parámetros), de KEEL y UCI |
| **Rivales** | 12 métodos (SMOTE, Borderline-SMOTE, G-SMOTE, CCR…) y "sin sobremuestreo" |
| **Clasificadores** | 4: KNN, Naive Bayes, SVM y Random Forest |
| **Métricas** | AUC, G-mean y F-measure (no el % de acierto, que engaña) |
| **Estadística** | Ranking promedio, prueba de Friedman y prueba de Holm |

**Cómo se lee un ranking:**

- En cada conjunto de datos se ordenan los métodos del mejor (1.º) al peor.
- Luego se **promedia el lugar** en todos los conjuntos. **Menor es mejor.**

**Qué decir:**
"El autor probó **todas las combinaciones**: cada método con cada clasificador en cada conjunto de datos. Como el porcentaje de acierto engaña con datos desbalanceados, usó tres métricas que sí toman en cuenta a la clase rara. Después, en cada conjunto ordenó a los métodos como en una carrera y promedió los lugares. Por último, la prueba de Holm dice si la diferencia es real o podría deberse al azar."

---

## Diapositiva 14. Lo que reporta el artículo

**En la diapositiva:**

Ranking promedio con SVM (menor es mejor):

| Método | AUC | G-mean | F-measure |
|---|---|---|---|
| Sin sobremuestreo | 9.28 | 9.80 | 8.36 |
| SMOTE | 6.44 | 6.60 | 6.48 |
| Borderline-SMOTE | 5.92 | 5.93 | 6.23 |
| **LEAO** | **4.29** | **4.01** | **4.33** |

- LEAO tiene **el mejor ranking en los 12 casos** (4 clasificadores × 3 métricas).
- Con KNN, SVM y RF, la diferencia es **significativa** frente a todos los rivales.

**Imagen:** `imagenes/original_fig7_desempeno.jpg`

![Figura 7 del artículo original](imagenes/original_fig7_desempeno.jpg)

**Qué decir:**
"Según el artículo, LEAO gana en todo. Por ejemplo, con SVM queda en promedio en 4.º lugar entre 13 opciones, mientras SMOTE queda alrededor del 6.º o 7.º. La figura muestra la distribución de los resultados: según el autor, LEAO tiene mejor media, mejor mediana y menos variación."

---

## Diapositiva 15. Dónde más ayuda LEAO, según el autor

**En la diapositiva:**

- Cuanto **más traslape** tiene un conjunto, **mejor lugar** ocupa LEAO.
- En conjuntos fáciles, todos los métodos funcionan parecido.
- **Limitación que reconoce el autor:** solo funciona con **dos clases**.

**Imagen:** `imagenes/original_fig8_dificultad.jpg`

![Figura 8 del artículo original](imagenes/original_fig8_dificultad.jpg)

**Qué decir:**
"Cada punto de esta figura es un conjunto de datos. En el eje horizontal está qué tan difícil es: cuántos puntos raros están en zona segura, en la frontera o aislados entre la otra clase. En el vertical, el lugar de LEAO. La conclusión del autor es que LEAO destaca justo donde más se necesita: en datos con mucho traslape."

---

## Diapositiva 16. Lo que el artículo no dice (o dice mal)

**En la diapositiva:**

- **No publica su código.**
- **Errata:** la fórmula de entropía no tiene el signo negativo.
- **Primer paso imposible:** el sintético empieza en la semilla, donde la distancia es 0, y el gradiente divide entre esa distancia.
- **Detalles sin especificar:** rango del paso aleatorio, qué hacer si no se llega al equilibrio, cómo redondear el número de sintéticos.
- **Inconsistencias:** dice 60, 58 o 48 conjuntos según la sección; en una tabla llama al método "SLEO".

**Qué decir:**
"Para replicar un artículo hay que leerlo con lupa, y aquí encontramos varios huecos. Ninguno invalida la idea, pero nos obligaron a tomar decisiones propias, que documentamos todas. Con esto termina la parte del artículo original; ahora les cuento qué hicimos nosotros."

---

# PARTE 3. NUESTRO TRABAJO

---

## Diapositiva 17. Nuestro objetivo

**En la diapositiva:**

> Verificar, con una implementación propia, si LEAO genera sus sintéticos en mejores lugares que SMOTE (sin invadir la zona de la clase común) y si eso se traduce en un mejor desempeño.

Tres preguntas:

- **P1.** ¿LEAO clasifica mejor que SMOTE y Borderline-SMOTE?
- **P2.** ¿Los sintéticos de LEAO **invaden menos** la zona de la clase común?
- **P3.** ¿Las diferencias de **ubicación** explican las diferencias de **desempeño**?

**Qué decir:**
"El artículo mide solo el resultado final: qué tan bien clasifica. Pero su promesa principal es sobre **dónde** quedan los puntos, y eso nunca lo mide directamente. Nosotros quisimos revisar justamente eso."

---

## Diapositiva 18. Qué replicamos y qué agregamos

**En la diapositiva:**

| | Artículo original | Nuestro trabajo |
|---|---|---|
| Conjuntos de datos | 48 | **6** (tomados del mismo artículo) |
| Clasificadores | 4 | **2**: SVM y Random Forest |
| Rivales | 12 | **2**: SMOTE y Borderline-SMOTE (+ sin sobremuestreo) |
| Métricas y estadística | AUC, G-mean, F; Friedman y Holm | **Las mismas** |
| ¿Mide dónde quedan los puntos? | No | **Sí** |
| ¿Prueba quitar piezas del método? | No | **Sí** (sin parada aleatoria) |
| ¿Analiza el equilibrio matemáticamente? | No | **Sí** |

**Qué decir:**
"Es una **replicación parcial**: no repetimos todo el artículo, sino que nos enfocamos en el mecanismo. A cambio, agregamos tres análisis que el artículo no tiene: medir dónde quedan los puntos, quitar la parada aleatoria para ver qué pasa y estudiar con matemáticas dónde queda el equilibrio."

---

## Diapositiva 19. Cómo lo implementamos

**En la diapositiva:**

- Programamos LEAO **desde cero en Python**, a partir de las ecuaciones del artículo.
- Resolvimos y documentamos **11 detalles** que el artículo no especifica. Por ejemplo:
  - una pequeña perturbación inicial para no dividir entre cero;
  - la entropía con el signo correcto.
- **43 pruebas automáticas**, incluida la comprobación numérica de que el gradiente es correcto.
- Nuestra versión reproduce la figura del modelo adversarial del artículo.

**Imagen:** `imagenes/fig_funcion_adversarial.png`

![Nuestra función adversarial](imagenes/fig_funcion_adversarial.png)

**Qué decir:**
"Esta figura es de nuestra implementación y se parece a la Figura 3 del artículo: (a) la colina en la semilla y el hoyo en el vecino, (b) la línea negra del equilibrio y las trayectorias de 25 sintéticos. Fíjense en algo que retomaremos al final: las trayectorias **salen de la semilla A y van hacia B**, y la línea de equilibrio queda **más cerca de B que de A**."

**Anécdota (si hay tiempo):** "En dos conjuntos, un atributo quedaba constante en algunas particiones. Con eso, la fórmula del método lanzaba puntos a más de 200 desviaciones estándar de su semilla. Lo corregimos, pero muestra que el método es frágil con atributos que casi no varían, y el artículo no lo menciona."

---

## Diapositiva 20. Los experimentos

**En la diapositiva:**

**Datos de dos tipos:**

- **3 escenarios 2D artificiales** (traslape bajo, medio y alto), para **ver** los puntos.
- **6 conjuntos reales de KEEL**, tomados de la Tabla 1 del artículo:

| Conjunto | Ejemplos | Desbalance | Traslape |
|---|---|---|---|
| new-thyroid2 | 215 | 5 a 1 | Bajo |
| ecoli4 | 336 | 16 a 1 | Bajo |
| pima | 768 | 2 a 1 | Medio |
| ecoli3 | 336 | 9 a 1 | Medio |
| haberman | 306 | 3 a 1 | Alto |
| yeast4 | 1484 | 28 a 1 | Alto |

**Protocolo:**

- 4 configuraciones: sin sobremuestreo, SMOTE, Borderline-SMOTE y LEAO.
- Validación cruzada: 5 particiones × 3 repeticiones = **90 particiones** en total.
- Los sintéticos se generan **solo con los datos de entrenamiento**.

**Qué decir:**
"Los seis conjuntos coinciden exactamente con los del artículo: mismo número de ejemplos, atributos y desbalance. Elegimos dos de cada nivel de traslape. La validación cruzada consiste en dividir los datos en cinco partes, entrenar con cuatro y probar con la que queda, rotando; y eso lo repetimos tres veces. Todos los métodos ven exactamente las mismas divisiones, para que la comparación sea justa."

---

## Diapositiva 21. Cómo medimos "dónde quedan" los puntos

**En la diapositiva:**

- Para cada sintético miramos sus **5 vecinos más cercanos** en los datos originales.
- Si **4 o 5** son de la clase común → el sintético **invadió**.
- **Tasa de invasión** = % de sintéticos que invadieron.
- También medimos qué % de sintéticos quedan junto a puntos de **entropía alta** (en la frontera).

```text
  ✚ rodeado de ○ ○ ○ ○ ●   → 4 de 5 comunes → INVADIÓ
  ✚ rodeado de ● ● ○ ● ○   → 2 de 5 comunes → frontera, no invadió
```

**Imagen:** `imagenes/fig_entropia_2d.png` (nuestra entropía en el escenario de traslape medio)

![Entropía local en 2D](imagenes/fig_entropia_2d.png)

**Qué decir:**
"Es la misma regla con la que el artículo clasifica qué tan difícil es cada punto real: seguro, frontera, raro o atípico. Nosotros la aplicamos a los puntos inventados. Así la promesa de 'no invadir' se vuelve un número que podemos comparar entre métodos. La figura muestra la entropía que calcula nuestra versión: igual que en el artículo, los círculos grandes están donde se mezclan las clases."

---

# PARTE 4. RESULTADOS Y CONCLUSIONES

---

## Diapositiva 22. P1: ¿LEAO clasifica mejor?

**En la diapositiva:**

| Clasificador | Métrica | Mejor ranking |
|---|---|---|
| SVM | AUC | LEAO empatado con "sin sobremuestreo" |
| SVM | G-mean | **LEAO** |
| SVM | F-measure | Borderline-SMOTE |
| RF | AUC | SMOTE |
| RF | G-mean | SMOTE |
| RF | F-measure | SMOTE |

- LEAO frente a SMOTE: **ninguna diferencia significativa**.
- En AUC, los tres métodos difieren en **menos de 0.02**.

**Respuesta a P1: No.** LEAO está **a la par** de SMOTE, no por encima.

**Qué decir:**
"LEAO es competitivo, pero no reproducimos su superioridad. Gana en G-mean con SVM, pero con Random Forest el mejor es SMOTE en las tres métricas. Hay que ser cautos: con seis conjuntos, las pruebas estadísticas tienen poca potencia, así que esto es una tendencia y no una sentencia."

---

## Diapositiva 23. P2: lo que se ve en dos dimensiones

**En la diapositiva:**

- Filas: traslape bajo, medio y alto. Columnas: los métodos.
- **SMOTE** rellena el interior de los grupos.
- **Borderline-SMOTE** se pega al lado que mira a la otra clase.
- **LEAO** forma una nube **más ancha**, que también se abre hacia afuera.

**Imagen:** `imagenes/fig_comparacion_2d.png`

![Comparación en 2D](imagenes/fig_comparacion_2d.png)

**Qué decir:**
"Aquí se puede ver a simple vista lo que hace cada método. Los puntos naranjas son los sintéticos. LEAO sí se concentra en las orillas de los grupos, como promete, pero su nube se mete más en la zona azul. En los tres escenarios, LEAO invade más que SMOTE."

---

## Diapositiva 24. P2: en los datos reales

**En la diapositiva:**

| Promedio en los 6 conjuntos | SMOTE | Borderline | LEAO |
|---|---|---|---|
| Sintéticos en la frontera (entropía alta) | 47 % | 56 % | **69 %** ✔ |
| **Tasa de invasión** | **11.8 %** | 12.0 % | 13.9 % ✘ |

- LEAO invade más que SMOTE en 4 de 6 conjuntos y casi igual en los otros 2.

**Imagen:** `imagenes/fig_invasion_real.png`

![Invasión en datos reales](imagenes/fig_invasion_real.png)

**Respuesta a P2: No.** LEAO invade **un poco más** que SMOTE, no menos.

**Qué decir:**
"Este es el resultado central. La idea de la entropía **sí funciona**: LEAO pone el 69 % de sus sintéticos en la frontera, más que cualquier otro método. Pero la promesa de no invadir **no se cumple**. Concentrarse en la frontera no lo protege de meterse en la zona de la otra clase."

---

## Diapositiva 25. P3: ¿la ubicación explica el desempeño?

**En la diapositiva:**

- Comparamos LEAO contra SMOTE en cada una de las 90 particiones.
- Eje horizontal: cuánto **más invade** LEAO. Eje vertical: cuánto **mejor o peor** clasifica.
- Correlación **casi nula**: entre 0.05 y 0.12 (ninguna significativa).

**Imagen:** `imagenes/fig_p3_invasion_vs_auc.png`

![Invasión contra desempeño](imagenes/fig_p3_invasion_vs_auc.png)

**Respuesta a P3: No.**

**Qué decir:**
"Si invadir fuera muy dañino, veríamos los puntos bajando hacia la derecha: más invasión, peor desempeño. No hay ningún patrón. Lo que más decide si LEAO gana o pierde es el conjunto de datos y el clasificador. Hay un matiz interesante: invadir un poco no siempre es malo, porque mueve la frontera del clasificador hacia la clase común y le ayuda a detectar más casos raros."

---

## Diapositiva 26. ¿Por qué invade? Quitamos la parada aleatoria

**En la diapositiva:**

**Primera pista:** con `stop_prob = 0.3`, los sintéticos **casi no se mueven**: dan unos 2 pasos en promedio, y el 30 % no da ninguno.

**Hipótesis:** "la parada aleatoria no los deja llegar a su lugar; sin ella invadirían menos".

| `stop_prob` | Pasos promedio | Invasión |
|---|---|---|
| 0 (sin parada) | 31.7 | **19.9 %** |
| 0.1 | 6.8 | 16.1 % |
| 0.3 (recomendado) | 2.1 | 13.9 % |
| 0.5 | 0.9 | 13.0 % |
| SMOTE | — | 11.8 % |

**Imagen:** `imagenes/fig_ablacion_stop_prob.png`

![Efecto de stop_prob](imagenes/fig_ablacion_stop_prob.png)

**Qué decir:**
"Pensamos que la parada aleatoria era el problema, así que la quitamos. Pasó **lo contrario** de lo esperado: cuanto más se mueven los puntos, **más invaden**, y eso ocurrió en los seis conjuntos. O sea, el movimiento de LEAO es el que empuja los puntos hacia la otra clase. La parada aleatoria no estorba: es el **freno** que evita que el problema sea peor."

---

## Diapositiva 27. La explicación: dónde queda el equilibrio

**En la diapositiva:**

- El equilibrio (`L = 0`) es donde la colina de la semilla y el hoyo del vecino se compensan.
- **(a)** Si los dos tienen la **misma entropía** → el equilibrio queda en el **punto medio**.
- **(b)** Si la semilla tiene **más entropía** → el equilibrio se corre **hacia el vecino de la clase común**.
- LEAO elige justamente semillas de entropía alta → casi siempre estamos en el caso **(b)**.

**Imagen:** `imagenes/fig_esquema_equilibrio.png`

![Esquema del equilibrio](imagenes/fig_esquema_equilibrio.png)

**Medido en los datos reales:**

- En el **67 %** de los pares, la semilla tiene más entropía que su vecino.
- En el **32 %**, el equilibrio **ni siquiera existe**: el punto no se detiene por sí solo.

**Qué decir:**
"Esta es la aportación principal del trabajo. La colina de la semilla es más alta porque la semilla es dudosa, y el hoyo del vecino es más pequeño porque el vecino está seguro de su clase. Entonces el punto donde se compensan queda del lado del vecino, es decir, **dentro del territorio de la otra clase**. Y si la diferencia es muy grande, el equilibrio ni siquiera existe y el punto sigue avanzando. En resumen: **no cruzar `L = 0` no es lo mismo que no cruzar la frontera entre clases**."

**Fórmula (para quien quiera el detalle):**

```text
L = 0   ⇔   d(x, semilla) − d(x, vecino) = ln(H_semilla / H_vecino) / α
```

---

## Diapositiva 28. Conclusiones

**En la diapositiva:**

| Pregunta | Respuesta |
|---|---|
| **P1.** ¿Clasifica mejor? | No: está a la par de SMOTE |
| **P2.** ¿Invade menos? | No: invade un poco más (13.9 % contra 11.8 %) |
| **P3.** ¿La ubicación explica el desempeño? | No: no hay correlación |

De las tres ideas de LEAO:

- ✔ La **entropía** sí lleva los sintéticos a la frontera.
- ✘ El **modelo adversarial** aumenta la invasión en vez de reducirla.
- ⚖ La **parada aleatoria** es lo que, en la práctica, frena el problema.

Además, LEAO es unas **50 veces más lento** que SMOTE.

**Limitaciones:** 6 conjuntos, 2 clasificadores; los escenarios 2D son ilustrativos.
**Trabajo futuro:** igualar las entropías de cada par o usar un `α` mayor, para llevar el equilibrio al punto medio.

**¡Gracias! ¿Preguntas?**

**Qué decir:**
"Para cerrar: de las tres ideas de LEAO, una funciona como se describe, otra hace lo contrario de lo que promete y la tercera compensa a la segunda. El resultado es un método razonable, pero no por las razones que da su autor. Y la fórmula del equilibrio no solo explica el problema: también sugiere cómo corregirlo. Muchas gracias."

---

## Glosario rápido

| Término | Significado sencillo |
|---|---|
| Clase minoritaria / mayoritaria | La clase rara / la clase común |
| Desbalance | Una clase tiene muchos más ejemplos que la otra |
| Traslape | Zona donde las dos clases se mezclan |
| Sobremuestreo | Inventar ejemplos nuevos de la clase rara |
| Sintético | Un ejemplo inventado por el método |
| Semilla | Punto raro original a partir del cual se crea un sintético |
| Invasión | Sintético rodeado casi solo de la otra clase (4 o 5 de sus 5 vecinos) |
| Entropía | Qué tan dudoso es un punto; máxima cuando la probabilidad es 50 y 50 |
| Bagging | Conjunto de muchos árboles de decisión que votan; LEAO lo usa para estimar la probabilidad |
| Distancia de Mahalanobis | Distancia que corrige la escala y la correlación de los atributos |
| Descenso de gradiente | Moverse paso a paso hacia donde una función baja ("bajar la colina") |
| Equilibrio (`L = 0`) | Lugar donde la influencia de la semilla y la del vecino se compensan |
| `stop_prob` | Probabilidad de detener el movimiento en cada paso |
| SVM | Clasificador que traza la frontera con el mayor margen posible |
| Random Forest | Clasificador que combina los votos de muchos árboles |
| AUC | Qué tan bien ordena el modelo a los raros por encima de los comunes (1 = perfecto) |
| G-mean | Combina los aciertos en ambas clases; vale 0 si ignora una por completo |
| F-measure | Equilibrio entre precisión y sensibilidad para la clase rara |
| Validación cruzada | Repetir el experimento con distintas divisiones entre entrenamiento y prueba |
| Ranking promedio | Lugar promedio de un método en todos los conjuntos (menor es mejor) |
| Friedman / Holm | Pruebas que dicen si las diferencias entre métodos son reales o azar |
| Correlación de Spearman | Mide si dos cosas suben o bajan juntas (0 = sin relación) |

---

## Preguntas que podrían hacerte

**¿Entonces el artículo original está mal?**
No necesariamente. Usamos 6 conjuntos y no 48, y comparamos con 2 métodos y no con 12. Además, el autor no publicó su código, así que alguna decisión nuestra podría diferir de la suya. Lo que sí mostramos es que el **mecanismo** no hace lo que se describe, y eso no depende del número de conjuntos, porque la explicación del equilibrio es matemática.

**¿Replicaron todo el artículo?**
No; fue una replicación parcial, enfocada en dónde quedan los puntos. Usamos las mismas métricas y pruebas estadísticas, pero menos conjuntos, clasificadores y rivales.

**¿Cómo sabes que tu implementación es correcta?**
Tiene 43 pruebas automáticas, el gradiente coincide con la derivada calculada numéricamente y las características de los seis conjuntos coinciden exactamente con las del artículo.

**¿Por qué solo SVM y Random Forest?**
Son dos formas muy distintas de construir la frontera, y el artículo reporta mejoras significativas de LEAO con ambos. Era un proyecto de alcance acotado.

**¿Por qué casi no hay diferencias en AUC?**
La AUC mide cómo ordena el modelo los puntos, y el sobremuestreo casi no cambia ese orden. G-mean y F-measure sí cambian, porque dependen de dónde se pone el umbral de decisión.

**¿Invadir es siempre malo?**
No. Un sintético que invade mueve la frontera hacia la clase común y ayuda a detectar más casos raros, a costa de algunos falsos positivos. Por eso con SVM la variante que más invade tiene el mejor G-mean (0.821 contra 0.798 de SMOTE).

**¿Qué aporta este trabajo que no estuviera en el artículo?**
Medimos directamente dónde quedan los puntos, probamos qué pasa sin la parada aleatoria y encontramos una explicación matemática de por qué el equilibrio cae del lado de la clase común.

---

## Orden sugerido y tiempos (unos 20 minutos)

| Bloque | Diapositivas | Tiempo |
|---|---|---|
| El problema | 1–6 | 4 min |
| El artículo original | 7–16 | 6 min |
| Nuestro trabajo | 17–21 | 3 min |
| Resultados | 22–25 | 3 min |
| La explicación (lo más importante) | 26–27 | 3 min |
| Conclusiones | 28 | 1 min |

Si te piden una versión más corta, puedes quitar las diapositivas 2, 9, 15, 16 y 21 sin perder la historia principal.
