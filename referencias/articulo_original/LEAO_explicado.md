# El artículo de LEAO explicado paso a paso

Explicación detallada del artículo original, pensada para quien no domina el tema. Sigue el mismo orden que el artículo: el problema, lo que ya existía, el método propuesto y los experimentos. Al final señala qué deja sin decir el artículo y qué encontramos nosotros al replicarlo.

- **Artículo:** L. Tao, *Local entropy-adversarial oversampling for imbalanced datasets*, Neurocomputing 661 (2026) 131959.
- **Autor:** Liangliang Tao, Jiangxi Polytechnic University (China).
- **Recibido:** julio de 2025 · **Publicado en línea:** octubre de 2025.
- **PDF:** [Tao2026_LEAO.pdf](Tao2026_LEAO.pdf) · **Transcripción completa:** [Tao2026_LEAO_transcripcion.md](Tao2026_LEAO_transcripcion.md)

---

## Índice

1. [El artículo en un minuto](#1-el-artículo-en-un-minuto)
2. [Conceptos básicos que necesitas](#2-conceptos-básicos-que-necesitas)
3. [El problema que ataca](#3-el-problema-que-ataca)
4. [Lo que ya existía y sus fallas](#4-lo-que-ya-existía-y-sus-fallas)
5. [El método LEAO](#5-el-método-leao)
6. [El algoritmo completo](#6-el-algoritmo-completo)
7. [Cuánto cuesta calcularlo](#7-cuánto-cuesta-calcularlo)
8. [Cómo lo evaluó el autor](#8-cómo-lo-evaluó-el-autor)
9. [Cómo eligió los parámetros](#9-cómo-eligió-los-parámetros)
10. [Resultados que reporta](#10-resultados-que-reporta)
11. [Conclusiones y limitaciones según el autor](#11-conclusiones-y-limitaciones-según-el-autor)
12. [Lo que el artículo no dice o dice mal](#12-lo-que-el-artículo-no-dice-o-dice-mal)
13. [Qué encontramos nosotros al replicarlo](#13-qué-encontramos-nosotros-al-replicarlo)

---

## 1. El artículo en un minuto

- **Problema:** cuando una clase es muy rara y además se mezcla con la otra, los clasificadores la ignoran, y los métodos de sobremuestreo como SMOTE pueden empeorar la mezcla.
- **Propuesta:** LEAO, un método que crea ejemplos nuevos de la clase rara:
  1. **más ejemplos donde hay más duda** (medida con entropía);
  2. **moviendo cada ejemplo nuevo** con una fórmula de "atracción y repulsión" hasta un punto de equilibrio;
  3. **deteniendo ese movimiento al azar**, para que los ejemplos no se amontonen.
- **Evaluación:** 60 conjuntos de datos, 4 clasificadores, 3 métricas y 12 métodos rivales.
- **Resultado que reporta:** LEAO es el mejor en todos los casos, sobre todo cuando las clases están muy mezcladas.

---

## 2. Conceptos básicos que necesitas

| Concepto | Qué significa | Ejemplo |
|---|---|---|
| **Clasificación** | Enseñarle a un programa a decidir a qué grupo pertenece algo | Decidir si un correo es spam o no |
| **Instancia** | Un ejemplo de los datos, es decir, una fila | Un paciente, con su edad, presión, etc. |
| **Atributo** | Cada característica medida de una instancia, es decir, una columna | La edad |
| **Clase minoritaria** | El grupo raro, que suele ser el importante | Pacientes enfermos |
| **Clase mayoritaria** | El grupo común | Pacientes sanos |
| **Razón de desbalance (IR)** | Cuántas veces es más grande la mayoritaria | IR = 10 significa 10 sanos por cada enfermo |
| **Traslape** | Zona donde las dos clases se mezclan y es difícil separarlas | Enfermos y sanos con valores muy parecidos |
| **Sobremuestreo** | Inventar ejemplos nuevos de la clase rara hasta igualar las clases | Pasar de 30 a 300 enfermos |
| **Ejemplo sintético** | Un ejemplo inventado por el método de sobremuestreo | — |
| **Semilla** | El ejemplo minoritario real a partir del cual se inventa uno nuevo | — |
| **Vecinos más cercanos** | Los ejemplos más parecidos a uno dado, medidos por distancia | — |

**Una imagen mental útil:** piensa en cada instancia como un punto en un mapa. Los puntos azules son la clase mayoritaria y los rojos la minoritaria. Clasificar es trazar una **frontera** que separe el territorio azul del rojo. El sobremuestreo agrega puntos rojos al mapa para que la frontera no ignore a los rojos.

---

## 3. El problema que ataca

### 3.1. Por qué el desbalance es un problema

Un clasificador normal intenta acertar el mayor número de casos posible. Si 95 de cada 100 pacientes están sanos, el programa puede decir siempre "sano" y acertar el 95 %… sin detectar a ningún enfermo. El artículo lo resume así: los modelos se entrenan para maximizar el acierto general y eso "los sesga hacia la clase mayoritaria".

El autor menciona aplicaciones donde esto importa: ciberseguridad, detección de fallas en maquinaria, detección de anomalías, finanzas y bioinformática.

### 3.2. Dos formas de atacarlo

| Enfoque | Qué hace | Ventaja |
|---|---|---|
| **Nivel algoritmo** | Modifica el clasificador para que preste más atención a la clase rara | Más general |
| **Nivel datos** | Modifica los datos antes de entrenar: agrega ejemplos raros (**sobremuestreo**) o quita comunes (**submuestreo**) | Simple, funciona con cualquier clasificador |

El artículo se centra en el **nivel datos**, en particular en el sobremuestreo.

### 3.3. El problema más difícil: desbalance más traslape

El artículo insiste en que el desbalance solo no es lo peor. Lo peor es cuando además:

- las clases se **traslapan** (se mezclan en algunas zonas), y
- la clase minoritaria está formada por **varios grupitos dispersos** (el artículo les llama **sub-conceptos**).

En ese caso, inventar ejemplos sin cuidado puede poner puntos rojos dentro del territorio azul y empeorar la confusión.

---

## 4. Lo que ya existía y sus fallas

### 4.1. SMOTE, el método clásico (2002)

SMOTE toma un punto rojo, elige uno de sus vecinos rojos y crea un punto nuevo **en algún lugar de la línea que los une**:

```text
punto_nuevo = semilla + (número al azar entre 0 y 1) × (vecino − semilla)
```

**Su falla según el artículo:** solo mira a los puntos rojos. No sabe dónde están los azules, así que si entre dos rojos hay azules, puede poner el punto nuevo justo en medio de ellos.

### 4.2. Métodos que se enfocan en los ejemplos difíciles

Buscan los puntos rojos más difíciles (los de la frontera) y generan más ejemplos ahí:

| Método | Idea |
|---|---|
| **Borderline-SMOTE** | Solo usa como semillas los rojos que están en la frontera |
| **ADASYN** | Genera más ejemplos alrededor de los rojos rodeados de más azules |
| **MWMOTE** | Pondera los ejemplos según su riesgo de ser mal clasificados |
| **A-SUWO** | Agrupa los datos para encontrar los sub-conceptos y repartir los ejemplos entre ellos |
| **GDO** | Genera ejemplos con una distribución gaussiana alrededor de puntos elegidos |
| **FW-SMOTE** | Mide la distancia dando más peso a los atributos importantes |

### 4.3. Métodos que atacan el traslape

| Método | Idea |
|---|---|
| **G-SMOTE** | Genera ejemplos solo dentro de una esfera alrededor de cada rojo, sin llegar al azul más cercano |
| **CCR** | Expande una región alrededor de cada rojo y **borra** los azules que caen dentro |
| **NCLWO / NCLO-SMOTE** | Igual, pero la región crece según la ley de enfriamiento de Newton |
| **SMOTE-IPF** | Aplica SMOTE y luego filtra los ejemplos que parecen ruido |
| **ENU** | Borra ejemplos azules de baja entropía en las zonas de traslape |
| **MLOS** | Usa distancia de Mahalanobis para respetar la forma de la frontera |

### 4.4. Las tres fallas que el autor identifica

![Figura 1 del artículo](imagenes/fig1.jpg)

**Figura 1 del artículo.** Un conjunto con traslape (arriba a la izquierda) y el resultado de cinco métodos. Los puntos rojos son la clase minoritaria, incluidos los sintéticos.

Con esta figura, el autor señala tres fallas:

1. **Ignorar a los vecinos azules** (SMOTE y variantes): sus puntos nuevos invaden el territorio azul. En la figura, los rojos de SMOTE se meten en el centro de la nube azul.
2. **Regiones con formas rígidas** (G-SMOTE): usar esferas no se adapta a grupos de forma irregular y amontona los ejemplos. En la figura se ven "racimos" compactos.
3. **Borrar datos causa "deriva"** (A-SUWO, NCLO-SMOTE, ENU): quitar ejemplos azules cambia la distribución original y puede deformar la frontera real.

**Conclusión del autor:** hace falta un método que **no use formas fijas**, que **se adapte a fronteras complicadas** y que **no borre datos**. Esa es la motivación de LEAO.

---

## 5. El método LEAO

LEAO significa *Local Entropy-Adversarial Oversampling*, es decir, "sobremuestreo adversarial basado en entropía local". Tiene tres componentes:

1. **Entropía local:** medir qué tan dudoso es cada punto.
2. **Modelo adversarial y su optimización:** mover cada punto nuevo con una fórmula de atracción y repulsión.
3. **Muestreo ponderado por entropía:** decidir cuántos puntos nuevos genera cada semilla.

### 5.1. Componente 1: la entropía local

**La idea.** Para cada punto se estima la probabilidad `p(x)` de que sea de la clase rara. Esa probabilidad la da otro clasificador auxiliar; el autor recomienda **Bagging**, un conjunto de árboles de decisión. Con esa probabilidad se calcula la **entropía**, que mide la duda:

```text
H(x) = −[ p·ln(p) + (1−p)·ln(1−p) ]
```

**Cómo leerla:**

| `p(x)` | Significado | Entropía `H(x)` |
|---|---|---|
| 0.50 | Duda total: puede ser de cualquier clase | **0.693** (el máximo, `ln 2`) |
| 0.20 | Probablemente azul, con algo de duda | 0.500 |
| 0.05 | Casi seguro azul | 0.199 |
| 0.00 o 1.00 | Sin ninguna duda | 0 |

Los puntos con entropía alta están en la **frontera** o en zonas de traslape. Los de entropía baja están en zonas "seguras", rodeados de su propia clase.

![Figura 2 del artículo](imagenes/fig2.jpg)

**Figura 2 del artículo.** Cada punto tiene un círculo con radio proporcional a su entropía. Los círculos grandes aparecen donde rojos y azules se mezclan; los puntos sin círculo están en zonas seguras.

**Detalle importante:** la fórmula impresa en el artículo (su Ec. 1) **no tiene el signo negativo**, lo que daría entropías negativas. Es una errata; la fórmula correcta es la de arriba. También suma una constante pequeña `ε` a `p` para evitar calcular `ln(0)`.

### 5.2. Componente 2: el modelo adversarial

Es el corazón del método. Para cada punto nuevo `x` que se quiere crear:

- se toma una **semilla roja** `x_min` (el punto A de la Figura 3);
- se elige **al azar un vecino azul** `x_maj` entre los `k = 3` azules más cercanos a la semilla (el punto B).

Con ellos se define la **función adversarial**:

```text
L(x) = H(x_min) · e^(−α · d(x, x_min))  −  H(x_maj) · e^(−α · d(x, x_maj))
       └──────── término de la semilla ──┘  └──────── término del vecino ──┘
```

**Cómo leerla, pieza por pieza:**

- `d(x, x_min)` es la **distancia** del punto nuevo a la semilla, y `d(x, x_maj)` al vecino azul.
- `e^(−α·d)` vale 1 cuando la distancia es 0 y se acerca a 0 cuando la distancia crece. Es una "influencia" que se desvanece con la distancia.
- `α` controla qué tan rápido se desvanece; el autor usa `α = 1`.
- El primer término es **positivo**, grande cerca de la semilla y pesado por la entropía de la semilla.
- El segundo término se **resta**: es grande cerca del vecino azul y está pesado por la entropía del vecino.

En resumen, `L(x)` es **positiva cerca de la semilla roja** y **negativa cerca del vecino azul**. En medio hay una línea donde vale exactamente **0**: el **equilibrio**, donde las dos influencias se compensan.

**La distancia de Mahalanobis.** El artículo no usa la distancia normal (euclidiana) sino la de Mahalanobis:

```text
d(x, y) = √[ (x − y)ᵀ · S⁻¹ · (x − y) ]
```

donde `S` es la matriz de covarianza de los datos. En palabras: es una distancia que **tiene en cuenta la escala de cada atributo y cómo se relacionan entre sí**. Por ejemplo, si un atributo va de 0 a 1000 y otro de 0 a 1, la euclidiana estaría dominada por el primero; la de Mahalanobis los pone en igualdad de condiciones.

![Figura 3 del artículo](imagenes/fig3.jpg)

**Figura 3 del artículo.**
- **(a)** Los datos, con la semilla roja **A** y su vecino azul **B**.
- **(b)** La función `L(x)` en 3D: un pico rojo positivo en A y un hueco azul negativo en B.
- **(c)** La misma función vista desde arriba. La zona blanca entre el rojo y el azul es donde `L = 0`.

**Lo que dice el autor:** los valores positivos "atraen" a los sintéticos y los negativos los "repelen". El objetivo es generar los puntos nuevos **sobre la línea `L = 0`**, que sería una zona "con frontera clara", ni muy pegada a la semilla ni dentro del territorio azul.

### 5.3. Cómo se mueve cada punto nuevo: descenso de gradiente

Para llevar cada punto a la línea `L = 0`, el método usa **descenso de gradiente**, la técnica de "bajar la colina" paso a paso.

El **gradiente** `∇L` es la dirección en la que `L` sube más rápido. Moverse en sentido contrario hace bajar `L`:

```text
x(siguiente) = x(actual) − η · ∇L(x actual)
```

- `η` (eta) es el **tamaño del paso**.
- El gradiente tiene esta forma (su Ec. 3):

```text
∇L = −α·H(x_min)·e^(−α·d₁) · S⁻¹(x − x_min)/d₁  +  α·H(x_maj)·e^(−α·d₂) · S⁻¹(x − x_maj)/d₂
```

**Analogía:** imagina una pelota sobre el terreno de la Figura 3(b). La pelota empieza en la cima roja (la semilla) y rueda cuesta abajo. El método la detiene en cuanto cruza el nivel 0.

**Dos mecanismos para dar variedad.** Si todos los puntos rodaran igual, terminarían amontonados en el mismo lugar. Para evitarlo, el autor agrega:

1. **Parada aleatoria (`stop_prob`):** en cada paso, el movimiento se detiene al azar con cierta probabilidad. El autor recomienda 0.3, es decir, un 30 % de probabilidad de detenerse en cada paso. Así, algunos puntos se quedan cerca de la semilla y otros llegan más lejos.
2. **Paso distinto para cada punto:** cada punto nuevo recibe un tamaño de paso `η` al azar, de modo que cada uno sigue una trayectoria diferente.

### 5.4. Componente 3: muestreo ponderado por entropía

¿Cuántos puntos nuevos genera cada semilla roja? **Más cuanta más entropía tenga**:

```text
W(semilla i) = H(semilla i) / suma de las entropías de todas las semillas
N(semilla i) = W(semilla i) × (número de azules − número de rojos)
```

**Ejemplo con números.** Hay 3 rojos y hacen falta 100 puntos nuevos:

| Semilla | Entropía | Peso `W` | Puntos nuevos `N` |
|---|---|---|---|
| Roja 1 (en la frontera) | 0.69 | 0.50 | **50** |
| Roja 2 (algo de duda) | 0.50 | 0.36 | **36** |
| Roja 3 (zona segura) | 0.20 | 0.14 | **14** |
| **Total** | 1.39 | 1.00 | **100** |

**Beneficios que menciona el autor:**

- Se concentra en los **sub-conceptos difíciles**, que son los que más ayudan a mejorar la frontera.
- **Controla la densidad:** no gasta ejemplos en zonas fáciles donde no aportan.

### 5.5. El resultado esperado

![Figura 4 del artículo](imagenes/fig4.jpg)

**Figura 4 del artículo.** A la izquierda, los datos originales; a la derecha, después de aplicar LEAO. Según el autor:

- se generan más ejemplos en las zonas difíciles cerca de la frontera;
- los ejemplos no quedan limitados a esferas ni líneas, sino que se adaptan a la forma de la frontera;
- la distribución "se alinea con la estructura original de la clase minoritaria, sin deriva".

---

## 6. El algoritmo completo

Este es el pseudocódigo del artículo (Algoritmo 1), traducido y comentado:

```text
Entrada: X_maj (azules), X_min (rojos), iters (máx. pasos), α, k,
         método para estimar p(x), stop_prob

 1  X_nuevos ← vacío
 2  Calcular la covarianza S de todos los datos y su inversa S⁻¹

    // Paso A: entropía de cada punto
 3  para cada punto x (rojo o azul):
 4      estimar p(x) con el método elegido (Bagging)
 5      H(x) ← entropía de p(x)

    // Paso B: cuántos puntos nuevos genera cada semilla
 6  para cada semilla roja:
 7      N(semilla) ← W(semilla) · (|X_maj| − |X_min|)

    // Paso C: generar y mover cada punto nuevo
 8  para cada semilla roja:
 9      repetir N(semilla) veces:
10          x_maj ← uno al azar de los k azules más cercanos
11          x ← semilla                       (punto de partida)
12          η ← tamaño de paso al azar
13          para t = 1 hasta iters:
14              con probabilidad stop_prob: detenerse
15              x ← x − η · ∇L(x)              (un paso de descenso)
16              si L(x) ≤ 0: detenerse          (llegó al equilibrio)
17          agregar x a X_nuevos

18  devolver X_maj ∪ X_min ∪ X_nuevos
```

**En palabras:**

1. Calcula qué tan dudoso es cada punto.
2. Reparte los puntos nuevos: más para las semillas más dudosas.
3. Para cada punto nuevo: lo pone en la semilla, elige un vecino azul y lo mueve paso a paso hasta el equilibrio, salvo que la parada aleatoria lo detenga antes.
4. Junta los datos originales con los nuevos.

**Nota:** LEAO **no borra** datos azules, a diferencia de CCR o NCLO-SMOTE. Es una de sus ventajas según el autor.

---

## 7. Cuánto cuesta calcularlo

El artículo analiza la **complejidad computacional**, es decir, cómo crece el tiempo de cálculo con el tamaño de los datos:

| Etapa | Costo |
|---|---|
| Covarianza, entropías y pesos | `O(n)`: crece en proporción al número de datos |
| Generar cada punto: buscar vecinos azules y dar los pasos de gradiente | `O(n_maj · log n_maj + I)` por punto |
| **Total** | `O(n_maj² · log n_maj)` |

`n_maj` es el número de azules e `I` el número de pasos. En términos prácticos: si los azules se duplican, el tiempo crece algo más que cuatro veces, porque hay que generar más puntos nuevos y cada uno busca vecinos entre más azules.

---

## 8. Cómo lo evaluó el autor

### 8.1. Datos

- **60 conjuntos de datos binarios**, de los repositorios KEEL y UCI, además de algunos de microarreglos genéticos con miles de atributos.
- Están divididos en dos grupos:
  - **8 conjuntos** para elegir los parámetros de LEAO (parte superior de su Tabla 1);
  - **el resto** para comparar contra otros métodos (parte inferior).
- Son muy variados: desde 61 instancias (`colon`) hasta 284,807 (`creditcard`), y razones de desbalance de 1.8 a 578.

### 8.2. Cómo mide qué tan difícil es cada conjunto

Usa la clasificación de **Napierala y Stefanowski**. A cada punto rojo se le revisan sus **5 vecinos más cercanos** y se cuenta cuántos son azules:

| Azules entre los 5 vecinos | Tipo | Significado |
|---|---|---|
| 0 o 1 | **Safe** (seguro) | Está dentro de su territorio |
| 2 o 3 | **Borderline** (frontera) | Está en la frontera |
| 4 | **Rare** (raro) | Está casi aislado dentro del territorio azul |
| 5 | **Outlier** (atípico) | Está completamente rodeado de azules |

Un conjunto con muchos puntos *safe* es fácil; uno con muchos *rare* u *outlier* tiene mucho traslape y es difícil. Por ejemplo, `yeast4` tiene solo 5.88 % de puntos *safe*: es muy difícil.

### 8.3. Métodos con los que compara

LEAO se compara contra 12 métodos más los datos sin tocar (**None**):

| Tipo | Métodos |
|---|---|
| Sobremuestreo | SMOTE, Borderline-SMOTE, MWMOTE, A-SUWO, G-SMOTE, GDO, FW-SMOTE, MLOS |
| Submuestreo | ENU |
| Híbridos (agregan y quitan) | CCR, NCLWO, NCLO-SMOTE |

Todos se usaron con sus parámetros por defecto.

### 8.4. Clasificadores

Usó cuatro, muy distintos entre sí, para ver si LEAO ayuda a cualquiera:

| Clasificador | Cómo decide, en una frase |
|---|---|
| **KNN** (vecinos más cercanos) | Mira a qué clase pertenecen los puntos más parecidos |
| **NB** (Naive Bayes) | Calcula probabilidades suponiendo que los atributos son independientes |
| **SVM** (máquina de soporte vectorial) | Traza la frontera que deja el mayor margen posible entre clases |
| **RF** (Random Forest) | Combina los votos de muchos árboles de decisión |

### 8.5. Métricas

No usa el porcentaje de acierto, porque engaña con datos desbalanceados (recuerda el ejemplo de decir siempre "sano"). Usa tres métricas que sí toman en cuenta a la clase rara:

| Métrica | Qué mide | Rango |
|---|---|---|
| **AUC** | Qué tan bien ordena el modelo a los rojos por encima de los azules | 0.5 (azar) a 1 (perfecto) |
| **G-mean** | La raíz del producto de los aciertos en cada clase; vale 0 si una clase se ignora por completo | 0 a 1 |
| **F-measure** | Balance entre precisión (de los que dijo "rojo", cuántos lo eran) y sensibilidad (de los rojos, cuántos encontró) | 0 a 1 |

### 8.6. Protocolo y estadística

- **Validación cruzada de 5 particiones:** los datos se dividen en 5 partes; se entrena con 4 y se prueba con la que queda, y se repite 5 veces rotando la parte de prueba.
- **Ranking promedio:** en cada conjunto se ordena a los métodos del mejor (1) al peor, y luego se promedia ese lugar sobre todos los conjuntos.
- **Prueba de Holm:** una prueba estadística que dice si la diferencia entre LEAO y cada rival es **significativa** (real) o podría deberse al azar. Usa un umbral de 0.05: si el valor *p* es menor, la diferencia se considera real.
- **Victorias/empates/derrotas (W/T/L):** en cuántos conjuntos LEAO gana, empata o pierde contra cada rival.

---

## 9. Cómo eligió los parámetros

Con los 8 conjuntos de ajuste, el autor probó distintos valores de cada parámetro midiendo la AUC con SVM:

![Figura 5 del artículo](imagenes/fig5.jpg)

**Figura 5 del artículo.** Efecto del número de pasos (`iters`) y de `α`.

![Figura 6 del artículo](imagenes/fig6.jpg)

**Figura 6 del artículo.** Efecto del método para estimar `p(x)`, del número de vecinos `k` y de `stop_prob`.

| Parámetro | Qué controla | Valores probados | Elegido | Razón que da el autor |
|---|---|---|---|---|
| `iters` | Máximo de pasos de cada punto | 1 a 100 | **50** | Buen balance entre resultado y tiempo |
| `α` | Qué tan rápido se desvanece la influencia con la distancia | 0.1, 1, 10 | **1** | 10 a veces es mejor, pero inestable |
| `prob_type` | Cómo se estima `p(x)` | KNN, regresión logística, Naive Bayes, Bagging | **Bagging** | El mejor en todos los conjuntos |
| `k` | Cuántos vecinos azules se consideran | 1, 3, 5, 7, 9 | **3** | Balance entre describir la frontera y no ser sensible al ruido |
| `stop_prob` | Probabilidad de detenerse en cada paso | 0.1 a 0.5 | **0.3** | Más diversidad y menos amontonamiento |

En conjuntos sencillos, los resultados casi no cambian con los parámetros; las diferencias aparecen en los conjuntos con mucho traslape.

---

## 10. Resultados que reporta

### 10.1. Desempeño general (su Tabla 2)

Sobre los conjuntos de comparación, con los 4 clasificadores y las 3 métricas:

- **LEAO tiene el mejor ranking promedio en los 12 casos** (4 clasificadores × 3 métricas). Su ranking va de 3.4 a 5.1, cuando el siguiente mejor ronda 5.7 a 6.5.
- Con **KNN, SVM y RF**, la prueba de Holm dice que LEAO es **significativamente mejor que todos** los rivales.
- Con **Naive Bayes** la ventaja es menor: en G-mean no hay diferencia significativa con varios métodos. El autor lo atribuye a que NB supone atributos independientes y "es menos sensible" a métodos que refinan la frontera.

Como referencia, con SVM:

| Método | Ranking AUC | Ranking G-mean | Ranking F-measure |
|---|---|---|---|
| None (sin sobremuestreo) | 9.28 | 9.80 | 8.36 |
| SMOTE | 6.44 | 6.60 | 6.48 |
| Borderline-SMOTE | 5.92 | 5.93 | 6.23 |
| **LEAO** | **4.29** | **4.01** | **4.33** |

Un ranking más bajo es mejor. En todas las comparaciones de esta tabla, Holm indica una diferencia significativa a favor de LEAO.

![Figura 7 del artículo](imagenes/fig7.jpg)

**Figura 7 del artículo.** Distribución del desempeño de cada método con cada clasificador y métrica. Según el autor, LEAO tiene mejor media y mediana, y menos variación.

### 10.2. Relación con la dificultad de los datos (su Figura 8 y Tabla 3)

![Figura 8 del artículo](imagenes/fig8.jpg)

**Figura 8 del artículo.** Cada punto es un conjunto de datos. El eje vertical es el ranking de LEAO (más bajo es mejor) y el horizontal, el porcentaje de cada tipo de punto rojo.

**Cómo leerla:**

- **(a) Puntos *safe*:** la línea **sube**. Cuanto más fácil es el conjunto, peor lugar ocupa LEAO. No es que LEAO falle, sino que en datos fáciles todos los métodos funcionan parecido.
- **(b), (c) y (d) Puntos *borderline*, *rare* y *outlier*:** la línea **baja**. Cuanto más difícil es el conjunto, mejor lugar ocupa LEAO.

La Tabla 3 lo confirma con correlaciones de Pearson: positivas con *safe* (entre 0.36 y 0.70) y negativas con *rare* y *outlier* (entre −0.04 y −0.61).

**Mensaje del autor:** LEAO destaca precisamente donde más se necesita, en datos con mucho traslape.

---

## 11. Conclusiones y limitaciones según el autor

**Conclusiones:**

- LEAO usa la entropía local para medir la incertidumbre y guiar un modelo adversarial entre cada semilla roja y sus vecinos azules.
- Genera los ejemplos nuevos en regiones de "entropía cercana a cero", con fronteras más claras.
- La parada aleatoria y el paso variable evitan que los ejemplos se amontonen y les permiten adaptarse a formas irregulares.
- El muestreo por entropía cubre mejor los sub-conceptos difíciles.
- Supera a 12 métodos en 60 conjuntos con 4 clasificadores.

**Limitaciones que reconoce:**

1. Solo funciona para **dos clases**. Para más clases tendría que usarse "uno contra todos", lo que ignora cómo interactúan las clases entre sí.
2. Medir el traslape entre muchas clases es difícil.
3. Cuando hay varias clases minoritarias, no está claro cómo repartir los ejemplos entre ellas.

**Trabajo futuro:** extender LEAO a problemas de varias clases.

---

## 12. Lo que el artículo no dice o dice mal

Al leerlo con detalle para replicarlo, encontramos estos problemas:

| Problema | Detalle |
|---|---|
| **Signo de la entropía** | La Ec. 1 no tiene el signo negativo; tal como está, daría entropías negativas. Es una errata. |
| **Primer paso imposible** | Cada punto empieza exactamente en la semilla, donde la distancia es 0, y el gradiente divide entre esa distancia. El artículo no dice cómo resolverlo. |
| **Tamaño de paso** | Dice que es "aleatorio", pero no en qué rango. |
| **`ε`** | No da su valor. |
| **Cuándo se evalúa `L`** | El pseudocódigo calcula `L(x)` antes de mover el punto y luego pregunta "si `L(x) ≤ 0`" sin aclarar en qué posición. |
| **Si nunca llega al equilibrio** | No dice qué posición se conserva si se agotan los pasos. |
| **Redondeo** | `N(semilla)` casi nunca es un entero y no dice cómo redondearlo para que el total cuadre. |
| **`X'_maj`** | La última línea del pseudocódigo usa `X'_maj` (con apóstrofo) sin explicar qué es, aunque el texto dice que no se borran azules. |
| **Conjuntos de datos** | Dice 60 conjuntos, luego 8 + 50 y luego 48 para la comparación; su tabla lista 8 + 52. |
| **Lista de métodos** | El texto nombra GDO, CCR y NCLWO, pero la Tabla 2 muestra SMOTE-IPF, DGS y ASRDO. |
| **Nombre del método** | En la Tabla 2, LEAO aparece como "**SLEO**", probablemente un nombre anterior. |
| **Código** | No se publicó; los datos solo están disponibles "a solicitud". |

Ninguno invalida la idea del método, pero obligan a quien lo replique a tomar decisiones propias. Nosotros documentamos las nuestras en la Tabla I de nuestro artículo.

---

## 13. Qué encontramos nosotros al replicarlo

El artículo evalúa solo el **resultado final** (qué tan bien clasifica), pero nunca comprueba directamente su promesa central: que los puntos nuevos quedan en mejores lugares. Nuestro proyecto midió justo eso:

| Lo que afirma el artículo | Lo que encontramos |
|---|---|
| Genera más puntos en las zonas difíciles | ✔ **Se confirma:** el 69 % de sus puntos quedan junto a semillas de entropía alta, contra el 47 % de SMOTE |
| Los puntos no invaden el territorio azul | ✘ **No se confirma:** invade un poco más que SMOTE (13.9 % contra 11.8 %) |
| Mover hacia `L = 0` mejora la ubicación | ✘ **Al revés:** sin la parada aleatoria, la invasión sube a 19.9 % |
| Supera a SMOTE | ✘ **No en nuestros datos:** queda a la par, sin diferencia significativa |

**La explicación.** Aunque el autor habla de "atracción y repulsión", el descenso de gradiente **aleja** el punto de la semilla y lo **acerca** al vecino azul, hasta que `L = 0`. Además, esa línea de equilibrio **no está a la mitad** entre la semilla y el vecino:

- Si ambos tienen la misma entropía, el equilibrio queda a la mitad.
- Si la semilla tiene más entropía que el vecino, el equilibrio se corre **hacia el azul**.

LEAO elige justo las semillas de entropía alta, así que casi siempre está en el segundo caso. En los datos reales, el 67 % de los pares estaba así, y en el 32 % el equilibrio ni siquiera existía.

**Ejemplo con números.** Semilla con entropía 0.6, vecino azul con 0.2, separados por una distancia de 2 y con `α = 1`:

| Posición del punto | `L(x)` | Interpretación |
|---|---|---|
| Sobre la semilla | +0.573 | Positiva: zona de la semilla |
| A la mitad (distancia 1 de cada uno) | +0.147 | **Todavía positiva** |
| A 1.55 de la semilla | 0 | **Equilibrio**: pasado la mitad, del lado azul |
| Sobre el vecino azul | −0.119 | Negativa |

La regla que lo explica es `d(x, semilla) − d(x, vecino) = ln(H_semilla / H_vecino) / α`.

En resumen: **la idea de la entropía funciona**, pero **la optimización adversarial empuja los puntos hacia la clase mayoritaria**, y es la **parada aleatoria** la que en la práctica contiene ese efecto.

Los detalles completos están en nuestro artículo, [../../articulo/main.pdf](../../articulo/main.pdf), y en la [bitácora del proyecto](../../Plan/bitacora.md).
