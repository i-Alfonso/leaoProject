# El problema y la propuesta de LEAO, explicados de forma sencilla

Explicación con ejemplos y dibujos del problema que ataca el artículo de LEAO, de cómo funciona el método y de lo que encontramos al medirlo. Sirve como apoyo para explicar las diapositivas 2 a 6 y 17 de [presentacion.md](presentacion.md).

---

## 1. El problema

### 1.1. "Una clase es muy rara"

Imagina un hospital con 1,000 pacientes: **950 sanos** y **50 enfermos**. Quieres un programa que, viendo los análisis de un paciente, diga si está enfermo.

El programa aprende de los ejemplos y descubre un truco: si dice **siempre "sano"**, acierta 950 de 1,000 veces, el **95 %**. Parece excelente, pero **no detecta a ningún enfermo**, que era lo único que importaba.

A eso nos referimos con que **los clasificadores ignoran la clase rara**: como casi no la ven, aprender a reconocerla no les mejora la calificación.

### 1.2. "Además se mezcla con la otra"

Ponemos a cada paciente como un punto en un mapa, por ejemplo con la edad en un eje y la presión en el otro:

```text
 Clases separadas (fácil)        Clases mezcladas (difícil)

   ● ●  ●                           ● ○ ●  ○ ●
  ●  ●●      ○ ○                   ○ ● ●○  ● ○
   ● ●      ○ ○○                    ●○ ● ○●  ●
            ○  ○                   ○  ● ○ ●○
 ● = sano   ○ = enfermo
```

- **A la izquierda**, los enfermos están en su propia zona. Trazar una línea que los separe es fácil.
- **A la derecha**, enfermos y sanos tienen valores parecidos y están revueltos. Eso es el **traslape**, y es donde cualquier clasificador se equivoca.

### 1.3. "SMOTE puede empeorar la mezcla"

La solución clásica es **inventar más enfermos** hasta que haya tantos como sanos. Eso es el **sobremuestreo**, y el método más usado para hacerlo es SMOTE.

SMOTE toma dos enfermos cercanos y pone uno nuevo en algún punto **de la línea entre ellos**:

```text
   ○ ─ ─ ◎ ─ ─ ○        ◎ = enfermo inventado
```

El problema es que **no mira si hay sanos en medio**:

```text
   ○ ─ ● ─ ◎ ─ ● ─ ○
          ↑
   el enfermo inventado quedó rodeado de sanos
```

Ese enfermo inventado está en territorio de los sanos. El clasificador aprende que esa zona también es de enfermos y la confusión **aumenta** en lugar de disminuir.

---

## 2. La propuesta: LEAO

LEAO también inventa enfermos, pero intenta hacerlo con más cuidado, en tres pasos.

### 2.1. "Más ejemplos donde hay más duda"

Primero, a cada paciente real se le calcula **qué tan dudoso** es su caso, usando la **entropía**:

| Situación del paciente | ¿Hay duda? | Entropía |
|---|---|---|
| Enfermo rodeado de enfermos | No, claramente enfermo | Baja |
| Enfermo justo donde se mezclan las clases | Sí, podría ser cualquiera | **Alta** |

Luego reparte los enfermos inventados según esa duda: **los casos dudosos generan muchos y los casos claros, pocos**.

**¿Por qué?** Los casos claros el clasificador ya los acierta, así que darle más ejemplos de ellos no ayuda. Los dudosos están en la **frontera**, que es justo donde se equivoca. Es como un profesor que da más ejercicios de los temas donde los alumnos fallan, no de los que ya dominan.

### 2.2. "Moviendo cada ejemplo nuevo con atracción y repulsión"

Aquí está la diferencia con SMOTE. Para cada enfermo inventado, LEAO elige:

- un **enfermo real** como punto de partida (la **semilla**), y
- un **sano cercano** a esa semilla (el **vecino**).

Luego imagina que la semilla y el vecino son **dos imanes**:

```text
   semilla (enferma)                    vecino (sano)
        ○  ────────────────────────────────  ●
     "atrae"                              "repele"
     al nuevo                             al nuevo
```

- La semilla **atrae** al punto nuevo, para que se parezca a los enfermos.
- El vecino sano lo **repele**, para que no se meta en territorio sano.

En algún lugar entre los dos, las dos fuerzas se **compensan**: ese es el **punto de equilibrio**. Según el autor, ahí está el lugar ideal para el enfermo inventado: cerca de los enfermos y sin cruzar hacia los sanos.

```text
        ○ ─ ─ ─ ─ ─ ─ ─ ◎ ─ ─ ─ ─ ─ ─ ─ ●
     semilla       equilibrio        vecino
```

El punto nuevo empieza en la semilla y se mueve **paso a paso**, como una pelota que rueda cuesta abajo, hasta llegar al equilibrio. Matemáticamente, ese movimiento se llama **descenso de gradiente**.

**La diferencia con SMOTE:** SMOTE pone el punto en un lugar al azar sin mirar a los sanos. LEAO, en teoría, sí los toma en cuenta.

### 2.3. "Deteniendo ese movimiento al azar"

Si **todos** los enfermos inventados llegaran exactamente al punto de equilibrio, quedarían **amontonados** sobre la misma línea:

```text
   Sin parada al azar:   ○ ─ ─ ─ ◎◎◎◎◎ ─ ─ ●     (todos en el mismo lugar)
   Con parada al azar:   ○ ◎ ─ ◎ ─ ◎ ─ ◎ ─ ─ ●   (repartidos por el camino)
```

Un montón de puntos idénticos no le enseña nada nuevo al clasificador. Por eso LEAO, en **cada paso**, tira una "moneda cargada": con un **30 % de probabilidad** el punto se detiene ahí mismo. Así:

- unos puntos se quedan cerca de la semilla,
- otros avanzan un poco,
- y algunos llegan hasta el equilibrio.

El resultado es que los enfermos inventados quedan **repartidos** a lo largo del camino.

---

## 3. Resumen: SMOTE contra LEAO

| | SMOTE | LEAO |
|---|---|---|
| ¿Dónde inventa? | Igual en todas partes | Más en las zonas dudosas |
| ¿Cómo coloca el punto nuevo? | Al azar entre dos enfermos | Lo mueve hasta un equilibrio entre un enfermo y un sano |
| ¿Mira a los sanos? | No | Sí, en teoría |
| ¿Cómo evita amontonar? | No le hace falta | Detiene el movimiento al azar |

---

## 4. Lo que descubrimos sobre esa promesa

Todo lo anterior es lo que **dice** el artículo. Al medirlo, encontramos que:

1. **El paso 1 sí funciona:** LEAO pone más puntos en las zonas dudosas.
2. **El paso 2 no hace lo que promete:** el punto de equilibrio **no está a la mitad** entre la semilla y el vecino, sino **más cerca del sano**, porque la semilla suele ser más dudosa que el vecino. Así, el punto nuevo termina **dentro** del territorio sano:

   ```text
        ○ ─ ─ ─ ─ ─ ─ ─ ┊ ─ ─ ─ ─ ◎ ─ ─ ●
     semilla          mitad    equilibrio  vecino
                                 (ya en zona sana)
   ```

3. **El paso 3 es el que salva al método:** al detener los puntos antes de llegar al equilibrio, evita que lleguen tan lejos. Cuando le quitamos la parada al azar, la invasión pasó de 13.9 % a 19.9 %.

La figura [imagenes/fig_esquema_equilibrio.png](imagenes/fig_esquema_equilibrio.png) muestra este corrimiento del equilibrio con las curvas reales de la fórmula.
