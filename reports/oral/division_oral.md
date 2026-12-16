# División del oral

**Equipo:** Santi, Kevin, Pia y Cande. **Última actualización:** 15 de diciembre de 2026.

Este documento dice **qué presenta cada integrante en el oral**, para que cada uno (y su agente) sepa qué le toca explicar y de dónde sacar el material. La regla es que **cada uno explica lo que hizo** y que el tiempo quede **repartido en partes iguales**.

> **Estado: división por temas, todavía sin slides.** El **ensamble final** ya está (issues #3 y #5, LB **0.43501**). Falta armar la presentación y asignar **slides específicas** a cada integrante en este documento. Por ahora, esto define los temas, el orden y los tiempos.

## Cómo se repartió

Cada uno presenta los notebooks de los que es dueño (ver la tabla "Estructura del proyecto" del [README](../../README.md)):

| Integrante | Lo que hizo |
|---|---|
| **Santi** | Baseline de regresión logística (`02_logreg`) |
| **Kevin** | Preprocesamiento avanzado (`01`), baseline Random Forest (`02_rf`) y ensamble (`04_ensamble`) |
| **Pia** | LightGBM (`03_lgbm`) y XGBoost (`03_xgb`, `03_xgb_tuning`) |
| **Cande** | CatBoost (`03_catboost`, `03_catboost_v2`), red neuronal (`03_nn`, `03_nn_v2`, `03_nn_v3`) y la primera versión del `00` |

Santi tiene menos modelos propios, así que, para que el tiempo quede parejo, además presenta el **marco común** del trabajo (problema, métrica, validación y enfoque), que es de todo el equipo. Abre y cierra la presentación.

## Orden y tiempos

Sobre 20 minutos: **5 minutos por persona**. Si el oral dura otra cosa, se mantienen las mismas proporciones.

| # | Quién | Bloque | Tiempo |
|---|---|---|---|
| 1 | Santi | El problema y cómo se evalúa, más el baseline de regresión logística | 4' |
| 2 | Kevin | Preprocesamiento y baseline Random Forest | 3' |
| 3 | Pia | LightGBM y XGBoost | 5' |
| 4 | Cande | CatBoost y red neuronal | 5' |
| 5 | Kevin | Ensamble | 2' |
| 6 | Santi | Conclusiones y limitaciones | 1' |

## Qué explica cada uno

Los números son los de la tabla de resultados del README y del [informe de modelos](../informe_modelos/informe.md). Si cambian, hay que actualizarlos acá.

### 1. Santi: el problema y cómo se evalúa (4')

- **Problema:** qué es PetFinder.my y qué se predice. `AdoptionSpeed` es una variable ordinal de 0 a 4: 0 = mismo día · 1 = 1–7 días · 2 = 8–30 días · 3 = 31–90 días · 4 = no adoptada a los 100 días.
- **Datos:** 14.993 mascotas en train y 3.972 en test; atributos tabulares, descripción, fotos y metadata. Las clases están desbalanceadas: la clase 0 es solo el 2,7 %.
- **Métrica:** Quadratic Weighted Kappa (QWK). Penaliza más los errores lejanos, como predecir 4 cuando era 0, que los cercanos.
- **Validación:** 5 folds fijos, agrupados por rescatista (`StratifiedGroupKFold`). Ningún rescatista aparece a la vez en train y en test; un split sin agrupar daría un resultado optimista que no coincide con Kaggle. Todos los modelos usan los mismos folds.
- **Enfoque común:** cada modelo predice un valor continuo (regresión) y después se buscan los 4 umbrales que maximizan el QWK.
- **Su modelo:** baseline de regresión logística, QWK OOF **0.4248** y LB **0.39848**. Es el piso que tiene que superar cualquier modelo final.
- **Material:** informe, secciones 1 a 3 y 9.

### 2. Kevin: los datos que usa todo el equipo (3')

- **Preprocesamiento:** son dos notebooks encadenados, y los modelos leen solo la salida del `01`, que **parte de la salida del `00`**. El `00` arma las features base y los folds agrupados por rescatista: tabulares, agregados por rescatista y por raza, texto, sentiment y metadata de Google Vision. El `01` suma calidad de imagen, embeddings de la foto (EfficientNet-B0) y de la descripción (transformer multilingüe), publicaciones casi duplicadas y features relativas. En total, **283 features** (171 del `00` + 112 del `01`), que usan todos los modelos, y la misma columna `fold` del `00`, que el `01` conserva sin cambios.
- **Su baseline:** Random Forest, QWK OOF **0.4208** y LB **0.39375**. La ablación muestra que las features del `01` suman **+0.014 de QWK**.
- **Material:** README (detalle del Random Forest) e informe, secciones 2 y 10.
- **Nota:** la primera versión del `00` la armó Cande y Kevin la editó. Se presenta en este bloque para contar el preprocesamiento de una sola vez (decidido el 15/12).

### 3. Pia: los boostings (5')

- **LightGBM:** la versión que queda es la v1 (QWK OOF 0.4435, LB **0.42647**, el mejor LB individual del equipo). Probó una v2 con más semillas y más regularización que mejoró en validación cruzada (QWK OOF 0.4490) pero cayó en Kaggle (0.41232), y por eso se descartó (su notebook se sacó del repo). Su análisis de esa comparación muestra que las dos versiones predecían casi lo mismo (correlación 0.99) y que la diferencia venía de los **umbrales**, en particular del corte entre las clases 1 y 2, y era menor que el ruido del LB (±0.018).
- **XGBoost:** la v1 con los hiperparámetros de la plantilla (QWK OOF 0.4343, LB 0.41258) y el ajuste de hiperparámetros del issue #1: RMSE OOF 1.0482 → **1.0442** y QWK OOF 0.4343 → **0.4410**.
- **Material:** informe, secciones 5 y 8, y `03_xgb_tuning.ipynb`.

### 4. Cande: CatBoost y red neuronal (5')

- **CatBoost:** codifica las categóricas de forma nativa, sin fuga de información. Es el **mejor QWK OOF individual (0.4468)**, con LB **0.41816**. La v2, que suma la descripción como texto, no mejora: el texto queda primero en importancia pero no aporta información nueva, porque el `01` ya la resume.
- **Red neuronal:** es el único modelo que no es de árboles, y por eso aporta errores distintos al ensamble. Recorrido:
  - **v1:** sobreajustaba (mejor época entre la 1 y la 4).
  - **v2:** con más regularización corrigió el sobreajuste.
  - **v3:** promedia 8 semillas y logra el **mejor RMSE OOF de la red (1.0437)**, con QWK OOF 0.4432 y LB 0.40993. Es la versión que va al ensamble (issue #2).
- **Material:** informe, secciones 6 y 7, y `03_nn_v3.ipynb`.

### 5. Kevin: el ensamble (2')

- **Qué combina:** la versión oficial de cada modelo final: LightGBM v1, CatBoost v1, XGBoost v2 y la red v3.
- **Cómo:** pesos que minimizan el RMSE OOF de las predicciones continuas, y umbrales calculados de nuevo sobre la combinación. Pesos: red v3 41 %, CatBoost 23 %, XGBoost v2 19 %, LightGBM 17 %. La red se lleva el mayor peso porque es la que menos se parece a los *boostings* (correlación 0.92–0.93, contra 0.95–0.98 entre *boostings*).
- **Resultado:** RMSE OOF **1.0372** (el mejor modelo solo, 1.0431), QWK validado por fold 0.4500 y **LB 0.43501**, el mejor del equipo: +0.0085 sobre la v1 del ensamble (0.42654) y sobre el mejor modelo individual (LightGBM, 0.42647).
- **Umbrales:** se compararon tres criterios (optimizados, por distribución y la mezcla). Empatan en validación; quedó el de distribución, que dio el mejor LB y no depende del corte inestable entre las clases 1 y 2.
- **Material:** informe, sección 11, y `04_ensamble.ipynb`.

### 6. Santi: el cierre (1')

- **Conclusiones:**
  1. El paso de predicción continua a clase (los umbrales) es la parte más frágil.
  2. El techo lo marcan las features más que el algoritmo: los modelos finales quedan todos en un rango chico.
  3. Combinar modelos es lo que más suma.
- **Limitaciones:** el ruido del LB (±0.018) y el optimismo del QWK OOF.
- **Material:** informe, secciones 12 a 14.

## Pendiente

- [x] Kevin termina el ensamble final (issues #3 y #5) y se actualizan los números de su bloque.
- [x] Pia pasa el XGBoost ajustado al notebook oficial (issue #1) y se actualizan los números de su bloque.
- [ ] Se arma la presentación y se asignan **slides específicas** a cada integrante en este documento.
- [ ] Confirmar la duración del oral y ajustar los tiempos.
