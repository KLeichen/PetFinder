---
title: "PetFinder.my Adoption Prediction — Informe de los modelos finales: LightGBM, CatBoost y red neuronal (versión 1 vs. versión 2)"
author: "Pia (LightGBM) y Candelaria (CatBoost y red neuronal) — equipo PetFinder"
date: "9 de diciembre de 2026"
lang: es
---

# Resumen ejecutivo

El objetivo es predecir la velocidad de adopción de mascotas (`AdoptionSpeed`, de 0 a 4) con la métrica Quadratic Weighted Kappa (QWK). Este informe documenta tres de los modelos finales del equipo (**LightGBM**, **CatBoost** y una **red neuronal**), cada uno en dos versiones, entrenados con las mismas features y los mismos folds. En las tres comparaciones la v2 intenta mejorar a la v1 con más semillas, más regularización o información nueva.

**Tabla 1: resumen de resultados.**

| Modelo | QWK OOF v1 → v2 | RMSE OOF v1 → v2 | Kaggle (Private) v1 → v2 | ¿La v2 es mejor? |
|---|---|---|---|---|
| LightGBM | 0.4435 → **0.4490** | 1.0441 → **1.0415** | **0.42647** → 0.41232 | Algo mejor en OOF, peor en Kaggle: no concluyente |
| CatBoost | **0.4468** → 0.4393 | 1.0431 → **1.0427** | pendiente | No: QWK peor, RMSE empatado |
| Red neuronal | **0.4438** → 0.4414 | 1.0457 → **1.0442** | pendiente | No: entrena mejor, QWK empatado |

Tres conclusiones atraviesan los tres modelos:

1. **Ninguna v2 es demostrablemente mejor ni peor que su v1.** Todas las diferencias de QWK (entre 0.002 y 0.008 en OOF; 0.014 en Kaggle) quedan dentro del ruido: el QWK de un mismo modelo varía entre folds con un desvío de ~0.028, y el del test de Kaggle tiene un ruido estimado de ±0.018.
2. **El paso de predicción continua a clase es la parte más frágil.** En LightGBM y en CatBoost, el QWK cambia mucho más que el RMSE, y la diferencia se explica sobre todo por el **umbral entre las clases 1 y 2**, que se mueve entre 1.98 y 2.17 según la versión.
3. **El techo lo marcan las features, no el algoritmo.** Tres familias de modelos muy distintas, con seis configuraciones, terminan entre 0.439 y 0.449 de QWK OOF con las mismas 283 features, y claramente arriba de los baselines (0.421 – 0.425). El XGBoost del equipo, con los hiperparámetros de la plantilla, queda apenas abajo (0.434).

# 1. Introducción y objetivo

PetFinder.my es un portal de Malasia donde se publican mascotas para adopción. La competencia de Kaggle *PetFinder.my Adoption Prediction* pide predecir cuánto tarda en adoptarse cada animal a partir de los datos de su publicación: atributos tabulares, descripción, fotos y metadata.

Dentro del trabajo en equipo, cada integrante entrena un modelo sobre las mismas features y los mismos folds, y al final se combinan en un ensamble. Este informe documenta los modelos finales y responde, para cada uno, tres preguntas:

1. ¿Qué cambió entre la primera y la segunda versión, y por qué?
2. ¿Esos cambios mejoraron el modelo?
3. ¿Qué conclusiones sirven para los próximos pasos y para el ensamble?

# 2. Datos

- **Fuente:** competencia *PetFinder.my Adoption Prediction* (Kaggle).
- **Tamaño:** 14.993 mascotas en train y 3.972 en test.
- **Variable objetivo:** `AdoptionSpeed`, ordinal de 0 a 4 (0 = mismo día · 1 = 1–7 días · 2 = 8–30 días · 3 = 31–90 días · 4 = no adoptada a los 100 días). Distribución en train: 2,7 % · 20,6 % · 26,9 % · 21,7 % · 28,0 %. La clase 0 es muy minoritaria.
- **Features:** las 283 que generan los notebooks comunes del equipo, de las cuales 16 son categóricas. El `00` aporta 171 (tabulares, agregados por rescatista y raza, texto, sentiment y metadata de Google Vision). El `01` suma 112 de procesamiento de imágenes y texto: calidad de foto (nitidez, brillo, colorido), embeddings de EfficientNet-B0 de la primera foto y de un transformer multilingüe de la descripción, publicaciones casi duplicadas y features relativas.
- **Particularidad clave:** ningún rescatista aparece a la vez en train y en test. Por eso la validación agrupa por rescatista.

# 3. Metodología común

Todos los modelos parten de la plantilla del equipo (`xx_modelo_PLANTILLA`) y comparten todo lo que no es el modelo en sí:

- **Validación:** 5 folds fijos generados una sola vez con `StratifiedGroupKFold`, agrupados por `RescuerID` y estratificados por el target (semilla 42). Tamaños: 3.189 · 3.375 · 2.789 · 2.609 · 3.031.
- **Enfoque de regresión:** el modelo predice un valor continuo. Después se buscan los **4 umbrales** que convierten esa predicción en clases 0–4 maximizando el QWK sobre las predicciones *out-of-fold* (OOF), con Nelder-Mead desde [0.5, 1.5, 2.5, 3.5].
- **Métrica:** QWK, la oficial de la competencia. Penaliza más los errores lejanos (predecir 4 cuando era 0) que los cercanos. Como complemento se reporta el **RMSE OOF**, que no depende de los umbrales.
- **Predicción de test:** promedio de los 5 modelos (uno por fold), con los umbrales ajustados en el OOF.

# 4. Panorama de resultados

**Tabla 2: métricas de todos los modelos del equipo.**

| Modelo | Versión | QWK OOF | RMSE OOF | QWK Kaggle (Private) |
|---|---|---|---|---|
| Baseline: Random Forest | v1 | 0.4208 | 1.0601 | 0.39375 |
| Baseline: Regresión Logística | v1 | 0.4248 | — | 0.39848 |
| LightGBM | v1 | 0.4435 | 1.0441 | **0.42647** |
| LightGBM | v2 | **0.4490** | **1.0415** | 0.41232 |
| XGBoost | v1 | 0.4343 | 1.0482 | pendiente |
| CatBoost | v1 | 0.4468 | 1.0431 | pendiente |
| CatBoost | v2 | 0.4393 | 1.0427 | pendiente |
| Red neuronal | v1 | 0.4438 | 1.0457 | pendiente |
| Red neuronal | v2 | 0.4414 | 1.0442 | pendiente |

*Datos de los baselines tomados de la tabla de resultados del README del equipo; los de XGBoost, del notebook `03_xgb`, que todavía no tiene versión 2 y no se analiza en este informe. El RMSE OOF de CatBoost se reconstruyó a partir del RMSE de cada fold que imprimen los notebooks, ponderado por el tamaño de cada fold: como los folds forman una partición, el cálculo es exacto salvo el redondeo a 4 decimales.*

![Figura 1](figuras/fig1_qwk_equipo.png)

*Figura 1: QWK OOF de todos los modelos del equipo. Las seis versiones de LightGBM, CatBoost y la red neuronal quedan concentradas entre 0.439 y 0.449, unos 0.02 arriba de los baselines; XGBoost v1 queda apenas abajo.*

# 5. LightGBM

## 5.1 Qué cambia entre la v1 y la v2, y por qué

La **v1** usa los hiperparámetros de la plantilla del equipo. La **v2** promedia 5 semillas, regulariza más, trata la raza y el estado como numéricas y selecciona features dentro de cada fold.

**Tabla 3: diferencias entre las dos versiones de LightGBM.**

| Aspecto | v1 (`03_lgbm`) | v2 (`03_lgbm_v2`) | Motivo del cambio |
|---|---|---|---|
| Modelos por fold | 1 (semilla 42) | 5 semillas promediadas | Reducir la varianza del modelo: el QWK de la v1 variaba mucho entre folds (0.408 a 0.483). |
| `num_leaves` | 70 | 31 | Árboles más chicos: 70 hojas es mucho para ~12.000 filas de entrenamiento por fold. |
| `min_child_samples` | 20 (default) | 40 | Evitar hojas basadas en pocos casos. |
| `colsample_bytree` | 0.6 | 0.4 | Que cada árbol vea menos features y dependa menos de unas pocas. |
| `reg_lambda` (L2) | 0 | 2 | Penalizar hojas con valores extremos. |
| `Breed1`, `Breed2`, `State` | Categóricas | Numéricas | `Breed1` era la 3ª feature más importante de la v1. Con cientos de razas, LightGBM arma agrupaciones de categorías a medida de cada fold, con riesgo de sobreajuste. La raza ya tiene frecuencia y agregados como features. |
| Resto de las categóricas | Sin suavizado | `min_data_per_group=50`, `cat_smooth=20` | Mismo motivo, para las categóricas de pocos niveles. |
| Features usadas | Las 283 | ~205 por fold | En cada fold, un LightGBM rápido entrenado **solo con la parte de train del fold** elige las features que acumulan el 98 % del gain. Hacerlo dentro del fold evita fuga de información. |
| Umbrales para test | Optimizados en OOF | Optimizados en OOF, más una alternativa por distribución (`submission_dist.csv`) | Probar un criterio de corte que reproduzca la proporción de clases de train. |

## 5.2 Resultados

Las dos versiones superan claramente a los baselines en QWK OOF, por unos 0.02–0.03. Entre ellas, la v2 gana en validación cruzada y pierde en Kaggle (Figura 2).

![Figura 2](figuras/fig2_lgbm_oof_vs_kaggle.png)

*Figura 2: QWK de cada versión de LightGBM en validación cruzada y en el test de Kaggle. Las líneas se cruzan: la v2 queda arriba en el OOF y abajo en Kaggle. Las barras verticales marcan el rango de ±1 desvío que se esperaría solo por azar; las dos versiones se superponen.*

**Validación cruzada: la v2 mejora, pero poco.** La v2 mejora el QWK en 4 de los 5 folds (Figura 3) y baja el RMSE OOF de 1.0441 a 1.0415. Que el RMSE también mejore indica que la ganancia no depende solo de los umbrales.

![Figura 3](figuras/fig3_lgbm_qwk_por_fold.png)

*Figura 3: QWK por fold de cada versión de LightGBM. La v2 queda arriba en los folds 0, 2 y 4, prácticamente empatada en el 1 y abajo en el 3.*

La mejora es chica en relación con el ruido. Para estimarlo se hizo un *bootstrap* sobre las predicciones OOF: se remuestrearon rescatistas completos hasta juntar ~4.000 mascotas (el tamaño del test) y se recalculó el QWK de las dos versiones 1.000 veces. Resultados:

- La diferencia v2 − v1 promedia **+0.0054**, con un intervalo del 95 % de **[−0.0062, +0.0165]**, que incluye el cero.
- La v2 queda por encima de la v1 en el **83 %** de las réplicas.

Es decir, la v2 *probablemente* es algo mejor en validación cruzada, pero la evidencia no alcanza para afirmarlo con seguridad.

**Kaggle: la v2 cae, y la causa principal son los umbrales.** En el test de Kaggle la v1 obtuvo 0.42647 y la v2 0.41232: una diferencia de −0.014. Tres observaciones ayudan a interpretarla.

**a) Los dos modelos predicen casi lo mismo.** La correlación entre las predicciones continuas de la v1 y la v2 es de **0.981** en el OOF y **0.991** en test. Sin embargo, las dos submissions asignan la misma clase solo en el **85 %** de las mascotas. Si a las predicciones de la v2 se les aplican los umbrales de la v1, la coincidencia sube al **90 %**. Buena parte de la diferencia entre submissions la generan los umbrales, no el modelo.

**b) Los umbrales de la v2 reparten mal las clases en test.** El corte entre la clase 1 y la 2 quedó en 2.171 en la v2 y en 2.074 en la v1. Esa diferencia de 0.1 cambia mucho el reparto (Figura 4): la v2 asigna la clase 1 al **27,6 %** de test, cuando en train es el 20,6 %, y la clase 2 solo al **20,4 %**, cuando en train es el 26,9 %. La v1 queda mucho más cerca de la distribución real (21,4 % y 28,3 %).

![Figura 4](figuras/fig4_lgbm_distribucion_test.png)

*Figura 4: proporción de cada clase en train (real) y en las submissions de test de LightGBM. La v2 (naranja) sobrerrepresenta la clase 1 y subrepresenta la 2; la v1 (azul) sigue de cerca a train. Ninguna de las dos predice la clase 0.*

El mismo efecto se ve en el OOF (Figura 5): la v2 manda a la clase 1 al 35 % de las mascotas que en realidad son clase 2, contra el 28 % de la v1.

![Figura 5](figuras/fig5_lgbm_confusion.png)

*Figura 5: matrices de confusión OOF de LightGBM, en porcentaje de cada clase real. La v2 acierta más en los extremos (clase 1: 50 % contra 42 %; clase 4: 52 % contra 49 %) a costa de la clase 2 (26 % contra 34 %). En las dos, la columna de la clase 0 está vacía.*

**c) La diferencia está dentro del ruido del test.** El *bootstrap* estima que, en un test de ~4.000 mascotas, el QWK de un mismo modelo varía con un desvío de **±0.018** solo por qué mascotas tocan. La caída de 0.014 de la v2 es menor que ese desvío. Con una única submission por versión no se puede afirmar que la v2 generalice peor.

## 5.3 Otros hallazgos

- **Hipótesis descartada.** Se esperaba que las predicciones de test, al ser un promedio de 5 modelos, estuvieran más concentradas que las OOF, y que eso desajustara los umbrales. Los datos no lo confirman: el desvío de las predicciones es prácticamente igual en OOF y en test (v1: 0.533 y 0.540; v2: 0.525 y 0.539).
- **Optimismo del QWK OOF.** Ajustar los umbrales sobre el mismo OOF que se evalúa infla el resultado. Si los umbrales se ajustan en el 80 % de las mascotas y se evalúan en el 20 % restante (agrupando por rescatista), el QWK baja a 0.4394 en la v1 y a 0.4439 en la v2: un optimismo de ~0.004–0.005. *Esta estimación usa una partición agrupada reconstruida localmente, que no coincide exactamente con los folds del equipo.*
- **Los umbrales importan muchísimo.** Con cortes fijos en 0.5 / 1.5 / 2.5 / 3.5, el QWK OOF cae a 0.331 en las dos versiones. Con umbrales por distribución (que reproducen la proporción de clases de train) da 0.4424 en la v1 y 0.4479 en la v2, casi igual que con los optimizados.
- **Selección de features.** La v2 usó entre 203 y 207 features por fold. 66 no se eligieron en ningún fold, entre ellas casi todas las palabras clave de la descripción (`desc_kw_*`), los indicadores `has_*` (foto, video, sentiment, metadata) y las etiquetas de perro y gato de Google Vision.
- **Importancia de las features.** En las dos versiones la feature más importante es `age_pct_in_breed` (la edad relativa a otras mascotas de la misma raza), seguida de `img_emb_4`, un componente del embedding de la foto. En la v1, `Breed1` como categórica era la 3ª; en la v2, convertida a numérica, sale del top 30, y su lugar lo toman agregados por raza (`breed_combo_freq`, `breed1_fee_mean`). Casi la mitad del top 30 de las dos versiones son features del `01` (procesamiento de imágenes y texto).

# 6. CatBoost

## 6.1 Por qué CatBoost

CatBoost es un *gradient boosting* como LightGBM, pero codifica las variables categóricas de forma nativa con *ordered target statistics*: reemplaza cada categoría por el promedio del target calculado solo con filas "anteriores" en un orden aleatorio, lo que evita fuga de información. Además arma combinaciones de categóricas automáticamente. Con 16 categóricas (raza, color, estado, etc.) era un candidato natural.

## 6.2 Qué cambia entre la v1 y la v2

**Tabla 4: diferencias entre las dos versiones de CatBoost.**

| Aspecto | v1 (`03_catboost`) | v2 (`03_catboost_v2`) | Motivo del cambio |
|---|---|---|---|
| Modelos por fold | 1 (semilla 42) | 3 semillas promediadas (42, 43, 44) | Reducir la variación al azar de una sola corrida. |
| Descripción | Solo las features de texto del `01` (TF-IDF + SVD, embeddings) | Además, la `Description` original como `text_features` | CatBoost arma su propio vocabulario y lo convierte en features dentro de cada fold, sin fuga. |
| Input adicional | — | Datos de la competencia (para leer la descripción) | Los parquet del `01` no traen el texto original. |
| Hardware | CPU | GPU | Para que las 3 semillas con texto corrieran en un tiempo razonable. |
| Hiperparámetros | `learning_rate` 0.03, `depth` 6, `l2_leaf_reg` 3, *early stopping* de 200 | Iguales | Para que la comparación aísle los dos cambios. |

En las dos versiones, las categóricas con faltantes se pasan como la categoría `"nan"`. Esto corrige un error de la plantilla: con columnas de tipo `category`, `astype(str)` deja los NaN sin convertir y CatBoost falla.

## 6.3 Resultados

**Tabla 5: métricas de las dos versiones de CatBoost.**

| | v1 | v2 | Diferencia |
|---|---|---|---|
| QWK OOF | **0.4468** | 0.4393 | −0.0075 |
| RMSE OOF | 1.0431 | **1.0427** | −0.0004 |
| Folds en que sube el QWK | | 2 de 5 | |
| Diferencia media de QWK por fold (± desvío) | | −0.0081 ± 0.011 | |
| Mejor iteración (por fold) | 562 – 940 | 530 – 1.633 | |
| Variable más importante | `age_pct_in_breed` | `desc_text` | |

![Figura 6](figuras/fig6_qwk_por_fold_catboost_nn.png)

*Figura 6: QWK por fold de cada versión de CatBoost (izquierda) y de la red neuronal (derecha). En CatBoost, la v2 sube en los folds 0 y 1 (casi empatada) y baja en los otros tres, con caídas grandes en los folds 2 y 4. En la red neuronal, la v2 sube en los folds 2 y 4 y baja en el resto.*

**a) El QWK baja, pero la predicción continua no empeora.** El RMSE OOF de la v2 es prácticamente igual al de la v1 (−0.0004), y mejora en 3 de los 5 folds. Si el texto hubiera hecho sobreajustar al modelo, el RMSE de validación tendría que haber subido. Lo que cambia es sobre todo cómo se cortan las clases.

**b) El corte entre las clases 1 y 2 se corrió.** En la v2 ese umbral quedó en **1.98**, contra **2.15** en la v1 (Figura 7). Con un corte más bajo, las mascotas con predicción entre 1.98 y 2.15 pasan de la clase 1 a la 2. Es el mismo fenómeno que en LightGBM (sección 5.2), pero en sentido contrario: allí el corte de la v2 subió 0.1 y acá bajó 0.16.

![Figura 7](figuras/fig7_umbrales.png)

*Figura 7: umbrales optimizados de las seis versiones sobre la predicción continua. El corte entre las clases 1 y 2 (banda gris) es el que más se mueve: va de 1.98 (CatBoost v2) a 2.17 (LightGBM v2). En la red neuronal, los umbrales de las dos versiones son casi iguales.*

**c) El texto pasa a ser la variable más importante, pero no aporta información nueva.** En la v2, `desc_text` queda **1ª de 284** en importancia, por encima de `age_pct_in_breed`, que era la 1ª en la v1 (Figura 8). Que una variable sea muy usada y el RMSE no mejore indica que reemplaza a otras que ya contenían la misma información: el `01` ya resume la descripción con TF-IDF, SVD y un embedding de un transformer multilingüe. Coincide con lo que encontró LightGBM v2, cuya selección de features descartó casi todas las palabras clave de la descripción.

![Figura 8](figuras/fig8_importancia_catboost.png)

*Figura 8: importancia media de las 25 variables principales de CatBoost en la v1 (izquierda) y la v2 (derecha), tal como las grafican los notebooks. En naranja, las features del `01` (y en la v2, el texto). Además del texto en la v2, en las dos versiones las primeras posiciones las ocupan la edad relativa a la raza, un componente del embedding de la foto (`img_emb_4`) y agregados por rescatista y por raza, igual que en LightGBM.*

**d) La diferencia está dentro del ruido.** La caída media por fold (−0.0081) es menor que su desvío entre folds (0.011): con solo 5 folds, una prueba *t* pareada da t ≈ −1.6, lejos de ser significativa. Para comparar, el QWK de un mismo modelo varía entre folds con un desvío de ~0.028.

# 7. Red neuronal (MLP)

## 7.1 Por qué una red neuronal

Es la única familia de modelos del equipo que no es de árboles. En datos tabulares suele quedar algo abajo de los *boostings*, pero se equivoca de forma distinta, y eso es lo que más aporta a un ensamble.

**Arquitectura común a las dos versiones:** cada categórica pasa por una capa de *embedding* (un vector aprendido por categoría, de tamaño hasta 16). Las numéricas se imputan con la mediana, se les agrega un indicador por cada columna con faltantes y se transforman a distribución normal con `QuantileTransformer`. Todo ese preprocesamiento se ajusta **solo con el train de cada fold**. Siguen capas lineales con `BatchNorm`, activación `SiLU` y `Dropout`, y una salida continua con pérdida MSE. Se entrena con AdamW; el *learning rate* baja a la mitad cuando la validación se estanca, y el *early stopping* se queda con la mejor época. Se promedian 3 semillas por fold, y la salida arranca en el promedio del target para converger más rápido.

## 7.2 Qué cambia entre la v1 y la v2

**Tabla 6: diferencias entre las dos versiones de la red neuronal.** El código es idéntico; solo cambian los hiperparámetros.

| Parámetro | v1 (`03_nn`) | v2 (`03_nn_v2`) | Motivo del cambio |
|---|---|---|---|
| Capas ocultas | 512 → 256 → 64 | 256 → 128 | Red más chica: memoriza menos. |
| Dropout | 0.3 | 0.5 | Más regularización. |
| Learning rate | 1e-3 | 3e-4 | Pasos más chicos: aprende más despacio. |
| Weight decay | 1e-4 | 1e-2 | Penaliza más los pesos grandes. |
| Tamaño de lote | 256 | 512 | Gradientes menos ruidosos. |
| Épocas máx. / paciencia | 60 / 8 | 100 / 12 | Margen para seguir mejorando con un *learning rate* más bajo. |
| Hardware | CPU | GPU | Sin efecto buscado; se menciona porque cambia levemente los resultados. |

**Motivo general:** en la v1, la mejor época cayó **entre la 1 y la 4** en los 15 entrenamientos, y el RMSE de validación subía desde el principio (Figura 9, izquierda). La red memorizaba el train casi de inmediato.

## 7.3 Resultados

**Tabla 7: métricas de las dos versiones de la red neuronal.**

| | v1 | v2 | Diferencia |
|---|---|---|---|
| QWK OOF | **0.4438** | 0.4414 | −0.0024 |
| RMSE OOF | 1.0457 | **1.0442** | −0.0015 |
| Folds en que sube el QWK | | 2 de 5 | |
| Diferencia media de QWK por fold (± desvío) | | −0.0028 ± 0.0098 | |
| Mejor época | 1 – 4 | 8 – 27 (promedio 15.9) | |
| Exactitud OOF (clase exacta) | **38,6 %** | 37,5 % | |

**a) La v2 resolvió el sobreajuste.** Las curvas de validación ahora bajan durante unas 15 épocas y se estabilizan, en lugar de subir desde la primera (Figura 9). El RMSE OOF mejora levemente (−0.0015).

![Figura 9](figuras/fig9_curvas_nn.png)

*Figura 9: RMSE de validación por época, una línea por fold y semilla, tal como lo grafican los notebooks. Izquierda, v1: el error sube casi desde el principio. Derecha, v2: baja y se estabiliza. Las líneas se agrupan por fold: el fold 3 es el más difícil en las dos versiones.*

**b) Pero el QWK no mejora.** La v2 sube en 2 de 5 folds (Figura 6, derecha) y la diferencia media (−0.0028) es mucho menor que su desvío (0.0098); una prueba *t* pareada da t ≈ −0.6. Es un empate.

**c) La v2 reparte un poco distinto las clases altas.** En las matrices de confusión (Figura 10), la v2 asigna la clase 4 al 24,1 % de las mascotas (la v1, al 27,4 %; en train es el 28,0 %) y la clase 3 al 27,5 % (la v1, al 24,9 %; en train es el 21,7 %). Por eso acierta menos la clase 4 (51 % contra 56 %) y algo más la 3 (31 % contra 29,5 %). El cambio viene del umbral entre las clases 3 y 4, que sube de 2.87 a 2.91 (Figura 7).

![Figura 10](figuras/fig10_confusion_nn.png)

*Figura 10: matrices de confusión OOF de la red neuronal, en porcentaje de cada clase real. Las dos versiones se parecen mucho. Ninguna predice la clase 0.*

# 8. Comparación entre modelos

- **Los umbrales son el punto débil de todos.** En LightGBM, la v2 gana en RMSE pero pierde en Kaggle por el corte entre las clases 1 y 2. En CatBoost, la v2 empata en RMSE pero pierde en QWK por el mismo corte. Ese umbral varía entre 1.98 y 2.17 entre versiones (Figura 7), y un corrimiento de 0.1 mueve entre 6 y 8 puntos porcentuales de mascotas de una clase a otra.
- **El RMSE es la medida más estable para comparar versiones.** En las tres comparaciones, el RMSE de la v2 es igual o algo mejor que el de la v1 (−0.0026, −0.0004 y −0.0015), mientras que el QWK sube en un caso y baja en dos. El QWK suma el efecto del modelo y el de los umbrales; el RMSE mide solo el modelo.
- **Las mismas variables dominan en los dos boostings.** En LightGBM y en CatBoost, las más importantes son `age_pct_in_breed`, `img_emb_4` y agregados por rescatista y por raza. Las features del `01` ocupan casi la mitad de los primeros puestos.
- **El texto de la descripción ya está aprovechado.** La selección de features de LightGBM v2 descartó casi todas las palabras clave de la descripción, y el texto crudo en CatBoost v2 no mejoró la predicción. La información útil del texto ya está en las features del `01`.
- **Promediar semillas no alcanza para mejorar el QWK.** Las tres v2 promedian varias semillas (5 en LightGBM, 3 en CatBoost y 3 en la red, que ya las usaba en la v1), pero solo LightGBM mejoró en OOF, y cambiando varias cosas a la vez.
- **Ningún modelo predice la clase 0.** Con los umbrales optimizados, el primer corte queda entre 0.34 y 0.46 en todas las versiones, por debajo de casi todas las predicciones. Para el QWK el costo es bajo, porque confundir 0 con 1 penaliza poco, pero ningún modelo sirve para identificar las adopciones del mismo día.

# 9. Discusión y limitaciones

- **Una sola submission por versión.** El score de Kaggle es una única medición sobre ~4.000 mascotas, con un ruido de ±0.018. Comparar versiones con una sola submission cada una es poco confiable para diferencias de este tamaño.
- **Varios cambios a la vez.** Ninguna v2 cambia una sola cosa: LightGBM cambia cinco aspectos, CatBoost dos más el hardware, y la red seis hiperparámetros más el hardware. No se puede atribuir el resultado a ningún cambio en particular. LightGBM (`SEEDS`, `HIGH_CARD_AS_NUM`, `SELECT_FEATURES`) y CatBoost (`N_SEEDS`, `USAR_TEXTO`) tienen flags para separar los efectos, pero esas corridas no se hicieron.
- **CPU vs. GPU.** Las v2 de CatBoost y de la red corrieron en GPU, y sus v1 en CPU. CatBoost y PyTorch no dan exactamente lo mismo en los dos, y para diferencias de milésimas eso solo ya puede mover el resultado.
- **Pocas observaciones para comparar.** Con 5 folds, cualquier prueba de diferencias por fold tiene muy poca potencia.
- **Análisis desparejos entre modelos.** Para LightGBM se analizaron las predicciones OOF y de test (correlaciones, *bootstrap*, umbrales alternativos). Las corridas de CatBoost y de la red se guardaron con *Quick Save*, que no conserva los archivos de salida, así que para esos modelos solo se usa lo que imprimen los notebooks y todavía no hay scores de Kaggle.
- **Optimismo de la validación.** Los umbrales y el *early stopping* se ajustan sobre los mismos folds que se evalúan. Esto infla el QWK OOF (~0.004–0.005 según la estimación de LightGBM) de forma parecida en todos los modelos, así que la comparación sigue siendo válida, pero el valor absoluto es optimista.
- **Fuga de información.** Ninguna feature usa el target fuera de los folds; la selección de features de LightGBM, el texto de CatBoost y el preprocesamiento de la red se ajustan dentro de cada fold, y los folds agrupan por rescatista. No se detectaron fugas.

# 10. Conclusiones y trabajo futuro

**Conclusiones**

1. **Ninguna v2 es claramente mejor que su v1.** LightGBM v2 mejora algo en OOF y empeora en Kaggle; CatBoost v2 y la red v2 empatan en RMSE y bajan algo en QWK. Todas las diferencias están dentro del ruido.
2. **El paso de predicción continua a clase es la parte más frágil.** Las diferencias de QWK entre versiones se explican más por los umbrales, sobre todo el corte entre las clases 1 y 2, que por las predicciones continuas, que en LightGBM tienen una correlación de 0.99 entre versiones.
3. **La red neuronal v2 entrena mejor, pero no predice mejor.** Corrige el sobreajuste y mejora levemente el RMSE, con un QWK empatado.
4. **El techo lo marcan las features.** Los tres modelos de este informe quedan entre 0.439 y 0.449 de QWK OOF (y XGBoost en 0.434), unos 0.01–0.02 arriba de los baselines. Más ganancia probablemente requiera features nuevas o combinar los modelos, no ajustar más cada algoritmo.

**Implicancias para el ensamble.** El notebook de ensamble combina las **predicciones continuas** de los modelos y **vuelve a ajustar los umbrales** sobre la combinación. Por eso los problemas de umbrales de cada versión no se trasladan al ensamble, y lo más pertinente para elegir es el RMSE OOF. Como las dos versiones de cada modelo guardan sus archivos con el mismo nombre (`oof_<modelo>.csv`, `test_<modelo>.csv`), hay que agregar como input **una sola versión por modelo**:

| Modelo | Versión sugerida | Motivo |
|---|---|---|
| LightGBM | v2 | Mejor RMSE y QWK OOF. |
| CatBoost | v1 | RMSE empatado; la v1 es más simple, corre en CPU, no necesita el input de la competencia y tarda unas 3 veces menos. |
| Red neuronal | v2 | Mejor RMSE y entrenamiento más estable, con QWK empatado. |

Las versiones elegidas tienen que estar guardadas en Kaggle con *Save & Run All* para que el ensamble encuentre sus archivos.

**Próximos pasos sugeridos**

1. Volver a correr CatBoost y la red con *Save & Run All*, enviarlos a Kaggle y completar la columna LB.
2. Hacer que los umbrales sean más estables: por ejemplo, promediar los umbrales obtenidos en varios *bootstraps* del OOF, o ajustarlos con varios puntos de partida en lugar de una sola corrida de Nelder-Mead. Esto beneficia a todos los modelos y al ensamble.
3. Subir a Kaggle el `submission_dist.csv` de LightGBM v2 (umbrales por distribución). Si se acerca o supera a la v1, confirma que la caída era de umbrales y no del modelo.
4. Correr las ablaciones con los flags de LightGBM y CatBoost para saber qué cambio aporta y cuál no, siempre en el mismo hardware.
5. Para comparar versiones en el futuro, priorizar el RMSE y el QWK OOF por fold, y tomar el score de Kaggle como un control con su margen de ruido, no como criterio único.

# Anexo: reproducibilidad

- **Notebooks** (repositorio del equipo `KLeichen/PetFinder`, con sus salidas):
  - LightGBM: `03_lgbm.ipynb` (v1) y `03_lgbm_v2.ipynb` (v2). En Kaggle: `03_lightgbm` y `03_v2_lightgbm`.
  - CatBoost: `03_catboost.ipynb` (v1) y `03_catboost_v2.ipynb` (v2).
  - Red neuronal: `03_nn.ipynb` (v1) y `03_nn_v2.ipynb` (v2).
- **Input:** salida del notebook `kevinleichen/01-pre-procesamiento` (`train_features_v1.parquet`, `test_features_v1.parquet`, `feature_list_v1.json`). CatBoost v2 suma los datos de la competencia, solo para leer `Description`.
- **LightGBM:** Kaggle, CPU. Regresión, `learning_rate` 0.01, hasta 5.000 árboles con *early stopping* de 200 rondas sobre el fold de validación. Semillas: 42 en la v1; 42, 7, 123, 2024 y 31337 en la v2.
- **CatBoost:** Kaggle; v1 en CPU, v2 en GPU. Regresión RMSE, hasta 5.000 iteraciones con *early stopping* de 200, `learning_rate` 0.03, `depth` 6, `l2_leaf_reg` 3, Bernoulli con `subsample` 0.8. Semillas: 42 en la v1; 42, 43 y 44 en la v2.
- **Red neuronal:** Kaggle; v1 en CPU, v2 en GPU. PyTorch, pérdida MSE, AdamW, `ReduceLROnPlateau` (factor 0.5, paciencia 3). Semillas 42, 43 y 44 en las dos versiones.
- **Scores de Kaggle:** *Late Submission* del `submission.csv` de cada notebook (9 de diciembre de 2026). La competencia está cerrada y solo devuelve el Private Score.
- **Análisis adicionales de LightGBM** (correlaciones, distribución de clases, *bootstrap*, umbrales alternativos): calculados sobre `oof_lgbm.csv`, `test_lgbm.csv` y `submission.csv` de cada versión, con las etiquetas de `train.csv` de la competencia. El *bootstrap* usa 1.000 réplicas, remuestreando rescatistas completos hasta ~3.972 mascotas.
- **XGBoost:** solo se usa su QWK y RMSE OOF (notebook `03_xgb.ipynb`), como referencia en la Tabla 2 y la Figura 1.
- **Datos de CatBoost y de la red neuronal:** QWK, RMSE, umbrales, mejores iteraciones o épocas, matrices de confusión e importancias, tal como los imprimen los notebooks. El RMSE OOF de CatBoost se reconstruyó del RMSE por fold.
- **Figuras:** las Figuras 2 a 5 son las del informe original de LightGBM. Las Figuras 8 y 9 son los gráficos originales de los notebooks. Las Figuras 1, 6, 7 y 10 se generaron a partir de los valores impresos por los notebooks.
