---
title: "PetFinder.my Adoption Prediction — Informe de los modelos: LightGBM, CatBoost, red neuronal, XGBoost, baselines de regresión logística y Random Forest, y ensamble"
author: "Pia (LightGBM y XGBoost), Candelaria (CatBoost y red neuronal) Santi (regresión logística) y Kevin (Random Forest y ensamble) — equipo PetFinder"
date: "9 de diciembre de 2026"
lang: es
---

# Resumen ejecutivo

El objetivo es predecir la velocidad de adopción de mascotas (`AdoptionSpeed`, de 0 a 4) con la métrica Quadratic Weighted Kappa (QWK). Este informe documenta los cuatro modelos finales del equipo, entrenados con las mismas features y los mismos folds: **LightGBM**, **CatBoost** y una **red neuronal**, cada uno en dos versiones, y **XGBoost**, por ahora en una sola versión. En las tres comparaciones de versiones, la v2 intenta mejorar a la v1 con más semillas, más regularización o información nueva. También documenta los dos baselines, **regresión logística** (sección 9) y **Random Forest** (sección 10), que fijan el piso que los modelos finales tienen que superar, y el **ensamble** final (sección 11).

**Tabla 1: resumen de resultados.**

| Modelo | QWK OOF v1 → v2 | RMSE OOF v1 → v2 | Kaggle (Private) v1 → v2 | ¿La v2 es mejor? |
|---|---|---|---|---|
| LightGBM | 0.4435 → **0.4490** | 1.0441 → **1.0415** | **0.42647** → 0.41232 | Algo mejor en OOF, peor en Kaggle: no concluyente |
| CatBoost | **0.4468** → 0.4393 | 1.0431 → **1.0427** | 0.41816 → no se envió | No: QWK peor, RMSE empatado. Se usa la v1 |
| Red neuronal | **0.4438** → 0.4414 | 1.0457 → **1.0442** | 0.40973 → no se envió | No: entrena mejor, QWK empatado. Se usa la v1 |
| XGBoost | 0.4343 (solo v1) | 1.0482 | 0.41258 | — (sin v2; queda debajo de LightGBM en los 5 folds) |
| *Baseline:* regresión logística | 0.4248 (solo v1) | 1.0689 | 0.39848 | — (piso de referencia; todos los modelos finales la superan) |
| *Baseline:* Random Forest | 0.4208 (solo v1) | 1.0601 | 0.39375 | — (piso de referencia; empata con la regresión logística) |
| **Ensamble** (LightGBM v1 + CatBoost v1 + XGBoost v1) | 0.4487 (validado por fold) | **1.0406** | **0.42654** | — (mejor submission del equipo, empatada con LightGBM v1) |

*Las v2 de CatBoost y de la red neuronal no se enviaron a Kaggle: como no mejoraron a sus v1, el equipo se quedó con las v1.*

Tres conclusiones atraviesan los tres modelos:

1. **Ninguna v2 es demostrablemente mejor ni peor que su v1.** Todas las diferencias de QWK (entre 0.002 y 0.008 en OOF; 0.014 en Kaggle) quedan dentro del ruido: el QWK de un mismo modelo varía entre folds con un desvío de ~0.028, y el del test de Kaggle tiene un ruido estimado de ±0.018.
2. **El paso de predicción continua a clase es la parte más frágil.** En LightGBM y en CatBoost, el QWK cambia mucho más que el RMSE, y la diferencia se explica sobre todo por el **umbral entre las clases 1 y 2**, que se mueve entre 1.98 y 2.17 según la versión.
3. **El techo lo marcan las features, no el algoritmo.** Tres familias de modelos muy distintas, con seis configuraciones, terminan entre 0.439 y 0.449 de QWK OOF con las mismas 283 features, y claramente arriba de los baselines (0.421 – 0.425). El XGBoost del equipo, con los hiperparámetros de la plantilla, queda apenas abajo (0.434): aprende de las mismas variables y su diferencia con LightGBM, aunque chica, es consistente en los 5 folds (sección 8).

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
| Baseline: Regresión Logística | v1 | 0.4248 | 1.0689 | 0.39848 |
| LightGBM | v1 | 0.4435 | 1.0441 | 0.42647 |
| LightGBM | v2 | 0.4490 | 1.0415 | 0.41232 |
| XGBoost | v1 | 0.4343 | 1.0482 | 0.41258 |
| CatBoost | v1 | 0.4468 | 1.0431 | 0.41816 |
| CatBoost | v2 | 0.4393 | 1.0427 | no se envió |
| Red neuronal | v1 | 0.4438 | 1.0457 | 0.40973 |
| Red neuronal | v2 | 0.4414 | 1.0442 | no se envió |
| **Ensamble** | v1 | **0.4501** (validado por fold: 0.4487) | **1.0406** | **0.42654** |

*Datos de los baselines tomados de la tabla de resultados del README del equipo y, en el caso de la regresión logística, del notebook `02_logreg`, que se analiza en la sección 9, y en el del Random Forest, del notebook `02_rf`, que se analiza en la sección 10; los de XGBoost, del notebook `03_xgb`, que todavía no tiene versión 2 y se analiza en la sección 8. El RMSE OOF de CatBoost y el de la regresión logística se reconstruyeron a partir del RMSE de cada fold que imprimen los notebooks, ponderado por el tamaño de cada fold: como los folds forman una partición, el cálculo es exacto salvo el redondeo a 4 decimales. Las v2 de CatBoost y de la red neuronal no se enviaron a Kaggle porque no mejoraron a sus v1. Los datos del ensamble son los del notebook `04_ensamble` (sección 11).*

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

# 8. XGBoost

## 8.1 Por qué XGBoost

XGBoost es, como LightGBM y CatBoost, un *gradient boosting* de árboles: entrena árboles de decisión de a uno, y cada árbol nuevo corrige los errores que dejaron los anteriores. Lo que lo distingue de los otros dos es **cómo crece cada árbol**:

- **XGBoost** crece por niveles (*depth-wise*): divide todos los nodos de un nivel antes de pasar al siguiente, hasta la profundidad máxima. Los árboles quedan balanceados y su tamaño lo controla `max_depth`.
- **LightGBM** crece por hojas (*leaf-wise*): siempre divide la hoja que más reduce el error, aunque el árbol quede desbalanceado. Su tamaño lo controla `num_leaves`.
- **CatBoost** usa árboles simétricos, con la misma condición en todos los nodos de un nivel.

Con las mismas features, estas diferencias hacen que cada algoritmo encuentre interacciones algo distintas y se equivoque en casos distintos. Esa diversidad es lo que se busca para el ensamble: por eso el equipo incluyó XGBoost aunque sea parecido a LightGBM.

## 8.2 Cómo se armó

El notebook `03_xgb` es una copia de la plantilla del equipo (`xx_modelo_PLANTILLA`). Igual que en el resto de los modelos, **la carga, los folds, la optimización de umbrales y el guardado son los de la plantilla y no se tocaron**, así que los resultados se comparan directamente con los demás. Solo se modificaron las secciones editables:

1. **Configuración:** `MODELO = 'xgb'`, semilla 42 y 5 folds. Además se cargaron como referencia los resultados de LightGBM y CatBoost, para compararlos en el mismo notebook.
2. **Features:** las 283 del `01`, sin features propias. Las 16 categóricas se pasan con tipo `category`, y XGBoost las trata de forma nativa (`enable_categorical=True`): en vez de convertirlas en números o en columnas 0/1, busca en cada división la mejor forma de separar las categorías en dos grupos.
3. **Modelo:** la rama XGBoost de la plantilla, sin cambios en los hiperparámetros (Tabla 8). Solo se agregó que guarde, en cada fold, la importancia de cada feature y la iteración en la que cortó el *early stopping*.
4. **Análisis (sección nueva del notebook):** RMSE y QWK por fold, una tabla comparativa contra los otros modelos del equipo, la distribución de clases predichas, la matriz de confusión y el top 30 de features.
5. **Umbrales para test (sección nueva):** además del `submission.csv` oficial, genera un `submission_dist.csv` con umbrales que reproducen la proporción de clases de train. Se agregó después de ver lo que pasó con LightGBM v2 en Kaggle (sección 5.2), para poder comparar los dos criterios de corte en el leaderboard.

## 8.3 Hiperparámetros y criterios de elección

**No se hizo búsqueda de hiperparámetros.** Se usaron los valores que trae la plantilla del equipo, con tres criterios:

- **Mismo protocolo que las otras v1.** LightGBM v1 y CatBoost v1 también arrancaron con los hiperparámetros de la plantilla. Así, la primera versión de cada algoritmo funciona como referencia limpia: las diferencias entre modelos se deben al algoritmo y no a cuánto se ajustó cada uno.
- **Valores razonables sin ajustar.** Son configuraciones habituales para *boosting* en datos tabulares de este tamaño: *learning rate* bajo con muchos árboles y *early stopping*, y submuestreo de filas y columnas.
- **Evitar sobreajustar la validación.** Con 5 folds y un QWK que varía bastante entre folds (desvío de ~0.028, ver sección 6.3), probar muchas combinaciones y quedarse con la mejor sobre esos mismos folds produce un CV optimista. Para una primera versión se priorizó tener un resultado comparable y honesto.

**Tabla 8: hiperparámetros de XGBoost y qué controla cada uno.**

| Parámetro | Valor | Qué controla | Por qué ese valor |
|---|---|---|---|
| Objetivo | `reg:squarederror` (default) | La función que minimiza: error cuadrático | Es el enfoque común del equipo: regresión y después umbrales. |
| `n_estimators` | 5000 | Cantidad máxima de árboles | Es solo un techo: el *early stopping* corta mucho antes (entre 783 y 1.238 árboles). |
| `learning_rate` | 0.01 | Cuánto aporta cada árbol nuevo | Bajo: aprende de a poco y generaliza mejor, a costa de necesitar más árboles. Es el mismo que en LightGBM. |
| `early_stopping_rounds` | 200 | Corta si el error de validación no mejora en 200 árboles seguidos | Evita entrenar de más. Se elige el número de árboles con el fold de validación, igual que en los otros modelos. |
| `max_depth` | 7 | Profundidad máxima de cada árbol (hasta 2⁷ = 128 hojas) | Permite interacciones de hasta 7 variables. Es el equivalente aproximado de `num_leaves=70` de LightGBM v1. |
| `subsample` | 0.8 | Proporción de filas que ve cada árbol | Agrega aleatoriedad para que los árboles no se parezcan tanto entre sí. |
| `colsample_bytree` | 0.6 | Proporción de features que ve cada árbol | Ídem, por columnas; con 283 features evita que todos los árboles usen las mismas. |
| `tree_method` | `hist` | Algoritmo para buscar las divisiones | Agrupa los valores en intervalos: es mucho más rápido y es el que permite categóricas nativas. |
| `enable_categorical` | `True` | Manejo nativo de las 16 categóricas | Evita tener que codificarlas a mano. |
| `min_child_weight`, `reg_lambda`, `gamma` | 1, 1, 0 (defaults) | Regularización: tamaño mínimo de las hojas, penalización L2 y ganancia mínima para dividir | No se tocaron. Es la regularización más baja razonable, y es una de las hipótesis para explicar el resultado (sección 8.5). |
| `random_state` | 42 | Semilla | La común del equipo. Una sola semilla, sin promediar. |

## 8.4 Resultados

**Tabla 9: XGBoost frente a LightGBM.**

| | XGBoost v1 | LightGBM v1 | LightGBM v2 |
|---|---|---|---|
| QWK OOF | 0.4343 | 0.4435 | **0.4490** |
| RMSE OOF | 1.0482 | 1.0441 | **1.0415** |
| QWK por fold | 0.402 – 0.460 | 0.408 – 0.483 | 0.430 – 0.495 |
| Árboles por fold (*early stopping*) | 783 – 1.238 | 635 – 973 | 684 – 1.490 |
| Umbrales optimizados | 0.41 · 2.12 · 2.47 · 2.93 | 0.40 · 2.07 · 2.50 · 2.94 | 0.46 · 2.17 · 2.48 · 2.89 |
| QWK OOF con umbrales por distribución | 0.4325 | 0.4424 | 0.4479 |
| QWK Kaggle (Private) | 0.41258 | **0.42647** | 0.41232 |

**a) XGBoost queda debajo de LightGBM de forma consistente.** Con los hiperparámetros de la plantilla, XGBoost es el más bajo de los modelos finales en QWK OOF (0.4343), aunque supera con claridad a los baselines (0.4208 y 0.4248). Contra LightGBM v1, que usa la misma lógica de configuración, **pierde en los 5 folds, tanto en QWK como en RMSE** (Figura 11).

![Figura 11](figuras/fig11_xgb_vs_lgbm_por_fold.png)

*Figura 11: QWK (izquierda) y RMSE (derecha) por fold de XGBoost v1 y LightGBM v1. XGBoost queda peor en todos los folds y en las dos métricas; la diferencia más grande está en el fold 2.*

A diferencia de las comparaciones v1 contra v2 de las secciones anteriores, acá la diferencia es sistemática:

- La caída media de QWK por fold es de **−0.0092**, con un desvío de 0.0075 entre folds. Una prueba *t* pareada da **t ≈ −2.8**, bastante más que en CatBoost (−1.6) o en la red (−0.6).
- El RMSE también es peor en los 5 folds (de +0.002 a +0.010). Por lo tanto, la diferencia no viene de los umbrales sino de la predicción continua.
- En un *bootstrap* por rescatista con el tamaño del test (1.000 réplicas, igual que en la sección 5.2), XGBoost queda debajo de LightGBM v1 en el **92 %** de las réplicas. La diferencia media es −0.0093, con un intervalo del 95 % de [−0.022, +0.002].

La conclusión es que, con esta configuración, XGBoost es **probablemente peor que LightGBM**, aunque por poco: el intervalo todavía roza el cero.

**Kaggle lo confirma.** XGBoost v1 obtuvo **0.41258** en el Private, 0.014 debajo de LightGBM v1 (0.42647). La diferencia cae dentro del intervalo que anticipaba el *bootstrap* ([−0.022, +0.002]) y va en la misma dirección que en los 5 folds. La caída de OOF a Kaggle (−0.022) es algo mayor que la de LightGBM v1 (−0.017), pero con un ruido de ±0.018 en el test esa diferencia no alcanza para decir que generalice peor. Queda prácticamente empatado con LightGBM v2 (0.41232), que tiene mejor OOF pero perdió en Kaggle por el umbral entre las clases 1 y 2.

**b) Reparte las clases razonablemente bien.** Los umbrales de XGBoost se parecen a los de LightGBM v1 (el corte entre las clases 1 y 2 queda en 2.12, en el medio del rango de 1.98 a 2.17 de la Figura 7). En test, con esos umbrales, asigna la clase 1 al 22,9 % (en train es el 20,6 %), la 2 al 24,6 % (26,9 %), la 3 al 25,7 % (21,7 %) y la 4 al 26,8 % (28,0 %). No muestra el desbalance que tuvo LightGBM v2 en la clase 1, aunque sobrerrepresenta la clase 3 en unos 4 puntos. Con umbrales por distribución el QWK OOF queda casi igual (0.4325 contra 0.4343), así que, como en los demás modelos, ese criterio no mejora el OOF y solo se puede evaluar en Kaggle.

**c) Errores parecidos a LightGBM, con algo más de clase 3.** En la matriz de confusión OOF, XGBoost acierta el 44 % de la clase 1, el 29 % de la 2, el 31 % de la 3 y el 49,5 % de la 4. LightGBM v1 acierta 42 %, 34 %, 29 % y 49 %, respectivamente. La mayor diferencia es que XGBoost manda más mascotas de clase 2 a la clase 3. Tampoco predice la clase 0.

**d) Las mismas variables dominan, pero las ordena distinto.** La feature más importante vuelve a ser `age_pct_in_breed`, y en el top 5 también están `age_vs_breed_mean` e `img_emb_4`, igual que en LightGBM (Figura 12). Pero hay diferencias notorias: `breed1_fee_mean`, `is_group` (si la publicación tiene más de un animal), `age_years` y `rescuer_desc_missing_ratio` suben mucho respecto de LightGBM. Solo 17 de las 30 features principales coinciden entre los dos modelos.

![Figura 12](figuras/fig12_xgb_importancia.png)

*Figura 12: las 15 features más importantes de XGBoost, con el puesto que ocupan en LightGBM v1. La edad relativa a la raza y el embedding de la foto encabezan en los dos; `is_group` y `age_years` están entre las primeras en XGBoost y casi al final en LightGBM.*

Hay que tener cuidado con esta comparación: **XGBoost mide la importancia como el gain medio por división, y LightGBM como el gain total**. Una variable binaria como `is_group` se usa en pocas divisiones, pero cada una separa mucho, así que sube en el ranking de XGBoost aunque aporte poco en total. La raza y el estado, que en LightGBM v1 eran categóricas muy importantes (`Breed1` era la 3ª), en XGBoost quedan en los puestos 32 y 36.

**e) Aporta poca diversidad al ensamble.** La correlación entre las predicciones continuas de XGBoost y LightGBM es de **0.966** con la v1 y **0.958** con la v2 en el OOF. Es algo menor que entre las dos versiones de LightGBM (0.981), así que XGBoost aporta algo distinto, pero no mucho. Para anticipar cuánto suma, se probó mezclar sus predicciones con las de LightGBM v2 (Figura 13): el mejor RMSE se logra con **20 % de XGBoost y 80 % de LightGBM v2**, y baja de 1.0415 a **1.0410**. Una mezcla mitad y mitad da un RMSE de 1.0421, peor que LightGBM v2 solo.

![Figura 13](figuras/fig13_mezcla_xgb_lgbm.png)

*Figura 13: RMSE OOF de la mezcla de XGBoost y LightGBM v2 según el peso de XGBoost. La curva baja apenas hasta un peso de 0.2 y después sube: XGBoost suma muy poco y, con mucho peso, empeora la mezcla.*

*El peso óptimo se eligió mirando el mismo OOF que se evalúa, así que la mejora de 0.0005 es optimista; es un indicio, no una estimación del ensamble final.*

## 8.5 Hallazgos y conclusiones sobre XGBoost

1. **Con los hiperparámetros de la plantilla, XGBoost es el modelo final más bajo** (QWK OOF 0.4343, RMSE 1.0482), y la diferencia con LightGBM es consistente: peor en los 5 folds y en las dos métricas. En Kaggle también queda debajo de LightGBM v1 (0.41258 contra 0.42647).
2. **La causa probable es la configuración, no el algoritmo.** No se verificó con corridas, pero hay dos hipótesis razonables:
   - Con `max_depth=7` y la regularización por defecto (`min_child_weight=1`, sin `gamma`), XGBoost puede armar hasta 128 hojas por árbol con muy pocos casos en cada una. LightGBM v1 tiene como máximo 70 hojas, y la v2, con 31 hojas y más regularización, fue la que mejor anduvo en OOF.
   - XGBoost usa solo 2 de las 283 features con gain nulo: prácticamente todas entran en algún árbol, incluidas las que la selección de LightGBM v2 descartó por aportar poco.
3. **Aprende lo mismo que los otros boostings.** La edad relativa a la raza, el embedding de la foto y los agregados por raza y por rescatista vuelven a ser lo más importante, lo que refuerza la conclusión de que el techo lo marcan las features.
4. **Su aporte al ensamble va a ser chico.** Está muy correlacionado con LightGBM (0.96–0.97) y, en una mezcla simple, conviene darle poco peso. Igual vale la pena incluirlo y dejar que el notebook de ensamble decida el peso con la matriz de correlación.

**Próximos pasos para una XGBoost v2**, cambiando de a un grupo de parámetros por vez para poder atribuir el efecto:

- Árboles más chicos y más regularizados: `max_depth` 4 a 6, `min_child_weight` 5 a 10, `reg_lambda` 2 a 5.
- `colsample_bytree` 0.4, como en LightGBM v2.
- Promediar varias semillas por fold.
- Subir a Kaggle `submission.csv` y `submission_dist.csv` para completar la columna LB.

# 9. Baseline: regresión logística

## 9.1 Para qué sirve un baseline

Los baselines (`02_*`) no entran al ensamble: fijan el **piso de QWK** que cualquier modelo final tiene que superar. Si un modelo complejo no le gana con claridad a uno simple con las mismas features y los mismos folds, la complejidad no se justifica. El equipo tiene dos: una regresión logística (`02_logreg`), que se documenta en esta sección, y un Random Forest (`02_rf`), que se documenta en la sección 10.

La regresión logística es el modelo más simple del equipo: es **lineal**, así que no puede capturar interacciones entre variables (por ejemplo, que la edad pese distinto según la raza) salvo que ya vengan armadas como features. Justamente por eso es una buena referencia: mide cuánto se puede sacar de las 283 features sin ningún modelo no lineal.

## 9.2 Cómo se armó

`02_logreg` es una copia de la plantilla con `MODELO = 'logreg'` y **sin ningún otro cambio**: usa la rama de regresión logística que ya trae la plantilla, las 283 features del `01` y los folds comunes. A diferencia del resto, **no es una regresión sino una clasificación**:

1. **Preprocesamiento** (ajustado solo con el train de cada fold, dentro del *pipeline*):
   - Las 16 categóricas se convierten en columnas 0/1 (*one-hot*). Las categorías con menos de 20 casos se agrupan en una sola (`min_frequency=20`), para no crear cientos de columnas con muy pocos datos (razas raras, por ejemplo). Las categorías que aparecen en validación o test y no en train se ignoran.
   - Las numéricas se estandarizan (media 0, desvío 1). Los faltantes se reemplazan por −1 antes de estandarizar.
2. **Modelo:** `LogisticRegression` multinomial: estima la probabilidad de cada una de las 5 clases.
3. **Predicción continua:** para que se pueda tratar igual que los demás modelos, se devuelve el **valor esperado** de la clase, Σ pₖ·k. Por ejemplo, si el modelo da 50 % a la clase 2 y 50 % a la 4, la predicción es 3. Sobre ese valor se ajustan los mismos 4 umbrales que en el resto de los modelos.

**Tabla 10: hiperparámetros de la regresión logística.** Son los de la plantilla; no se hizo búsqueda.

| Parámetro | Valor | Qué controla |
|---|---|---|
| `C` | 0.5 | Inversa de la regularización L2: cuanto más bajo, más se achican los coeficientes. 0.5 regulariza algo más que el default (1), razonable con cientos de columnas después del *one-hot*. |
| `max_iter` | 2000 | Iteraciones máximas del optimizador (`lbfgs`). Con tantas columnas, el default (100) puede no converger. |
| `min_frequency` (*one-hot*) | 20 | Casos mínimos para que una categoría tenga su propia columna. |
| Imputación de numéricas | −1 | Valor que reemplaza a los faltantes. |
| Semilla | 42 | La común del equipo. |

## 9.3 Resultados

**Tabla 11: la regresión logística frente al otro baseline y a LightGBM v1.**

| | Regresión logística | Random Forest | LightGBM v1 |
|---|---|---|---|
| QWK OOF | **0.4248** | 0.4208 | 0.4435 |
| RMSE OOF | 1.0689 | 1.0601 | **1.0441** |
| RMSE por fold | 1.046 – 1.088 | 1.045 – 1.098 | 1.033 – 1.079 |
| Umbrales optimizados | 0.48 · 2.01 · 2.43 · 3.07 | 0.33 · 2.21 · 2.50 · 2.86 | 0.40 · 2.07 · 2.50 · 2.94 |
| QWK Kaggle (Private) | 0.39848 | 0.39375 | **0.42647** |
| Caída OOF → Kaggle | −0.026 | −0.027 | −0.017 |

*El RMSE OOF de la regresión logística se reconstruyó a partir del RMSE de cada fold que imprime el notebook, ponderado por el tamaño de cada fold, igual que el de CatBoost. El notebook no imprime el QWK por fold.*

![Figura 14](figuras/fig14_logreg_rmse_por_fold.png)

*Figura 14: RMSE de validación por fold de los dos baselines y de LightGBM v1. La regresión logística queda peor que LightGBM en los 5 folds; la diferencia es muy grande en el fold 0 (+0.047) y chica en los folds 3 y 4. Contra el Random Forest, pierde en los folds 0 a 2 y gana en el 3 y el 4.*

**a) Es el mejor baseline en QWK, pero el peor modelo en RMSE.** Con 0.4248 de QWK OOF supera al Random Forest (0.4208) y también en Kaggle (0.39848 contra 0.39375). Sin embargo, su RMSE OOF (1.0689) es el más alto de todos los modelos del equipo. Es el mismo fenómeno que se vio entre versiones de los modelos finales (sección 12): el QWK suma el efecto del modelo y el de los umbrales, y dos modelos con RMSE distinto pueden terminar con el QWK invertido. La diferencia de QWK entre los dos baselines (0.004) es además mucho menor que el ruido entre folds (~0.028), así que en la práctica **los dos baselines empatan**.

Una explicación posible de por qué ordena bien las clases aunque su RMSE sea alto: la regresión logística no minimiza el error cuadrático, sino la pérdida logarítmica de cada clase. Su predicción continua (el valor esperado) no está optimizada para quedar cerca del valor real, pero sí para ordenar a las mascotas por probabilidad de adopción lenta, que es lo que aprovechan los umbrales.

**b) Es inestable entre folds.** Su RMSE va de 1.046 a 1.088 y no sigue el patrón de los demás modelos. En todos los modelos de árboles y en la red, el fold 3 es claramente el más difícil y los folds 0, 1 y 4 los más fáciles. En la regresión logística, en cambio, el fold 0 es casi tan malo como el 3 (1.080 contra 1.088), y ahí pierde 0.047 contra LightGBM. Una hipótesis, no verificada, es que en ese fold algunas features toman en validación valores fuera del rango visto en train (por ejemplo, agregados de rescatistas muy grandes), y un modelo lineal los extrapola sin límite, mientras que un árbol los trata como el valor más extremo que conoce.

**c) Sus umbrales son los más abiertos.** El corte entre las clases 3 y 4 queda en **3.07**, contra 2.86–2.94 en todos los demás modelos (Figura 7), y el corte entre las clases 1 y 2, en 2.01, en la parte baja del rango de 1.98–2.17. Como el valor esperado de una clasificación tiende a quedar en el medio de la escala (promedia probabilidades de clases distintas), los umbrales necesitan otra forma para repartir bien las clases. Esto confirma que los umbrales **dependen de cada modelo** y no se pueden reutilizar entre ellos; el ensamble los vuelve a ajustar sobre la combinación.

**d) Pierde algo más que LightGBM al pasar a Kaggle.** La caída de QWK OOF a Kaggle (−0.026) es casi idéntica a la del Random Forest (−0.027) y algo mayor que la de LightGBM v1 (−0.017). Con un ruido de ±0.018 en el test, no se puede concluir que generalice peor; solo que **los dos baselines quedan ~0.03 debajo de LightGBM v1 también en Kaggle**, así que la ventaja de los modelos finales se mantiene fuera de la validación.

## 9.4 Conclusiones sobre la regresión logística

1. **Cumple su rol de piso.** Todos los modelos finales la superan en QWK OOF (de +0.010 con XGBoost a +0.024 con LightGBM v2) y en RMSE en los 5 folds. Lo que agregan los modelos no lineales es real, aunque no enorme.
2. **Un modelo lineal ya captura buena parte de la señal.** Con 0.425 de QWK OOF, una regresión logística sin ajustar queda a unos 0.02 de los mejores modelos. Es coherente con la conclusión de que el techo lo marcan las features: buena parte del trabajo ya está hecho en el `00` y el `01` (agregados, frecuencias, embeddings), y los modelos complejos suman encima de eso.
3. **No conviene sumarla al ensamble.** Además de que la plantilla de ensamble no mezcla los baselines, su RMSE es el peor del equipo y es inestable entre folds. Podría aportar diversidad por ser lineal, pero para eso conviene más la red neuronal, que también es distinta de los árboles y tiene un RMSE comparable al de los boostings.

**Mejoras posibles, si se quisiera un baseline más fuerte** (no son prioridad para el trabajo):

- Agregar un indicador de faltante por columna en lugar de imputar −1, como hace la red neuronal: para un modelo lineal, −1 es un valor real y no "sin dato".
- Transformar las numéricas con `QuantileTransformer` o recortar los extremos, para reducir el efecto de los valores fuera de rango (punto b).
- Probar algunos valores de `C` (0.05 a 1) con los mismos folds.
- Imprimir el QWK por fold, como el resto de los notebooks, para poder comparar fold a fold.

# 10. Baseline: Random Forest

## 10.1 Por qué un Random Forest

El Random Forest es el segundo baseline del equipo y complementa a la regresión logística: también es un modelo simple de entrenar, pero **no es lineal**. Entrena muchos árboles de decisión **en paralelo e independientes**, cada uno sobre una muestra distinta de filas y mirando una parte de las features en cada división, y promedia sus predicciones. Por eso capta interacciones entre variables sin que haya que armarlas a mano.

La diferencia con los *boostings* (LightGBM, CatBoost, XGBoost) es que estos entrenan los árboles **en secuencia**, y cada árbol nuevo corrige los errores de los anteriores. Comparar el Random Forest con LightGBM mide cuánto aporta esa corrección secuencial con las mismas features y los mismos folds.

## 10.2 Cómo se armó

`02_rf` es una copia de la plantilla con `MODELO = 'rf'`. A diferencia de la regresión logística, sí tiene cambios propios en las secciones ✏️, y además agrega secciones de análisis al final que no modifican lo que se guarda:

1. **Features:** las 283 del `01`. El flag `FEATURE_SET` permite usar solo las 171 del `00`.
2. **Target encoding** de las categóricas de alta cardinalidad (`Breed1`, `Breed2`, `State`, `Color1`, `Color2`, `Color3`): cada categoría se reemplaza por el promedio de `AdoptionSpeed` de sus mascotas. Como usa el target, se calcula **dentro de cada fold**, respetando la regla del equipo:
   - Para las filas de validación y test, el promedio sale de todo el train del fold.
   - Para las filas de entrenamiento, sale de un `GroupKFold(5)` interno agrupado por rescatista: cada fila se codifica con un promedio que no incluye a su propio rescatista. Así el modelo no aprende de un valor que "ya conoce" la respuesta.
   - Se suaviza hacia la media global con un peso de 20 casos, para que las categorías con pocas mascotas no queden con valores extremos.
3. **Formato:** el Random Forest de scikit-learn solo acepta números, así que las categóricas pasan a códigos enteros y los faltantes a −1.
4. **Modelo:** `RandomForestRegressor`, en regresión como los modelos finales, con los mismos 4 umbrales optimizados al final.
5. **Análisis extra:** diagnóstico OOF por fold, importancia por impureza y por permutación, y una **ablación** que entrena el mismo modelo con distintos conjuntos de features.

**Tabla 12: hiperparámetros del Random Forest.** No se hizo búsqueda: el notebook trae una grilla chica (`RUN_TUNING`), pero está apagada.

| Parámetro | Valor | Qué controla |
|---|---|---|
| `n_estimators` | 600 | Cantidad de árboles. En un Random Forest más árboles no sobreajustan, solo estabilizan el promedio; 600 es un valor holgado. |
| `min_samples_leaf` | 8 | Casos mínimos por hoja. Hojas más grandes dan predicciones más suaves y menos sobreajuste; el default (1) deja árboles que memorizan casos individuales. |
| `max_features` | 0.33 | Fracción de features que mira cada división. Un tercio es la regla habitual en regresión: hace que los árboles sean distintos entre sí, que es lo que reduce el error al promediar. |
| `TE_SMOOTHING` | 20 | Peso de la media global en el target encoding. |
| Semilla | 42 | La común del equipo. |

## 10.3 Resultados

**Tabla 13: el Random Forest frente al otro baseline y a LightGBM v1.**

| | Random Forest | Regresión logística | LightGBM v1 |
|---|---|---|---|
| QWK OOF | 0.4208 | 0.4248 | **0.4435** |
| RMSE OOF | 1.0601 | 1.0689 | **1.0441** |
| QWK por fold | 0.385 – 0.460 | — | 0.408 – 0.483 |
| RMSE por fold | 1.045 – 1.098 | 1.046 – 1.088 | 1.033 – 1.079 |
| Umbrales optimizados | 0.33 · 2.21 · 2.50 · 2.86 | 0.48 · 2.01 · 2.43 · 3.07 | 0.40 · 2.07 · 2.50 · 2.94 |
| QWK Kaggle (Private) | 0.39375 | 0.39848 | **0.42647** |
| Caída OOF → Kaggle | −0.027 | −0.026 | −0.017 |

*El QWK por fold usa los umbrales globales, igual que en los demás modelos.*

![Figura 15](figuras/fig15_rf_qwk_por_fold_y_ablacion.png)

*Figura 15: a la izquierda, QWK de validación por fold del Random Forest y de LightGBM v1: el Random Forest queda debajo en los 5 folds, por 0.019 a 0.029. A la derecha, la ablación: las features del `01` suben el QWK OOF de 0.407 a 0.421, y el target encoding no cambia nada.*

**a) Queda debajo de LightGBM de forma pareja.** El Random Forest pierde contra LightGBM v1 en los **5 folds**, tanto en QWK (de −0.019 a −0.029, Figura 15) como en RMSE (de +0.012 a +0.021). Es una diferencia más grande y más regular que la que hay entre versiones de un mismo modelo (secciones 5 a 7), así que, a diferencia de esas comparaciones, acá sí se puede decir que LightGBM es mejor. Como los dos modelos usan las mismas features y los mismos folds, esa ventaja viene del algoritmo: los árboles en secuencia de un *boosting* corrigen errores que un promedio de árboles independientes no corrige.

**b) Las features del `01` aportan; el target encoding, no.** La ablación (Figura 15, derecha) entrena el mismo Random Forest con tres conjuntos de features:

- Pasar de las 171 features del `00` a las 283 del `00` + `01` sube el QWK OOF en **+0.014** (0.4069 → 0.4213) y baja el RMSE de 1.0676 a 1.0601. Es la confirmación más directa de que el `01` (embeddings de imagen y texto, calidad de imagen, features relativas) mejora la predicción.
- Agregar el target encoding deja el RMSE **exactamente igual** (1.0601) y el QWK prácticamente igual (−0.0005, dentro del ruido). Una explicación probable es que la información de la raza y del estado ya está en features no supervisadas del `00`, como el promedio de edad o de tarifa por raza y la frecuencia de cada raza. Coincide con que las 6 columnas de target encoding suman apenas el **2,5 %** de la importancia del modelo.

Los umbrales de cada configuración se ajustan sobre su propio OOF, así que los tres QWK son algo optimistas en la misma medida y la comparación sigue siendo justa.

**c) Comprime las predicciones hacia el medio.** El Random Forest promedia hojas de al menos 8 casos en 600 árboles, y eso empuja las predicciones hacia la media. En el OOF, la mediana de la predicción continua es casi igual para las clases reales 0 a 3 (de 2.2 a 2.4), y solo la clase 4 se separa con claridad (2.8) (Figura 16, derecha). Con predicciones tan juntas, los umbrales también quedan muy juntos:

- Las clases 2 y 3 se reparten entre cortes que están a solo 0.29 y 0.36 de distancia (2.21 · 2.50 · 2.86).
- El corte entre las clases 1 y 2 queda en **2.21**, por encima del rango de 1.98 a 2.17 de los modelos finales (Figura 7). Por eso manda más mascotas a la clase 1: el **28 %** del OOF, contra el 20,6 % real, y deja la clase 4 corta (22,6 % contra 28 %) (Figura 16, centro).
- Acierta bien las puntas: el 49 % de la clase 1 y el 47 % de la 4. En el medio acierta poco: el 30 % de la clase 2 y el 26 % de la 3, que se confunde sobre todo con la 2 (Figura 16, izquierda). Como todos los modelos, no predice la clase 0.

![Figura 16](figuras/fig16_rf_diagnostico_oof.png)

*Figura 16: diagnóstico OOF del Random Forest (gráfico original del notebook `02_rf`). Izquierda: matriz de confusión normalizada por fila. Centro: distribución de clases real y predicha. Derecha: predicción continua por clase real, con los umbrales en líneas punteadas.*

**d) Usa las mismas variables que los boostings.** Las features del `01` suman el **52,5 %** de la importancia por impureza. Las más importantes son las mismas que en LightGBM, CatBoost y XGBoost: la edad relativa a la raza (`age_pct_in_breed`, primera por lejos), la diferencia de edad con el promedio de la raza (`age_vs_breed_mean`) y el embedding de la foto (`img_emb_4`).

La importancia por impureza favorece a las variables continuas con muchos valores distintos, así que el notebook la contrasta con la **importancia por permutación**: en el último fold, se mezcla una feature por vez y se mide cuánto empeora el RMSE (Figura 17).

- Las tres primeras se confirman: mezclar `age_pct_in_breed` empeora el RMSE en 0.012, e `img_emb_4`, en 0.008.
- En cambio, **14 de las 25** features más importantes por impureza casi no mueven el RMSE al mezclarlas (menos de 0.001). Entre ellas hay varias de las etiquetas de imagen (`imgall_label_score_max_max`, 6ª por impureza) y de los agregados por rescatista.
- `rescuer_same_breed_ratio` da negativo: el modelo predice algo mejor con esa feature mezclada.

![Figura 17](figuras/fig17_rf_permutacion.png)

*Figura 17: aumento del RMSE al permutar cada una de las 25 features más importantes por impureza, en la validación del último fold (gráfico original del notebook `02_rf`). ★ = feature del `01`; ◆ = target encoding.*

**e) Pasa a Kaggle como el otro baseline.** Con 0.39375 en el Private, cae −0.027 desde el OOF, casi lo mismo que la regresión logística (−0.026) y algo más que LightGBM v1 (−0.017). Como se discutió en la sección 9.3, con un ruido de ±0.018 en el test no se puede decir que generalice peor: lo firme es que los dos baselines quedan ~0.03 debajo de LightGBM v1 también en Kaggle.

## 10.4 Conclusiones sobre el Random Forest

1. **Cumple su rol de piso.** Todos los modelos finales lo superan en QWK OOF (de +0.014 con XGBoost a +0.028 con LightGBM v2), y LightGBM v1 le gana en los 5 folds en QWK y en RMSE.
2. **Empata con la regresión logística.** Gana en RMSE (1.0601 contra 1.0689) y pierde en QWK (0.4208 contra 0.4248) y en Kaggle (0.39375 contra 0.39848), siempre por diferencias dentro del ruido. Que un modelo no lineal no le gane con claridad a uno lineal indica que la mayor parte de la señal ya está en las features, y que lo que suman los modelos finales viene del *boosting* más que de la no linealidad en sí.
3. **Su ablación es la mejor evidencia de que el `01` sirve.** Entrena el mismo modelo, con los mismos folds, con y sin las features del `01`, y estas suman +0.014 de QWK OOF.
4. **El target encoding no hace falta.** No mejora nada, y es la única parte del pipeline que usa el target para construir features. Sacarlo simplifica el modelo y elimina un riesgo de fuga, aunque en este notebook está bien implementado.
5. **No entra al ensamble.** La plantilla de ensamble no mezcla los baselines y, además, sus predicciones son las más comprimidas del equipo.

**Mejoras posibles, si se quisiera un baseline más fuerte** (no son prioridad para el trabajo):

- Prender `RUN_TUNING`: la grilla de `min_samples_leaf` × `max_features` ya está armada. Hojas más chicas (3 a 5) podrían descomprimir las predicciones.
- Sacar el target encoding, que no aporta.
- Probar `ExtraTreesRegressor`, que elige los cortes al azar y suele ser más rápido y algo más diverso que el Random Forest.

# 11. Ensamble

## 11.1 Qué combina y cómo

El ensamble (`04_ensamble`, copia de la plantilla `xx_ensamble`) es la submission final del equipo. Toma las **predicciones continuas** de cada modelo final (`oof_<modelo>.csv` y `test_<modelo>.csv`), las combina con un promedio ponderado y **vuelve a ajustar los umbrales** sobre la combinación. Por eso los problemas de umbrales de cada modelo no pasan al ensamble: lo que importa de cada uno es su predicción continua, es decir, su RMSE.

Respecto del promedio simple de la plantilla, el ensamble agrega cuatro cosas:

1. **Pesos optimizados:** pesos no negativos que suman 1 y minimizan el RMSE OOF de la combinación (optimizador SLSQP). Como los *boostings* están muy correlacionados, darles a todos el mismo peso no es lo mejor.
2. **Umbrales más estables:** en vez de una sola corrida de Nelder-Mead, se ajustan los umbrales en **30 *bootstraps*** del OOF, remuestreando rescatistas completos, y se promedian. Es la mejora que este informe proponía para el corte entre las clases 1 y 2, el más inestable.
3. **QWK validado por fold:** además del QWK OOF de siempre, en cada fold se ajustan pesos y umbrales con los otros 4 y se evalúa en ese. Es una estimación más honesta, porque no evalúa sobre los mismos datos con los que ajusta.
4. **Dos submissions:** `submission.csv`, con los umbrales optimizados, y `submission_dist.csv`, con umbrales que dejan en test la misma proporción de clases que en train.

## 11.2 Qué versiones entran

Las dos versiones de cada modelo guardan sus archivos con el mismo nombre, así que entra **una sola versión por modelo**. El equipo se quedó con las **v1** de los cuatro modelos finales:

**Tabla 14: versiones que usa el ensamble.**

| Modelo | Versión | Motivo |
|---|---|---|
| CatBoost | v1 | La v2 no mejoró: QWK OOF más bajo (0.4393 contra 0.4468) y RMSE empatado (sección 6). No se envió a Kaggle. |
| LightGBM | v1 | La v2 gana algo en OOF pero pierde en Kaggle (0.41232 contra 0.42647), con una diferencia dentro del ruido (sección 5). Se usó la v1, la de mejor resultado en Kaggle. |
| XGBoost | v1 | Es la única versión (sección 8). |
| Red neuronal | v1 | La v2 no mejoró el QWK (sección 7) y no se envió a Kaggle. Pero **no entró en esta versión del ensamble**: sus archivos `oof_nn.csv` y `test_nn.csv` no estaban en el input. |

Los baselines no entran: el notebook solo los muestra como referencia.

## 11.3 Resultados

**Tabla 15: el ensamble frente a los modelos que combina.**

| | RMSE OOF | QWK OOF | Peso | QWK Kaggle (Private) |
|---|---|---|---|---|
| CatBoost v1 | 1.0431 | 0.4468 | 0.521 | 0.41816 |
| LightGBM v1 | 1.0441 | 0.4435 | 0.316 | 0.42647 |
| XGBoost v1 | 1.0482 | 0.4343 | 0.163 | 0.41258 |
| Promedio simple (sin pesos) | 1.0411 | — | 1/3 cada uno | — |
| **Ensamble** | **1.0406** | **0.4501** (validado por fold: 0.4487) | — | **0.42654** |

*En todos los casos, el QWK OOF ajusta los umbrales sobre el mismo OOF que evalúa, así que los valores son comparables entre sí y algo optimistas. El QWK validado por fold solo se calculó para el ensamble.*

![Figura 18](figuras/fig18_ensamble.png)

*Figura 18: a la izquierda, el peso de cada modelo en el ensamble. A la derecha, QWK OOF (punto lleno) y en Kaggle (punto vacío) de cada modelo y del ensamble. En OOF el ensamble es el mejor; en Kaggle empata con LightGBM v1.*

**a) Mejora poco, pero de forma coherente.** El ensamble tiene el mejor RMSE OOF (1.0406, contra 1.0431 de CatBoost, el mejor modelo solo) y el mejor QWK OOF (0.4501, +0.003 sobre CatBoost). Incluso el QWK validado por fold (0.4487), que es más exigente, supera el QWK OOF de todos los modelos individuales, que son optimistas en ~0.004–0.005 (sección 13). La diferencia entre los dos QWK del ensamble es de solo 0.0014: ajustar pesos y umbrales sobre el OOF casi no lo infla.

**b) En Kaggle queda empatado con LightGBM v1.** Con **0.42654**, es el mejor score del equipo, pero apenas +0.0001 sobre LightGBM v1 (0.42647). Supera a CatBoost v1 por 0.008 y a XGBoost v1 por 0.014. Con un ruido de ±0.018 en el test, ninguna de esas diferencias es concluyente: lo que se puede decir es que combinar no empeoró y que en validación mejora.

**c) Los pesos siguen al RMSE y a la diversidad.** CatBoost se lleva más de la mitad del peso: tiene el mejor RMSE y es el menos correlacionado con los otros dos. Las correlaciones OOF son:

- CatBoost–XGBoost: 0.942.
- CatBoost–LightGBM: 0.959.
- XGBoost–LightGBM: 0.966.

XGBoost, el peor de los tres, igual recibe un 16 %, porque se parece menos a CatBoost que LightGBM. Es coherente con lo que anticipaba la sección 8: aporta poco, pero algo.

De todos modos, los pesos importan poco: el promedio simple tiene un RMSE de 1.0411, a solo 0.0005 del óptimo. Con tres *boostings* tan parecidos, casi cualquier combinación da lo mismo.

**d) Los umbrales siguen siendo lo más inestable.** Con los *bootstraps*, los umbrales quedan en 0.37 · 2.15 · 2.52 · 2.87. El corte entre las clases 1 y 2 tiene un desvío de 0.033 entre réplicas, y una sola corrida de Nelder-Mead lo dejaba en 2.08, 0.07 más abajo. Ese corte vuelve a definir cuántas mascotas van a la clase 1:

- `submission.csv` manda a la clase 1 el **25,9 %** de test, contra el 20,6 % de train. Es el mismo sesgo que tuvo LightGBM v2 (27,6 %), aunque menos marcado.
- `submission_dist.csv` corrige eso por construcción y coincide con `submission.csv` en el 92,8 % de las mascotas. No se pudo evaluar, porque la competencia solo acepta archivos llamados `submission.csv`.

**e) La diversidad es limitada.** Los tres modelos son *boostings* de árboles, entrenados con las mismas features, y se equivocan en casos parecidos (correlaciones de 0.94 a 0.97). La red neuronal, el único modelo del equipo que no usa árboles, es la que más diversidad podría sumar, y es la que falta.

## 11.4 Conclusiones sobre el ensamble

1. **Es la mejor submission del equipo, por muy poco.** 0.42654 en Kaggle, empatado con LightGBM v1. En validación mejora a todos los modelos individuales, incluso con la estimación más honesta (0.4487 validado por fold).
2. **Combinar *boostings* parecidos suma poco.** Con correlaciones de 0.94–0.97, la mejora en RMSE es de 0.0025 sobre el mejor modelo, y los pesos casi no cambian el resultado.
3. **Los umbrales por *bootstrap* hacen más confiable el resultado, pero no resuelven el corte 1/2.** El ensamble sigue asignando de más a la clase 1.
4. **El paso siguiente con más potencial es sumar la red neuronal v1.** Para eso, Candelaria tiene que guardarla en Kaggle con *Save & Run All*, para que se generen `oof_nn.csv` y `test_nn.csv`, y hay que agregarla como input del ensamble.

# 12. Comparación entre modelos

- **Los umbrales son el punto débil de todos.** En LightGBM, la v2 gana en RMSE pero pierde en Kaggle por el corte entre las clases 1 y 2. En CatBoost, la v2 empata en RMSE pero pierde en QWK por el mismo corte. Ese umbral varía entre 1.98 y 2.17 entre versiones (Figura 7), y un corrimiento de 0.1 mueve entre 6 y 8 puntos porcentuales de mascotas de una clase a otra.
- **El RMSE es la medida más estable para comparar versiones.** En las tres comparaciones, el RMSE de la v2 es igual o algo mejor que el de la v1 (−0.0026, −0.0004 y −0.0015), mientras que el QWK sube en un caso y baja en dos. El QWK suma el efecto del modelo y el de los umbrales; el RMSE mide solo el modelo.
- **Las mismas variables dominan en los tres boostings.** En LightGBM, CatBoost y XGBoost, las más importantes son `age_pct_in_breed`, `img_emb_4` y agregados por rescatista y por raza. Las features del `01` ocupan casi la mitad de los primeros puestos.
- **Los boostings predicen casi lo mismo.** La correlación entre las predicciones OOF de XGBoost y LightGBM es de 0.96–0.97, y entre las dos versiones de LightGBM, de 0.98. CatBoost v1 es algo más distinto: 0.959 con LightGBM v1 y 0.942 con XGBoost (sección 11). Para el ensamble, lo más diverso probablemente sea la red neuronal, que es la única que no usa árboles. *No se pudo calcular su correlación con los demás porque sus archivos de salida no se guardaron (sección 13), y por eso tampoco entró al ensamble.*
- **El texto de la descripción ya está aprovechado.** La selección de features de LightGBM v2 descartó casi todas las palabras clave de la descripción, y el texto crudo en CatBoost v2 no mejoró la predicción. La información útil del texto ya está en las features del `01`.
- **Promediar semillas no alcanza para mejorar el QWK.** Las tres v2 promedian varias semillas (5 en LightGBM, 3 en CatBoost y 3 en la red, que ya las usaba en la v1), pero solo LightGBM mejoró en OOF, y cambiando varias cosas a la vez.
- **Las features pesan más que el algoritmo, pero el *boosting* suma.** La ablación del Random Forest muestra que las features del `01` agregan +0.014 de QWK OOF. Con las mismas features, los dos baselines empatan entre sí, y los *boostings* les sacan 0.01–0.03.
- **Ningún modelo predice la clase 0.** Con los umbrales optimizados, el primer corte queda entre 0.34 y 0.46 en todas las versiones, por debajo de casi todas las predicciones. Para el QWK el costo es bajo, porque confundir 0 con 1 penaliza poco, pero ningún modelo sirve para identificar las adopciones del mismo día.

# 13. Discusión y limitaciones

- **Una sola submission por versión.** El score de Kaggle es una única medición sobre ~4.000 mascotas, con un ruido de ±0.018. Comparar versiones con una sola submission cada una es poco confiable para diferencias de este tamaño.
- **Varios cambios a la vez.** Ninguna v2 cambia una sola cosa: LightGBM cambia cinco aspectos, CatBoost dos más el hardware, y la red seis hiperparámetros más el hardware. No se puede atribuir el resultado a ningún cambio en particular. LightGBM (`SEEDS`, `HIGH_CARD_AS_NUM`, `SELECT_FEATURES`) y CatBoost (`N_SEEDS`, `USAR_TEXTO`) tienen flags para separar los efectos, pero esas corridas no se hicieron.
- **CPU vs. GPU.** Las v2 de CatBoost y de la red corrieron en GPU, y sus v1 en CPU. CatBoost y PyTorch no dan exactamente lo mismo en los dos, y para diferencias de milésimas eso solo ya puede mover el resultado.
- **Pocas observaciones para comparar.** Con 5 folds, cualquier prueba de diferencias por fold tiene muy poca potencia.
- **La regresión logística se analizó solo con lo que imprime el notebook.** No hay QWK por fold ni se analizaron sus archivos `oof_logreg.csv` y `test_logreg.csv`, así que no se pudo comparar su QWK fold a fold ni calcular su correlación con los demás modelos.
- **Los baselines no se ajustaron.** Ni la regresión logística ni el Random Forest tuvieron búsqueda de hiperparámetros: el Random Forest trae una grilla (`RUN_TUNING`) que quedó apagada. Su distancia a los modelos finales puede estar algo exagerada.
- **XGBoost tiene una sola versión.** No se probó ninguna otra configuración, así que no se puede saber si su resultado más bajo es propio del algoritmo o de los hiperparámetros de la plantilla.
- **Análisis desparejos entre modelos.** Para LightGBM y XGBoost se analizaron las predicciones OOF y de test (correlaciones, *bootstrap*, umbrales alternativos, mezclas). Para CatBoost y la red neuronal, este análisis se hizo con los notebooks descargados, que no incluyen los archivos de salida (`oof_*.csv`, `test_*.csv`). Por eso para esos modelos solo se usa lo que imprimen los notebooks. En Kaggle solo se enviaron las v1 (CatBoost 0.41816, red neuronal 0.40973): las v2 no se enviaron porque no mejoraron a sus v1.
- **Optimismo de la validación.** Los umbrales y el *early stopping* se ajustan sobre los mismos folds que se evalúan. Esto infla el QWK OOF (~0.004–0.005 según la estimación de LightGBM) de forma parecida en todos los modelos, así que la comparación sigue siendo válida, pero el valor absoluto es optimista.
- **Fuga de información.** Ninguna feature usa el target fuera de los folds; la selección de features de LightGBM, el texto de CatBoost y el preprocesamiento de la red se ajustan dentro de cada fold, y los folds agrupan por rescatista. No se detectaron fugas.

# 14. Conclusiones y trabajo futuro

**Conclusiones**

1. **Ninguna v2 es claramente mejor que su v1.** LightGBM v2 mejora algo en OOF y empeora en Kaggle; CatBoost v2 y la red v2 empatan en RMSE y bajan algo en QWK. Todas las diferencias están dentro del ruido.
2. **El paso de predicción continua a clase es la parte más frágil.** Las diferencias de QWK entre versiones se explican más por los umbrales, sobre todo el corte entre las clases 1 y 2, que por las predicciones continuas, que en LightGBM tienen una correlación de 0.99 entre versiones.
3. **La red neuronal v2 entrena mejor, pero no predice mejor.** Corrige el sobreajuste y mejora levemente el RMSE, con un QWK empatado.
4. **El techo lo marcan las features.** LightGBM, CatBoost y la red quedan entre 0.439 y 0.449 de QWK OOF (y XGBoost en 0.434), unos 0.01–0.02 arriba de los baselines. Más ganancia probablemente requiera features nuevas o combinar los modelos, no ajustar más cada algoritmo.
5. **XGBoost, con la configuración de la plantilla, es el modelo final más bajo.** Pierde contra LightGBM v1 en los 5 folds, en QWK y en RMSE, y también en Kaggle (0.41258 contra 0.42647). La causa probable son árboles más profundos y poco regularizados; una v2 más regularizada debería acercarlo a LightGBM.
6. **El baseline lineal ya captura buena parte de la señal.** La regresión logística, sin ajustar, llega a 0.4248 de QWK OOF (el mejor baseline, empatado en la práctica con el Random Forest) y 0.39848 en Kaggle. Todos los modelos finales la superan en QWK y en RMSE en los 5 folds, pero la distancia es de 0.01–0.02 de QWK: la mayor parte de la señal ya está en las features.
7. **El Random Forest confirma que el `01` sirve y que el target encoding sobra.** Las features del `01` le suman +0.014 de QWK OOF, y el target encoding no cambia nada. Con las mismas features, LightGBM v1 le gana en los 5 folds.
8. **El ensamble es la mejor submission, por muy poco.** Combina LightGBM v1, CatBoost v1 y XGBoost v1: mejora el RMSE y el QWK OOF de todos (0.4487 validado por fold) y saca 0.42654 en Kaggle, empatado con LightGBM v1. Con tres *boostings* tan correlacionados, combinar suma poco.

**Versiones finales.** De CatBoost y de la red neuronal, el equipo se quedó con las **v1**, porque las v2 no mejoraron. Las v2 no se enviaron a Kaggle. De LightGBM también se usa la v1, la de mejor resultado en Kaggle, y de XGBoost, la única versión. El ensamble final combina las predicciones continuas de LightGBM v1, CatBoost v1 y XGBoost v1 (sección 11):

| Modelo | Versión usada | Motivo | Peso en el ensamble |
|---|---|---|---|
| CatBoost | v1 | La v2 no mejoró: QWK más bajo y RMSE empatado. | 0.521 |
| LightGBM | v1 | La v2 gana algo en OOF pero pierde en Kaggle; con la diferencia dentro del ruido, se usó la de mejor resultado en Kaggle. | 0.316 |
| XGBoost | v1 | Es la única versión. | 0.163 |
| Red neuronal | v1 | La v2 no mejoró el QWK. No entró al ensamble porque sus archivos de salida no estaban guardados. | — |

**Próximos pasos sugeridos**

1. Sumar la red neuronal v1 al ensamble: guardarla en Kaggle con *Save & Run All* para que genere `oof_nn.csv` y `test_nn.csv`, y agregarla como input de `04_ensamble`. Es el único modelo sin árboles, así que es el que más diversidad puede aportar.
2. Hacer que los umbrales sean más estables: por ejemplo, promediar los umbrales obtenidos en varios *bootstraps* del OOF, o ajustarlos con varios puntos de partida en lugar de una sola corrida de Nelder-Mead. El ensamble ya promedia los umbrales de 30 *bootstraps*; llevar lo mismo a los modelos individuales los haría más comparables.
3. Subir a Kaggle el `submission_dist.csv` de LightGBM v2 (umbrales por distribución). Si se acerca o supera a la v1, confirma que la caída era de umbrales y no del modelo.
4. Correr las ablaciones con los flags de LightGBM y CatBoost para saber qué cambio aporta y cuál no, siempre en el mismo hardware.
5. Para comparar versiones en el futuro, priorizar el RMSE y el QWK OOF por fold, y tomar el score de Kaggle como un control con su margen de ruido, no como criterio único.
6. Armar una XGBoost v2 con árboles más chicos y más regularización (`max_depth` 4–6, `min_child_weight` 5–10, `reg_lambda` 2–5, `colsample_bytree` 0.4) y varias semillas, y subir sus submissions a Kaggle.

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
- **XGBoost:** notebook `03_xgb.ipynb` (en Kaggle: `xgboost`). Kaggle, CPU. Regresión (`reg:squarederror`), `learning_rate` 0.01, `max_depth` 7, `subsample` 0.8, `colsample_bytree` 0.6, `tree_method` `hist`, categóricas nativas, hasta 5.000 árboles con *early stopping* de 200 rondas. Semilla 42.
- **Análisis adicionales de XGBoost** (correlación con LightGBM, distribución de clases en test, *bootstrap* contra LightGBM v1, mezclas y umbrales alternativos): calculados sobre `oof_xgb.csv`, `test_xgb.csv` e `importancias_xgb.csv` de la versión guardada en Kaggle, con el mismo procedimiento que para LightGBM. El QWK y el RMSE por fold son los que imprime el notebook. Las Figuras 11 a 13 se generaron a partir de esos archivos.
- **Regresión logística:** notebook `02_logreg.ipynb`, copia de la plantilla con `MODELO = 'logreg'` y sin otros cambios. Kaggle, CPU. `LogisticRegression` multinomial (`C` 0.5, `max_iter` 2000), *one-hot* de las categóricas con `min_frequency` 20, numéricas estandarizadas con faltantes en −1; predicción continua = valor esperado de la clase. Semilla 42. El RMSE OOF se reconstruyó del RMSE por fold; la Figura 14 usa el RMSE por fold que imprimen `02_logreg`, `02_rf` y `03_lgbm`.
- **Random Forest:** notebook `02_rf.ipynb`. Kaggle, CPU. `RandomForestRegressor` (600 árboles, `min_samples_leaf` 8, `max_features` 0.33) sobre las 283 features del `01`, con target encoding de `Breed1`, `Breed2`, `State` y los tres colores calculado dentro de cada fold (suavizado 20, `GroupKFold` interno por rescatista). Semilla 42. Las métricas, la ablación y las importancias son las que imprime el notebook. La Figura 15 se generó a partir de esos valores y del QWK por fold de `03_lgbm`; las Figuras 16 y 17 son los gráficos originales del notebook.
- **Ensamble:** notebook `04_ensamble.ipynb`, copia de `xx_ensamble`. Kaggle, sin Internet. Inputs: el `01` y los archivos de LightGBM v1, CatBoost v1 y XGBoost v1. Pesos no negativos que suman 1 y minimizan el RMSE OOF (SLSQP); umbrales promediados en 30 *bootstraps* por rescatista; QWK validado por fold ajustando pesos y umbrales en 4 folds. Score de Kaggle: *Late Submission* del `submission.csv` (11 de diciembre de 2026). La Figura 18 se generó a partir de los valores que imprime el notebook.
- **Datos de CatBoost y de la red neuronal:** QWK, RMSE, umbrales, mejores iteraciones o épocas, matrices de confusión e importancias, tal como los imprimen los notebooks. El RMSE OOF de CatBoost se reconstruyó del RMSE por fold.
- **Figuras:** las Figuras 2 a 5 son las del informe original de LightGBM. Las Figuras 8 y 9 son los gráficos originales de los notebooks. Las Figuras 1, 6, 7 y 10 se generaron a partir de los valores impresos por los notebooks.
