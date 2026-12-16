---
title: "PetFinder.my Adoption Prediction — Informe de los modelos: LightGBM, CatBoost, red neuronal, XGBoost, baselines de regresión logística y Random Forest, y ensamble"
author: "Pia (LightGBM y XGBoost), Candelaria (CatBoost y red neuronal), Santi (regresión logística) y Kevin (Random Forest y ensamble) — equipo PetFinder"
date: "15 de diciembre de 2026"
lang: es
---

# Resumen ejecutivo

El objetivo es predecir la velocidad de adopción de mascotas (`AdoptionSpeed`, de 0 a 4) con la métrica Quadratic Weighted Kappa (QWK). Este informe documenta los cuatro modelos finales del equipo, entrenados con las mismas features y los mismos folds: **LightGBM**, **CatBoost**, una **red neuronal** y **XGBoost**. También documenta los dos baselines, **regresión logística** (sección 9) y **Random Forest** (sección 10), que fijan el piso que los modelos finales tienen que superar, y el **ensamble** final (sección 11).

**Tabla 1: resumen de resultados.**

| Modelo | QWK OOF | RMSE OOF | Kaggle (Private) | Comentario |
|---|---|---|---|---|
| LightGBM | 0.4435 | 1.0441 | **0.42647** | Mejor modelo individual en Kaggle |
| CatBoost | **0.4468** | 1.0431 | 0.41816 | Mejor modelo individual en validación cruzada |
| Red neuronal | 0.4438 | 1.0457 | 0.40973 | Único modelo sin árboles; sobreajusta rápido |
| XGBoost | 0.4343 | 1.0482 | 0.41258 | Queda debajo de LightGBM en los 5 folds |
| XGBoost v2 (ajustado, sección 8.6) | 0.4410 | 1.0442 | 0.41813 | Versión oficial; alcanza a LightGBM en RMSE |
| Red neuronal v3 (sección 7.4) | 0.4432 | 1.0437 | 0.40993 | Versión oficial; ya no sobreajusta |
| *Baseline:* regresión logística | 0.4248 | 1.0689 | 0.39848 | Piso de referencia |
| *Baseline:* Random Forest | 0.4208 | 1.0601 | 0.39375 | Piso de referencia; empata con la regresión logística |
| Ensamble v1 (LightGBM + CatBoost + XGBoost) | 0.4487 (validado por fold) | 1.0406 | 0.42654 | Empatado con LightGBM |
| **Ensamble final** (LightGBM, CatBoost, XGBoost v2 y red v3) | **0.4500** (validado por fold) | **1.0372** | **0.43501** | Mejor submission del equipo |

Tres conclusiones atraviesan todos los modelos:

1. **Los modelos finales superan a los baselines, pero entre ellos quedan muy juntos.** LightGBM, CatBoost y la red terminan entre 0.4435 y 0.4468 de QWK OOF, unos 0.02 arriba de los baselines (0.421–0.425). Las diferencias entre ellos son menores que lo que varía el QWK de un mismo modelo entre folds (~0.028) y que el ruido del test de Kaggle (±0.018): por eso CatBoost es el mejor en validación y LightGBM en Kaggle.
2. **El paso de predicción continua a clase es la parte más frágil.** Los 4 umbrales que convierten la predicción en clases se ajustan sobre el OOF, y el **corte entre las clases 1 y 2** es el que más varía entre modelos (de 2.07 a 2.15). Pequeños corrimientos de ese corte mueven varios puntos porcentuales de mascotas de una clase a otra.
3. **El techo lo marcan las features, no el algoritmo.** Cuatro algoritmos muy distintos aprenden de las mismas variables (la edad relativa a la raza, el embedding de la foto, los agregados por rescatista y por raza) y llegan a resultados parecidos. La ablación del Random Forest muestra que las features del `01` suman +0.014 de QWK. Combinar tres *boostings* muy correlacionados mejora poco. Lo que más movió el score fue sumar al ensamble la red neuronal, que se equivoca distinto: el ensamble final llega a **0.43501** en Kaggle, contra 0.42654 de la v1.

# 1. Introducción y objetivo

PetFinder.my es un portal de Malasia donde se publican mascotas para adopción. La competencia de Kaggle *PetFinder.my Adoption Prediction* pide predecir cuánto tarda en adoptarse cada animal a partir de los datos de su publicación: atributos tabulares, descripción, fotos y metadata.

Dentro del trabajo en equipo, cada integrante entrena un modelo sobre las mismas features y los mismos folds, y al final se combinan en un ensamble. Este informe documenta los modelos y responde, para cada uno, tres preguntas:

1. ¿Cómo se armó y con qué criterio se eligieron sus parámetros?
2. ¿Qué resultados obtiene, en validación cruzada y en Kaggle?
3. ¿Qué conclusiones sirven para el ensamble y para los próximos pasos?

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
- **Score de Kaggle:** la competencia está cerrada y solo devuelve el *Private Score*, calculado sobre el test.

# 4. Panorama de resultados

**Tabla 2: métricas de todos los modelos del equipo.**

| Modelo | QWK OOF | RMSE OOF | QWK Kaggle (Private) | Caída OOF → Kaggle |
|---|---|---|---|---|
| Baseline: Random Forest | 0.4208 | 1.0601 | 0.39375 | −0.027 |
| Baseline: Regresión Logística | 0.4248 | 1.0689 | 0.39848 | −0.026 |
| XGBoost | 0.4343 | 1.0482 | 0.41258 | −0.022 |
| XGBoost v2 | 0.4410 | 1.0442 | 0.41813 | −0.023 |
| LightGBM | 0.4435 | 1.0441 | 0.42647 | −0.017 |
| Red neuronal | 0.4438 | 1.0457 | 0.40973 | −0.034 |
| Red neuronal v3 | 0.4432 | 1.0437 | 0.40993 | −0.033 |
| CatBoost | 0.4468 | 1.0431 | 0.41816 | −0.029 |
| Ensamble v1 | 0.4501 (validado por fold: 0.4487) | 1.0406 | 0.42654 | −0.024 |
| **Ensamble final** | **0.4530** (validado por fold: 0.4500) | **1.0372** | **0.43501** | −0.018 |

*Datos tomados de los notebooks de cada modelo y de la tabla de resultados del README del equipo. El RMSE OOF de CatBoost y el de la regresión logística se reconstruyeron a partir del RMSE de cada fold que imprimen los notebooks, ponderado por el tamaño de cada fold: como los folds forman una partición, el cálculo es exacto salvo el redondeo a 4 decimales. Los datos del ensamble son los del notebook `04_ensamble` (sección 11): la v1 combina los tres *boostings* y el final combina la versión oficial de cada modelo final: LightGBM v1, CatBoost v1, XGBoost v2 y la red v3. XGBoost v2 y la red v3 se describen en las secciones 8.6 y 7.4.*

![Figura 1](figuras/fig01_qwk_equipo.png)

*Figura 1: QWK OOF de los modelos del equipo, con las versiones oficiales de XGBoost (v2) y de la red (v3) junto a sus v1. Los modelos finales quedan entre 0.434 y 0.447, arriba de los dos baselines. Las dos versiones del ensamble, validadas por fold, quedan primeras; el ensamble final le saca 0.001 a la v1 con umbrales por distribución (0.003 con umbrales optimizados).*

**Todos los modelos caen al pasar a Kaggle**, entre 0.017 y 0.034. Parte de esa caída es esperable: los umbrales se ajustan sobre el mismo OOF que se evalúa, lo que infla el QWK OOF en ~0.004–0.005 (sección 5.3). El resto está dentro del ruido del test: un *bootstrap* por rescatista estima que, en un test de ~4.000 mascotas, el QWK de un mismo modelo varía con un desvío de **±0.018** solo por qué mascotas tocan. Por eso el orden de los modelos en OOF y en Kaggle no coincide, y **una diferencia de menos de ~0.02 entre dos modelos en Kaggle no alcanza para decir que uno es mejor**.

**Los folds difíciles son los mismos para todos** (Figura 2). El fold 2 es el más fácil y el fold 4 el más difícil en QWK para los cuatro modelos finales, y en RMSE el más difícil es el 3. Eso indica que la dificultad depende de qué rescatistas caen en cada fold, más que del modelo.

![Figura 2](figuras/fig02_qwk_por_fold.png)

*Figura 2: QWK de validación por fold de los cuatro modelos finales. Las diferencias entre folds (de ~0.41 a ~0.49) son mucho más grandes que las diferencias entre modelos dentro de un mismo fold.*

**Los umbrales se parecen entre modelos, salvo el corte 1/2** (Figura 3). El primer corte queda siempre por debajo de 0.5, así que ningún modelo predice la clase 0. Los cortes entre las clases 2 y 3 y entre 3 y 4 son estables (2.44–2.53 y 2.86–2.94 en los modelos finales). El corte entre las clases 1 y 2 es el que más se mueve: 2.07 en LightGBM, 2.11–2.12 en la red y XGBoost, y 2.15 en CatBoost y el ensamble v1; con los baselines, el rango se abre de 2.01 a 2.21.

![Figura 3](figuras/fig03_umbrales.png)

*Figura 3: umbrales optimizados de cada modelo sobre la predicción continua. La banda gris marca la zona del corte entre las clases 1 y 2, el que más varía.*

# 5. LightGBM

## 5.1 Cómo se armó

`03_lgbm` es una copia de la plantilla con `MODELO = 'lgbm'`, las 283 features del `01` y los **hiperparámetros que trae la plantilla**, sin features propias. Las 16 categóricas se pasan con tipo `category` y LightGBM las trata de forma nativa: en cada división busca la mejor forma de separar las categorías en dos grupos, sin convertirlas a columnas 0/1.

LightGBM es un *gradient boosting*: entrena árboles de a uno, y cada árbol nuevo corrige los errores de los anteriores. A diferencia de otros *boostings*, crece cada árbol **por hojas** (*leaf-wise*): siempre divide la hoja que más reduce el error, aunque el árbol quede desbalanceado. Eso lo hace rápido y preciso, pero con datos chicos puede sobreajustar si se dejan demasiadas hojas.

**Tabla 3: hiperparámetros de LightGBM.** Son los de la plantilla; no se hizo búsqueda.

| Parámetro | Valor | Qué controla |
|---|---|---|
| Objetivo | regresión (error cuadrático) | El enfoque común del equipo: regresión y después umbrales. |
| `n_estimators` | 5000 | Máximo de árboles. Es un techo: el *early stopping* cortó entre 635 y 973. |
| `learning_rate` | 0.01 | Cuánto aporta cada árbol. Bajo: aprende de a poco y generaliza mejor, con más árboles. |
| *Early stopping* | 200 rondas | Corta si el error del fold de validación no mejora en 200 árboles seguidos. |
| `num_leaves` | 70 | Hojas máximas por árbol: controla cuántas interacciones puede capturar cada árbol. |
| `subsample` | 0.8 | Proporción de filas que ve cada árbol: agrega aleatoriedad para que los árboles no se parezcan tanto. |
| `colsample_bytree` | 0.6 | Proporción de features que ve cada árbol: con 283 features, evita que todos usen las mismas. |
| `min_child_samples`, `reg_lambda` | 20, 0 (defaults) | Casos mínimos por hoja y penalización L2: la regularización por defecto. |
| Semilla | 42 | La común del equipo. |

## 5.2 Resultados

**Tabla 4: resultados de LightGBM.**

| | Valor |
|---|---|
| QWK OOF | 0.4435 |
| RMSE OOF | 1.0441 |
| QWK por fold | 0.4377 · 0.4299 · 0.4828 · 0.4619 · 0.4079 |
| RMSE por fold | 1.0329 · 1.0329 · 1.0484 · 1.0792 · 1.0337 |
| Árboles por fold (*early stopping*) | 692 · 973 · 901 · 635 · 692 |
| Umbrales optimizados | 0.40 · 2.07 · 2.50 · 2.94 |
| QWK Kaggle (Private) | **0.42647** |

**a) Es el mejor modelo individual en Kaggle y el que menos cae.** Con 0.42647, supera a CatBoost (0.41816), XGBoost (0.41258) y la red (0.40973), y pierde solo 0.017 respecto del OOF, la caída más chica del equipo. En OOF queda en el medio (0.4435), muy cerca de la red y algo debajo de CatBoost. Con el ruido del test (±0.018), la diferencia con CatBoost no es concluyente en ninguno de los dos sentidos.

**b) Reparte las clases cerca de la distribución real.** En test asigna la clase 1 al 21,4 % (en train es el 20,6 %), la 2 al 28,3 % (26,9 %), la 3 al 24,1 % (21,7 %) y la 4 al 26,2 % (28,0 %) (Figura 4). En el OOF el reparto es parecido, con algo menos de clase 4. Su corte entre las clases 1 y 2 (2.07) es el más bajo de los modelos finales, y eso evita mandar de más a la clase 1, que es el error que tienen otros modelos (secciones 10 y 11).

![Figura 4](figuras/fig04_lgbm_distribucion.png)

*Figura 4: proporción de cada clase en train (real), en el OOF de LightGBM y en su submission de test. Las tres distribuciones se parecen; ninguna predicción asigna la clase 0.*

**c) Acierta bien las puntas y poco el medio.** En la matriz de confusión OOF (Figura 5), LightGBM acierta el 42 % de la clase 1 y el 49 % de la 4, pero solo el 34 % de la 2 y el 29 % de la 3. Las clases intermedias se confunden sobre todo con sus vecinas, lo que el QWK penaliza poco. La clase 0 nunca se predice: sus mascotas van casi todas a la clase 1.

![Figura 5](figuras/fig05_lgbm_confusion.png)

*Figura 5: matriz de confusión OOF de LightGBM, en porcentaje de cada clase real.*

## 5.3 Otros hallazgos

- **Optimismo del QWK OOF.** Ajustar los umbrales sobre el mismo OOF que se evalúa infla el resultado. Si los umbrales se ajustan en el 80 % de las mascotas y se evalúan en el 20 % restante (agrupando por rescatista), el QWK baja a 0.4394: un optimismo de ~0.004. *Esta estimación usa una partición agrupada reconstruida localmente, que no coincide exactamente con los folds del equipo.*
- **Los umbrales importan muchísimo.** Con cortes fijos en 0.5 / 1.5 / 2.5 / 3.5, el QWK OOF cae a 0.331. Con umbrales por distribución (que reproducen la proporción de clases de train) da 0.4424, casi igual que con los optimizados.
- **Hipótesis descartada.** Se esperaba que las predicciones de test, al ser un promedio de 5 modelos, estuvieran más concentradas que las OOF, y que eso desajustara los umbrales. Los datos no lo confirman: el desvío de las predicciones es prácticamente igual en OOF y en test (0.533 y 0.540).
- **Importancia de las features.** La más importante es `age_pct_in_breed` (la edad relativa a otras mascotas de la misma raza), seguida de `img_emb_4`, un componente del embedding de la foto. `Breed1`, tratada como categórica, es la 3ª. Casi la mitad del top 30 son features del `01` (procesamiento de imágenes y texto).

# 6. CatBoost

## 6.1 Por qué CatBoost

CatBoost es un *gradient boosting* como LightGBM, pero codifica las variables categóricas de forma nativa con *ordered target statistics*: reemplaza cada categoría por el promedio del target calculado solo con filas "anteriores" en un orden aleatorio, lo que evita fuga de información. Además arma combinaciones de categóricas automáticamente, y usa **árboles simétricos**, con la misma condición en todos los nodos de un nivel, que suelen sobreajustar menos. Con 16 categóricas (raza, color, estado, etc.) era un candidato natural.

## 6.2 Cómo se armó

`03_catboost` es una copia de la plantilla con las 283 features del `01`, sin features propias. Las categóricas se pasan como texto en `cat_features`, para que CatBoost las codifique a su manera. Las que tienen faltantes se pasan como la categoría `"nan"`: esto corrige un error de la plantilla, porque con columnas de tipo `category`, `astype(str)` deja los NaN sin convertir y CatBoost falla.

**Tabla 5: hiperparámetros de CatBoost.** Es una configuración de partida razonable para este tamaño de datos; no se hizo búsqueda.

| Parámetro | Valor | Qué controla |
|---|---|---|
| `loss_function` | RMSE | Regresión, como el resto del equipo. |
| `iterations` | 5000 | Máximo de árboles; el *early stopping* cortó entre 562 y 940. |
| `learning_rate` | 0.03 | Cuánto aporta cada árbol. Más alto que en LightGBM (0.01), así que necesita menos iteraciones. |
| `depth` | 6 | Profundidad de cada árbol simétrico (64 hojas). Es el valor por defecto y el habitual. |
| `l2_leaf_reg` | 3 | Penalización L2 de los valores de las hojas. |
| `bootstrap_type`, `subsample` | Bernoulli, 0.8 | Cada árbol ve el 80 % de las filas. |
| `random_strength` | 1 | Ruido al elegir las divisiones, para que los árboles no sean siempre iguales. |
| *Early stopping* | 200 iteraciones | Igual que en los otros *boostings*. |
| Hardware y semilla | CPU, 42 | |

## 6.3 Resultados

**Tabla 6: resultados de CatBoost.**

| | Valor |
|---|---|
| QWK OOF | **0.4468** |
| RMSE OOF | 1.0431 |
| QWK por fold | 0.4480 · 0.4254 · 0.4886 · 0.4580 · 0.4164 |
| RMSE por fold | 1.0293 · 1.0316 · 1.0470 · 1.0804 · 1.0338 |
| Mejor iteración por fold | 562 · 712 · 940 · 568 · 840 |
| Umbrales optimizados | 0.36 · 2.15 · 2.53 · 2.86 |
| QWK Kaggle (Private) | 0.41816 |

**a) Es el mejor modelo individual en validación cruzada.** Tiene el mejor QWK OOF (0.4468) y el mejor RMSE OOF (1.0431) del equipo, y es el mejor en RMSE en los folds 0, 1 y 2 (en el 3 y el 4 gana LightGBM por muy poco). Respecto de LightGBM, gana en QWK en 3 de los 5 folds (Figura 2).

**b) En Kaggle queda debajo de LightGBM.** Con 0.41816, queda 0.008 debajo de LightGBM, y cae 0.029 desde el OOF. Una posible causa, que no se verificó, es su corte entre las clases 1 y 2, el más alto de los modelos finales (2.15, Figura 3): en otros modelos, un corte así manda de más a la clase 1. Con un ruido de ±0.018 en el test, igual no se puede decir que generalice peor.

**c) Aprende de las mismas variables que LightGBM.** Las dos más importantes vuelven a ser `age_pct_in_breed` y `img_emb_4`, muy por encima del resto (Figura 6). Siguen `Sterilized`, la proporción de fotos respecto del promedio del rescatista y varios agregados por rescatista y por raza. 11 de las 25 principales son features del `01`, y solo 7 de las 283 tienen importancia nula.

![Figura 6](figuras/fig06_importancia_catboost.png)

*Figura 6: importancia media de las 25 variables principales de CatBoost (gráfico original del notebook `03_catboost`). En naranja, las features del `01`.*

**d) Como es el que más peso recibe en el ensamble, su RMSE es lo que más importa.** El ensamble elige los pesos minimizando el RMSE. En el ensamble v1, CatBoost, con el mejor RMSE y la menor correlación con los otros dos *boostings*, se llevó el 52 %. En el ensamble final, al entrar la red, que es menos parecida, su peso baja al 23 %, aunque sigue siendo el *boosting* con más peso (sección 11).

# 7. Red neuronal (MLP)

## 7.1 Por qué una red neuronal

Es la única familia de modelos del equipo que no es de árboles. En datos tabulares suele quedar algo abajo de los *boostings*, pero se equivoca de forma distinta, y eso es lo que más aporta a un ensamble.

## 7.2 Cómo se armó

`03_nn` es una copia de la plantilla con las 283 features del `01`. Dentro de cada fold, y ajustando todo **solo con el train del fold**:

1. **Categóricas:** cada categoría recibe un índice y pasa por una capa de *embedding* (un vector aprendido por categoría, de tamaño hasta 16). Las categorías que no aparecen en train comparten un índice de "desconocido".
2. **Numéricas:** se imputan con la mediana, se agrega un indicador por cada columna con faltantes y se transforman a distribución normal con `QuantileTransformer`, para que las variables con valores extremos no dominen.
3. **Red:** capas lineales con `BatchNorm`, activación `SiLU` y `Dropout`, y una salida continua con pérdida MSE. La salida arranca en el promedio del target para converger más rápido.
4. **Entrenamiento:** AdamW; el *learning rate* baja a la mitad cuando la validación se estanca, y el *early stopping* se queda con la mejor época. Se promedian **3 semillas por fold**, porque una red sola varía bastante según la inicialización.

**Tabla 7: hiperparámetros de la red neuronal.** No se hizo búsqueda.

| Parámetro | Valor | Qué controla |
|---|---|---|
| Capas ocultas | 512 → 256 → 64 | Tamaño de la red. |
| Dropout | 0.3 | Apaga al azar el 30 % de las neuronas al entrenar (regularización). |
| Learning rate | 1e-3 | Tamaño de los pasos del optimizador. |
| Weight decay | 1e-4 | Penalización L2 de los pesos. |
| Tamaño de lote | 256 | Mascotas por paso de entrenamiento. |
| Épocas máx. / paciencia | 60 / 8 | Corta si 8 épocas seguidas no mejoran el RMSE de validación. |
| Semillas por fold | 3 (42, 43, 44) | Se promedian. |
| Hardware | CPU | |

## 7.3 Resultados

**Tabla 8: resultados de la red neuronal.**

| | Valor |
|---|---|
| QWK OOF | 0.4438 |
| RMSE OOF | 1.0457 |
| QWK por fold | 0.4440 · 0.4292 · 0.4763 · 0.4645 · 0.4076 |
| RMSE por fold | 1.0319 · 1.0342 · 1.0491 · 1.0800 · 1.0396 |
| Mejor época (15 entrenamientos) | entre 1 y 4 |
| Umbrales optimizados | 0.41 · 2.11 · 2.44 · 2.87 |
| Exactitud OOF (clase exacta) | 38,6 % |
| QWK Kaggle (Private) | 0.40973 |

**a) Queda a la par de los boostings en validación.** Con 0.4438 de QWK OOF empata con LightGBM (0.4435), y su RMSE (1.0457) queda apenas arriba. Es un buen resultado para una red en datos tabulares, donde suele quedar más abajo.

**b) Sobreajusta casi de inmediato.** En los 15 entrenamientos (5 folds × 3 semillas), la mejor época cae **entre la 1 y la 4**, y el RMSE de validación sube desde el principio (Figura 7). La red memoriza el train enseguida: el *early stopping* la rescata, pero se queda con una red que entrenó muy poco. Más regularización (red más chica, más *dropout* y *weight decay*, *learning rate* más bajo) es la mejora más clara para probar.

![Figura 7](figuras/fig07_curvas_nn.png)

*Figura 7: RMSE de validación por época, una línea por fold y semilla (gráfico original del notebook `03_nn`). El error sube casi desde el principio. Las líneas se agrupan por fold: el fold 3 es el más difícil.*

**c) Es la que más cae al pasar a Kaggle.** Saca 0.40973, 0.034 menos que en OOF, la caída más grande del equipo. Es coherente con el sobreajuste, pero con el ruido del test (±0.018) no alcanza para afirmarlo.

**d) Predice más la clase 4 que los boostings.** En la matriz de confusión OOF (Figura 8), acierta el 56 % de la clase 4, contra el 49 % de LightGBM, y el 45 % de la 1. A cambio, acierta menos la clase 2 (27 %). Su reparto de clases predichas es 25,9 % · 21,9 % · 24,9 % · 27,4 % para las clases 1 a 4. Como los boostings, nunca predice la clase 0.

![Figura 8](figuras/fig08_confusion_nn.png)

*Figura 8: matriz de confusión OOF de la red neuronal, en porcentaje de cada clase real.*

**e) Es el modelo que más pesa en el ensamble final.** No entró al ensamble v1 porque sus archivos de salida no estaban disponibles como input. En el ensamble final entra su v3 (sección 7.4) y se lleva el **41 %** del peso: su correlación con los *boostings* es de 0.92 a 0.93, contra 0.95 a 0.98 entre *boostings*. Cae mucho en Kaggle cuando se la envía sola, pero aporta lo que los árboles no tienen (sección 11).

## 7.4 Versiones siguientes: v2 y v3 (issue #2)

Para corregir el sobreajuste se probaron dos versiones más, fijando antes de correrlas el criterio para adoptarlas: que bajen el RMSE OOF sin que el QWK OOF caiga más de ~0.005.

- **v2 (`03_nn_v2`):** red más chica (256-128), *dropout* 0.5, `lr` 3e-4, `weight_decay` 1e-2, lotes de 512 y paciencia 12. Ya no sobreajusta: la mejor época pasa a estar entre la 8 y la 27.
- **v3 (`03_nn_v3`):** la misma red que la v2, pero promedia **8 semillas** por fold en vez de 3, en GPU.

**Tabla 8b: las tres versiones de la red.**

| | v1 | v2 | v3 |
|---|---|---|---|
| RMSE OOF | 1.0457 | 1.0442 | **1.0437** |
| QWK OOF | **0.4438** | 0.4414 | 0.4432 |
| Mejor época | 1–4 | 8–27 | 8–29 (media 16) |
| QWK Kaggle (Private) | 0.40973 | no se envió | 0.40993 |

La v3 baja el RMSE OOF 0.0020 respecto de la v1 y lo mejora en 4 de 5 folds; el QWK OOF queda empatado (−0.0006). Cumple el criterio, así que **la v3 reemplaza a la v1** como versión oficial de la red, y es la que entra al ensamble final. En Kaggle empata con la v1 (0.40993 contra 0.40973), una diferencia mucho menor que el ruido del test.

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
3. **Modelo:** la rama XGBoost de la plantilla, sin cambios en los hiperparámetros (Tabla 9). Solo se agregó que guarde, en cada fold, la importancia de cada feature y la iteración en la que cortó el *early stopping*.
4. **Análisis (sección nueva del notebook):** RMSE y QWK por fold, una tabla comparativa contra los otros modelos del equipo, la distribución de clases predichas, la matriz de confusión y el top 30 de features.
5. **Umbrales para test (sección nueva):** además del `submission.csv` oficial, genera un `submission_dist.csv` con umbrales que reproducen la proporción de clases de train. Sirve para comparar los dos criterios de corte, aunque no se pudo evaluar en Kaggle porque la competencia solo acepta archivos llamados `submission.csv`.

## 8.3 Hiperparámetros y criterios de elección

**No se hizo búsqueda de hiperparámetros.** Se usaron los valores que trae la plantilla del equipo, con tres criterios:

- **Mismo protocolo que LightGBM.** LightGBM también usa los hiperparámetros de la plantilla, así que la comparación entre los dos refleja el algoritmo y no cuánto se ajustó cada uno.
- **Valores razonables sin ajustar.** Son configuraciones habituales para *boosting* en datos tabulares de este tamaño: *learning rate* bajo con muchos árboles y *early stopping*, y submuestreo de filas y columnas.
- **Evitar sobreajustar la validación.** Con 5 folds y un QWK que varía bastante entre folds (desvío de ~0.028, ver sección 4), probar muchas combinaciones y quedarse con la mejor sobre esos mismos folds produce un CV optimista. Se priorizó tener un resultado comparable y honesto.

**Tabla 9: hiperparámetros de XGBoost y qué controla cada uno.**

| Parámetro | Valor | Qué controla | Por qué ese valor |
|---|---|---|---|
| Objetivo | `reg:squarederror` (default) | La función que minimiza: error cuadrático | Es el enfoque común del equipo: regresión y después umbrales. |
| `n_estimators` | 5000 | Cantidad máxima de árboles | Es solo un techo: el *early stopping* corta mucho antes (entre 783 y 1.238 árboles). |
| `learning_rate` | 0.01 | Cuánto aporta cada árbol nuevo | Bajo: aprende de a poco y generaliza mejor, a costa de necesitar más árboles. Es el mismo que en LightGBM. |
| `early_stopping_rounds` | 200 | Corta si el error de validación no mejora en 200 árboles seguidos | Evita entrenar de más. Se elige el número de árboles con el fold de validación, igual que en los otros modelos. |
| `max_depth` | 7 | Profundidad máxima de cada árbol (hasta 2⁷ = 128 hojas) | Permite interacciones de hasta 7 variables. Es el equivalente aproximado de `num_leaves=70` de LightGBM. |
| `subsample` | 0.8 | Proporción de filas que ve cada árbol | Agrega aleatoriedad para que los árboles no se parezcan tanto entre sí. |
| `colsample_bytree` | 0.6 | Proporción de features que ve cada árbol | Ídem, por columnas; con 283 features evita que todos los árboles usen las mismas. |
| `tree_method` | `hist` | Algoritmo para buscar las divisiones | Agrupa los valores en intervalos: es mucho más rápido y es el que permite categóricas nativas. |
| `enable_categorical` | `True` | Manejo nativo de las 16 categóricas | Evita tener que codificarlas a mano. |
| `min_child_weight`, `reg_lambda`, `gamma` | 1, 1, 0 (defaults) | Regularización: tamaño mínimo de las hojas, penalización L2 y ganancia mínima para dividir | No se tocaron. Es la regularización más baja razonable, y es una de las hipótesis para explicar el resultado (sección 8.5). |
| `random_state` | 42 | Semilla | La común del equipo. Una sola semilla, sin promediar. |

## 8.4 Resultados

**Tabla 10: XGBoost frente a LightGBM.**

| | XGBoost | LightGBM |
|---|---|---|
| QWK OOF | 0.4343 | **0.4435** |
| RMSE OOF | 1.0482 | **1.0441** |
| QWK por fold | 0.402 – 0.460 | 0.408 – 0.483 |
| Árboles por fold (*early stopping*) | 783 – 1.238 | 635 – 973 |
| Umbrales optimizados | 0.41 · 2.12 · 2.47 · 2.93 | 0.40 · 2.07 · 2.50 · 2.94 |
| QWK OOF con umbrales por distribución | 0.4325 | 0.4424 |
| QWK Kaggle (Private) | 0.41258 | **0.42647** |

**a) XGBoost queda debajo de LightGBM de forma consistente.** Con los hiperparámetros de la plantilla, XGBoost es el más bajo de los modelos finales en QWK OOF (0.4343), aunque supera con claridad a los baselines (0.4208 y 0.4248). Contra LightGBM, que también usa los hiperparámetros de la plantilla, **pierde en los 5 folds, tanto en QWK como en RMSE** (Figura 9).

![Figura 9](figuras/fig09_xgb_vs_lgbm_por_fold.png)

*Figura 9: QWK (izquierda) y RMSE (derecha) por fold de XGBoost y LightGBM. XGBoost queda peor en todos los folds y en las dos métricas; la diferencia más grande está en el fold 2.*

La diferencia es sistemática:

- La caída media de QWK por fold es de **−0.0092**, con un desvío de 0.0075 entre folds. Una prueba *t* pareada da **t ≈ −2.8**.
- El RMSE también es peor en los 5 folds (de +0.002 a +0.010). Por lo tanto, la diferencia no viene de los umbrales sino de la predicción continua.
- En un *bootstrap* por rescatista con el tamaño del test (1.000 réplicas, el mismo que estima el ruido del test en la sección 4), XGBoost queda debajo de LightGBM en el **92 %** de las réplicas. La diferencia media es −0.0093, con un intervalo del 95 % de [−0.022, +0.002].

La conclusión es que, con esta configuración, XGBoost es **probablemente peor que LightGBM**, aunque por poco: el intervalo todavía roza el cero.

**Kaggle lo confirma.** XGBoost obtuvo **0.41258** en el Private, 0.014 debajo de LightGBM (0.42647). La diferencia cae dentro del intervalo que anticipaba el *bootstrap* ([−0.022, +0.002]) y va en la misma dirección que en los 5 folds. La caída de OOF a Kaggle (−0.022) es algo mayor que la de LightGBM (−0.017), pero con un ruido de ±0.018 en el test esa diferencia no alcanza para decir que generalice peor.

**b) Reparte las clases razonablemente bien.** Los umbrales de XGBoost se parecen a los de LightGBM (el corte entre las clases 1 y 2 queda en 2.12, en el medio del rango de 2.07 a 2.15 de los modelos finales, Figura 3). En test, con esos umbrales, asigna la clase 1 al 22,9 % (en train es el 20,6 %), la 2 al 24,6 % (26,9 %), la 3 al 25,7 % (21,7 %) y la 4 al 26,8 % (28,0 %). No manda de más a la clase 1, aunque sobrerrepresenta la clase 3 en unos 4 puntos. Con umbrales por distribución el QWK OOF queda casi igual (0.4325 contra 0.4343), así que, como en los demás modelos, ese criterio no mejora el OOF y solo se puede evaluar en Kaggle.

**c) Errores parecidos a LightGBM, con algo más de clase 3.** En la matriz de confusión OOF, XGBoost acierta el 44 % de la clase 1, el 29 % de la 2, el 31 % de la 3 y el 49,5 % de la 4. LightGBM acierta 42 %, 34 %, 29 % y 49 %, respectivamente. La mayor diferencia es que XGBoost manda más mascotas de clase 2 a la clase 3. Tampoco predice la clase 0.

**d) Las mismas variables dominan, pero las ordena distinto.** La feature más importante vuelve a ser `age_pct_in_breed`, y en el top 5 también están `age_vs_breed_mean` e `img_emb_4`, igual que en LightGBM (Figura 10). Pero hay diferencias notorias: `breed1_fee_mean`, `is_group` (si la publicación tiene más de un animal), `age_years` y `rescuer_desc_missing_ratio` suben mucho respecto de LightGBM. Solo 17 de las 30 features principales coinciden entre los dos modelos.

![Figura 10](figuras/fig10_xgb_importancia.png)

*Figura 10: las 15 features más importantes de XGBoost, con el puesto que ocupan en LightGBM. La edad relativa a la raza y el embedding de la foto encabezan en los dos; `is_group` y `age_years` están entre las primeras en XGBoost y casi al final en LightGBM.*

Hay que tener cuidado con esta comparación: **XGBoost mide la importancia como el gain medio por división, y LightGBM como el gain total**. Una variable binaria como `is_group` se usa en pocas divisiones, pero cada una separa mucho, así que sube en el ranking de XGBoost aunque aporte poco en total. La raza y el estado, que en LightGBM eran categóricas muy importantes (`Breed1` era la 3ª), en XGBoost quedan en los puestos 32 y 36.

**e) Aporta poca diversidad al ensamble.** La correlación entre las predicciones continuas de XGBoost y LightGBM es de **0.966** en el OOF: XGBoost aporta algo distinto, pero no mucho. Para anticipar cuánto suma, se probó mezclar sus predicciones con las de LightGBM (Figura 11): el mejor RMSE se logra con **~28 % de XGBoost**, y baja de 1.0441 a **1.0434**. Una mezcla mitad y mitad da 1.0439.

![Figura 11](figuras/fig11_mezcla_xgb_lgbm.png)

*Figura 11: RMSE OOF de la mezcla de XGBoost y LightGBM según el peso de XGBoost. La curva baja apenas hasta un peso de ~0.3 y después sube: XGBoost suma muy poco y, con mucho peso, empeora la mezcla.*

*El peso óptimo se eligió mirando el mismo OOF que se evalúa, así que la mejora de 0.0007 es optimista; es un indicio, no una estimación del ensamble final.*

## 8.5 Hallazgos y conclusiones sobre XGBoost

1. **Con los hiperparámetros de la plantilla, XGBoost es el modelo final más bajo** (QWK OOF 0.4343, RMSE 1.0482), y la diferencia con LightGBM es consistente: peor en los 5 folds y en las dos métricas. En Kaggle también queda debajo de LightGBM (0.41258 contra 0.42647).
2. **La causa probable es la configuración, no el algoritmo.** No se verificó con corridas, pero hay dos hipótesis razonables:
   - Con `max_depth=7` y la regularización por defecto (`min_child_weight=1`, sin `gamma`), XGBoost puede armar hasta 128 hojas por árbol con muy pocos casos en cada una. LightGBM tiene como máximo 70 hojas, y CatBoost, con árboles simétricos de 64 hojas y penalización L2, es el mejor en OOF.
   - XGBoost usa solo 2 de las 283 features con gain nulo: prácticamente todas entran en algún árbol, incluidas muchas que aportan muy poco.
3. **Aprende lo mismo que los otros boostings.** La edad relativa a la raza, el embedding de la foto y los agregados por raza y por rescatista vuelven a ser lo más importante, lo que refuerza la conclusión de que el techo lo marcan las features.
4. **Su aporte al ensamble es chico.** Está muy correlacionado con LightGBM (0.966) y, en una mezcla simple, conviene darle poco peso. En el ensamble v1 recibió el 16 % del peso; en el ensamble final entra su v2 ajustada (sección 8.6), con el 19 % (sección 11).

## 8.6 Ajuste de hiperparámetros: v2 (issue #1)

El notebook `03_xgb_tuning` (en Kaggle: `xgboost-ajuste-de-hiperpar-metros`) prueba las mejoras que sugería la sección anterior con una **búsqueda por pasos** sobre la v1: en cada paso cambia un grupo de parámetros y adopta el cambio solo si baja el RMSE OOF.

**Tabla 10b: búsqueda por pasos de XGBoost.**

| Paso | Qué se probó | Mejor RMSE OOF | ¿Se adopta? |
|---|---|---|---|
| 0 | v1 (referencia) | 1.0482 | — |
| 1 | `max_depth` 4, 5, 6 | 1.0484 | No (queda 7) |
| 2 | `min_child_weight` 5, 10 | 1.0478 | Sí (10) |
| 3 | `reg_lambda` 2, 5 | 1.0474 | Sí (5) |
| 4 | `colsample_bytree` 0.4 | 1.0454 | Sí |
| 5 | Promedio de 3 semillas | **1.0442** | Sí |

**Resultado (v2):** QWK OOF 0.4343 → **0.4410**, RMSE OOF 1.0482 → **1.0442** y Kaggle 0.41258 → **0.41813**. Mejora el QWK en 4 de 5 folds. La v2 **reemplaza a la v1** como versión oficial de XGBoost y es la que entra al ensamble final.

- **La hipótesis de los árboles profundos no se confirmó.** Achicar `max_depth` no mejora; lo que más rinde es que cada árbol vea menos features (`colsample_bytree` 0.4) y promediar semillas.
- **Los pasos 2 y 3 mejoran muy poco** (0.0004 a 0.0006 de RMSE) y pueden ser ruido.
- **Con el ajuste, XGBoost alcanza a LightGBM en RMSE** (1.0442 contra 1.0441), aunque sigue un poco abajo en QWK OOF (0.4410 contra 0.4435) y en Kaggle (0.41813 contra 0.42647). Su correlación con LightGBM sigue siendo alta (0.975), así que en el ensamble final recibe el 19 % del peso.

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

**Tabla 11: hiperparámetros de la regresión logística.** Son los de la plantilla; no se hizo búsqueda.

| Parámetro | Valor | Qué controla |
|---|---|---|
| `C` | 0.5 | Inversa de la regularización L2: cuanto más bajo, más se achican los coeficientes. 0.5 regulariza algo más que el default (1), razonable con cientos de columnas después del *one-hot*. |
| `max_iter` | 2000 | Iteraciones máximas del optimizador (`lbfgs`). Con tantas columnas, el default (100) puede no converger. |
| `min_frequency` (*one-hot*) | 20 | Casos mínimos para que una categoría tenga su propia columna. |
| Imputación de numéricas | −1 | Valor que reemplaza a los faltantes. |
| Semilla | 42 | La común del equipo. |

## 9.3 Resultados

**Tabla 12: la regresión logística frente al otro baseline y a LightGBM.**

| | Regresión logística | Random Forest | LightGBM |
|---|---|---|---|
| QWK OOF | **0.4248** | 0.4208 | 0.4435 |
| RMSE OOF | 1.0689 | 1.0601 | **1.0441** |
| RMSE por fold | 1.046 – 1.088 | 1.045 – 1.098 | 1.033 – 1.079 |
| Umbrales optimizados | 0.48 · 2.01 · 2.43 · 3.07 | 0.33 · 2.21 · 2.50 · 2.86 | 0.40 · 2.07 · 2.50 · 2.94 |
| QWK Kaggle (Private) | 0.39848 | 0.39375 | **0.42647** |
| Caída OOF → Kaggle | −0.026 | −0.027 | −0.017 |

*El RMSE OOF de la regresión logística se reconstruyó a partir del RMSE de cada fold que imprime el notebook, ponderado por el tamaño de cada fold, igual que el de CatBoost. El notebook no imprime el QWK por fold.*

![Figura 12](figuras/fig12_logreg_rmse_por_fold.png)

*Figura 12: RMSE de validación por fold de los dos baselines y de LightGBM. La regresión logística queda peor que LightGBM en los 5 folds; la diferencia es muy grande en el fold 0 (+0.047) y chica en los folds 3 y 4. Contra el Random Forest, pierde en los folds 0 a 2 y gana en el 3 y el 4.*

**a) Es el mejor baseline en QWK, pero el peor modelo en RMSE.** Con 0.4248 de QWK OOF supera al Random Forest (0.4208) y también en Kaggle (0.39848 contra 0.39375). Sin embargo, su RMSE OOF (1.0689) es el más alto de todos los modelos del equipo. Es un ejemplo de lo que se discute en la sección 12: el QWK suma el efecto del modelo y el de los umbrales, y dos modelos con RMSE distinto pueden terminar con el QWK invertido. La diferencia de QWK entre los dos baselines (0.004) es además mucho menor que el ruido entre folds (~0.028), así que en la práctica **los dos baselines empatan**.

Una explicación posible de por qué ordena bien las clases aunque su RMSE sea alto: la regresión logística no minimiza el error cuadrático, sino la pérdida logarítmica de cada clase. Su predicción continua (el valor esperado) no está optimizada para quedar cerca del valor real, pero sí para ordenar a las mascotas por probabilidad de adopción lenta, que es lo que aprovechan los umbrales.

**b) Es inestable entre folds.** Su RMSE va de 1.046 a 1.088 y no sigue el patrón de los demás modelos. En todos los modelos de árboles y en la red, el fold 3 es claramente el más difícil y los folds 0, 1 y 4 los más fáciles. En la regresión logística, en cambio, el fold 0 es casi tan malo como el 3 (1.080 contra 1.088), y ahí pierde 0.047 contra LightGBM. Una hipótesis, no verificada, es que en ese fold algunas features toman en validación valores fuera del rango visto en train (por ejemplo, agregados de rescatistas muy grandes), y un modelo lineal los extrapola sin límite, mientras que un árbol los trata como el valor más extremo que conoce.

**c) Sus umbrales son los más abiertos.** El corte entre las clases 3 y 4 queda en **3.07**, contra 2.86–2.94 en todos los demás modelos (Figura 3), y el corte entre las clases 1 y 2, en 2.01, por debajo del rango de 2.07–2.15 de los modelos finales. Como el valor esperado de una clasificación tiende a quedar en el medio de la escala (promedia probabilidades de clases distintas), los umbrales necesitan otra forma para repartir bien las clases. Esto confirma que los umbrales **dependen de cada modelo** y no se pueden reutilizar entre ellos; el ensamble los vuelve a ajustar sobre la combinación.

**d) Pierde algo más que LightGBM al pasar a Kaggle.** La caída de QWK OOF a Kaggle (−0.026) es casi idéntica a la del Random Forest (−0.027) y algo mayor que la de LightGBM (−0.017). Con un ruido de ±0.018 en el test, no se puede concluir que generalice peor; solo que **los dos baselines quedan ~0.03 debajo de LightGBM también en Kaggle**, así que la ventaja de los modelos finales se mantiene fuera de la validación.

## 9.4 Conclusiones sobre la regresión logística

1. **Cumple su rol de piso.** Todos los modelos finales la superan en QWK OOF (de +0.010 con XGBoost a +0.022 con CatBoost) y en RMSE en los 5 folds. Lo que agregan los modelos no lineales es real, aunque no enorme.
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

**Tabla 13: hiperparámetros del Random Forest.** No se hizo búsqueda: el notebook trae una grilla chica (`RUN_TUNING`), pero está apagada.

| Parámetro | Valor | Qué controla |
|---|---|---|
| `n_estimators` | 600 | Cantidad de árboles. En un Random Forest más árboles no sobreajustan, solo estabilizan el promedio; 600 es un valor holgado. |
| `min_samples_leaf` | 8 | Casos mínimos por hoja. Hojas más grandes dan predicciones más suaves y menos sobreajuste; el default (1) deja árboles que memorizan casos individuales. |
| `max_features` | 0.33 | Fracción de features que mira cada división. Un tercio es la regla habitual en regresión: hace que los árboles sean distintos entre sí, que es lo que reduce el error al promediar. |
| `TE_SMOOTHING` | 20 | Peso de la media global en el target encoding. |
| Semilla | 42 | La común del equipo. |

## 10.3 Resultados

**Tabla 14: el Random Forest frente al otro baseline y a LightGBM.**

| | Random Forest | Regresión logística | LightGBM |
|---|---|---|---|
| QWK OOF | 0.4208 | 0.4248 | **0.4435** |
| RMSE OOF | 1.0601 | 1.0689 | **1.0441** |
| QWK por fold | 0.385 – 0.460 | — | 0.408 – 0.483 |
| RMSE por fold | 1.045 – 1.098 | 1.046 – 1.088 | 1.033 – 1.079 |
| Umbrales optimizados | 0.33 · 2.21 · 2.50 · 2.86 | 0.48 · 2.01 · 2.43 · 3.07 | 0.40 · 2.07 · 2.50 · 2.94 |
| QWK Kaggle (Private) | 0.39375 | 0.39848 | **0.42647** |
| Caída OOF → Kaggle | −0.027 | −0.026 | −0.017 |

*El QWK por fold usa los umbrales globales, igual que en los demás modelos.*

![Figura 13](figuras/fig13_rf_qwk_por_fold_y_ablacion.png)

*Figura 13: a la izquierda, QWK de validación por fold del Random Forest y de LightGBM: el Random Forest queda debajo en los 5 folds, por 0.019 a 0.029. A la derecha, la ablación: las features del `01` suben el QWK OOF de 0.407 a 0.421, y el target encoding no cambia nada.*

**a) Queda debajo de LightGBM de forma pareja.** El Random Forest pierde contra LightGBM en los **5 folds**, tanto en QWK (de −0.019 a −0.029, Figura 13) como en RMSE (de +0.012 a +0.021). Es una diferencia más grande y más regular que la que hay entre los modelos finales (sección 4), así que acá sí se puede decir que LightGBM es mejor. Como los dos modelos usan las mismas features y los mismos folds, esa ventaja viene del algoritmo: los árboles en secuencia de un *boosting* corrigen errores que un promedio de árboles independientes no corrige.

**b) Las features del `01` aportan; el target encoding, no.** La ablación (Figura 13, derecha) entrena el mismo Random Forest con tres conjuntos de features:

- Pasar de las 171 features del `00` a las 283 del `00` + `01` sube el QWK OOF en **+0.014** (0.4069 → 0.4213) y baja el RMSE de 1.0676 a 1.0601. Es la confirmación más directa de que el `01` (embeddings de imagen y texto, calidad de imagen, features relativas) mejora la predicción.
- Agregar el target encoding deja el RMSE **exactamente igual** (1.0601) y el QWK prácticamente igual (−0.0005, dentro del ruido). Una explicación probable es que la información de la raza y del estado ya está en features no supervisadas del `00`, como el promedio de edad o de tarifa por raza y la frecuencia de cada raza. Coincide con que las 6 columnas de target encoding suman apenas el **2,5 %** de la importancia del modelo.

Los umbrales de cada configuración se ajustan sobre su propio OOF, así que los tres QWK son algo optimistas en la misma medida y la comparación sigue siendo justa.

**c) Comprime las predicciones hacia el medio.** El Random Forest promedia hojas de al menos 8 casos en 600 árboles, y eso empuja las predicciones hacia la media. En el OOF, la mediana de la predicción continua es casi igual para las clases reales 0 a 3 (de 2.2 a 2.4), y solo la clase 4 se separa con claridad (2.8) (Figura 14, derecha). Con predicciones tan juntas, los umbrales también quedan muy juntos:

- Las clases 2 y 3 se reparten entre cortes que están a solo 0.29 y 0.36 de distancia (2.21 · 2.50 · 2.86).
- El corte entre las clases 1 y 2 queda en **2.21**, por encima del rango de 2.07 a 2.15 de los modelos finales (Figura 3). Por eso manda más mascotas a la clase 1: el **28 %** del OOF, contra el 20,6 % real, y deja la clase 4 corta (22,6 % contra 28 %) (Figura 14, centro).
- Acierta bien las puntas: el 49 % de la clase 1 y el 47 % de la 4. En el medio acierta poco: el 30 % de la clase 2 y el 26 % de la 3, que se confunde sobre todo con la 2 (Figura 14, izquierda). Como todos los modelos, no predice la clase 0.

![Figura 14](figuras/fig14_rf_diagnostico_oof.png)

*Figura 14: diagnóstico OOF del Random Forest (gráfico original del notebook `02_rf`). Izquierda: matriz de confusión normalizada por fila. Centro: distribución de clases real y predicha. Derecha: predicción continua por clase real, con los umbrales en líneas punteadas.*

**d) Usa las mismas variables que los boostings.** Las features del `01` suman el **52,5 %** de la importancia por impureza. Las más importantes son las mismas que en LightGBM, CatBoost y XGBoost: la edad relativa a la raza (`age_pct_in_breed`, primera por lejos), la diferencia de edad con el promedio de la raza (`age_vs_breed_mean`) y el embedding de la foto (`img_emb_4`).

La importancia por impureza favorece a las variables continuas con muchos valores distintos, así que el notebook la contrasta con la **importancia por permutación**: en el último fold, se mezcla una feature por vez y se mide cuánto empeora el RMSE (Figura 15).

- Las tres primeras se confirman: mezclar `age_pct_in_breed` empeora el RMSE en 0.012, e `img_emb_4`, en 0.008.
- En cambio, **14 de las 25** features más importantes por impureza casi no mueven el RMSE al mezclarlas (menos de 0.001). Entre ellas hay varias de las etiquetas de imagen (`imgall_label_score_max_max`, 6ª por impureza) y de los agregados por rescatista.
- `rescuer_same_breed_ratio` da negativo: el modelo predice algo mejor con esa feature mezclada.

![Figura 15](figuras/fig15_rf_permutacion.png)

*Figura 15: aumento del RMSE al permutar cada una de las 25 features más importantes por impureza, en la validación del último fold (gráfico original del notebook `02_rf`). ★ = feature del `01`; ◆ = target encoding.*

**e) Pasa a Kaggle como el otro baseline.** Con 0.39375 en el Private, cae −0.027 desde el OOF, casi lo mismo que la regresión logística (−0.026) y algo más que LightGBM (−0.017). Como se discutió en la sección 9.3, con un ruido de ±0.018 en el test no se puede decir que generalice peor: lo firme es que los dos baselines quedan ~0.03 debajo de LightGBM también en Kaggle.

## 10.4 Conclusiones sobre el Random Forest

1. **Cumple su rol de piso.** Todos los modelos finales lo superan en QWK OOF (de +0.014 con XGBoost a +0.026 con CatBoost), y LightGBM le gana en los 5 folds en QWK y en RMSE.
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

Hubo dos versiones. La **v1** (11 de diciembre) agregó cuatro cosas al promedio simple de la plantilla:

1. **Pesos optimizados:** pesos no negativos que suman 1 y minimizan el RMSE OOF de la combinación (optimizador SLSQP). Como los *boostings* están muy correlacionados, darles a todos el mismo peso no es lo mejor.
2. **Umbrales más estables:** en vez de una sola corrida de Nelder-Mead, se ajustan los umbrales en **30 *bootstraps*** del OOF, remuestreando rescatistas completos, y se promedian.
3. **QWK validado por fold:** en cada fold se ajustan pesos y umbrales con los otros 4 y se evalúa en ese. Es una estimación más honesta que el QWK OOF, porque no evalúa sobre los mismos datos con los que ajusta, y es lo más parecido a lo que pasa con test.
4. **Umbrales por distribución:** una segunda submission con umbrales que dejan en test la misma proporción de clases que en train. No se pudo evaluar, porque la competencia solo acepta archivos llamados `submission.csv`.

La **versión final** (15 de diciembre) cambió tres cosas:

1. **Carga por versión.** Las versiones de un modelo guardan los archivos con el mismo nombre (`oof_nn.csv`, por ejemplo), y en la v1 la segunda pisaba a la primera. Ahora cada par de archivos se identifica por la carpeta del input (`nn_v3`, `xgb_v2`).
2. **Una versión por modelo, la oficial de cada uno.** Los pesos óptimos deciden cuánto aporta cada modelo; uno que no sumara quedaría con peso 0.
3. **Tres criterios de umbrales, comparados con la misma validación por fold:** `opt` (optimizados en el OOF, promedio de *bootstraps*), `dist` (por distribución) y `mix` (promedio de los dos). El criterio elegido se guarda como `submission.csv`, y se envió una versión del notebook por criterio para medir los tres en Kaggle.

## 11.2 Qué modelos entran

- **v1:** LightGBM, CatBoost y XGBoost. La red neuronal no entró porque sus archivos no estaban en el input del ensamble.
- **Final:** la versión oficial de cada modelo final, desde el kernel original de cada integrante: LightGBM v1, CatBoost v1, XGBoost v2 (ajustado, sección 8.6) y la red neuronal v3 (sección 7.4).

Hubo una versión intermedia del mismo día que usaba seis candidatos: además de los anteriores, LightGBM v2 y la red v1 y v2 (LB 0.43393). Se reemplazó cuando el equipo dejó una sola versión oficial por modelo: LightGBM v2 se descartó porque cayó en Kaggle (0.41232), y XGBoost v2 y la red v3 reemplazaron a sus versiones anteriores. El ensamble final, con menos modelos, queda igual en RMSE OOF (1.0372 contra 1.0368) y algo mejor en Kaggle.

Los baselines no entran en ninguna versión: el notebook solo los muestra como referencia.

## 11.3 Resultados

**Tabla 15: el ensamble frente a los modelos que combina.**

| | RMSE OOF | QWK OOF | Peso v1 | Peso final | QWK Kaggle (Private) |
|---|---|---|---|---|---|
| CatBoost | 1.0431 | 0.4468 | 0.521 | 0.231 | 0.41816 |
| LightGBM | 1.0441 | 0.4435 | 0.316 | 0.174 | 0.42647 |
| XGBoost v1 | 1.0482 | 0.4343 | 0.163 | — | 0.41258 |
| XGBoost v2 | 1.0442 | 0.4410 | — | 0.187 | 0.41813 |
| Red neuronal v3 | 1.0437 | 0.4432 | — | 0.408 | 0.40993 |
| **Ensamble v1** | 1.0406 | 0.4501 (validado por fold: 0.4487) | | | 0.42654 |
| **Ensamble final** | **1.0372** | **0.4530** (validado por fold: **0.4500**) | | | **0.43501** |

*En todos los casos, el QWK OOF ajusta los umbrales sobre el mismo OOF que evalúa, así que los valores son comparables entre sí y algo optimistas. El QWK validado por fold del ensamble final es el de los umbrales por distribución, el criterio de la submission; con umbrales optimizados da 0.4520. El promedio simple de los cuatro modelos tiene un RMSE de 1.0378.*

![Figura 16](figuras/fig16_ensamble.png)

*Figura 16: a la izquierda, el peso de cada modelo en el ensamble final. A la derecha, QWK OOF (punto lleno) y en Kaggle (punto vacío) de cada modelo y de las dos versiones del ensamble. El ensamble final es el mejor en las dos métricas.*

**a) Sumar la red es lo que más movió el score.** El RMSE OOF baja de 1.0406 a **1.0372**, y el QWK validado por fold con umbrales optimizados, el mismo criterio de la v1, sube de 0.4487 a 0.4520. Las dos mejoras son más grandes que la que logró la v1 sobre el mejor modelo solo (0.0025 de RMSE). En Kaggle, el ensamble final saca **0.43501**, +0.0085 sobre la v1 y sobre LightGBM. Es la primera vez que una submission del equipo le saca una diferencia clara al mejor modelo individual, aunque sigue estando dentro del ruido del test (±0.018). Lo que hace más creíble la mejora es que va en la misma dirección en las tres medidas: RMSE, QWK validado por fold y Kaggle.

**b) Los pesos premian la diversidad, no al mejor modelo.** La red v3 se lleva el **41 %** del peso, aunque CatBoost tiene mejor RMSE. La razón es que se parece poco a los *boostings*:

- Correlación de la red con los *boostings*: de 0.917 a 0.931.
- Correlación entre *boostings*: de 0.954 a 0.975.

Aun así, el promedio simple de los cuatro modelos (RMSE 1.0378) queda a solo 0.0006 del óptimo: lo que mejora el ensamble es **qué modelos entran**, no los pesos exactos.

**c) Los tres criterios de umbrales empatan en validación, y en Kaggle gana `dist`.**

**Tabla 16: criterios de umbrales del ensamble final.**

| Criterio | Umbrales en test | QWK validado por fold | QWK Kaggle (Private) | Test en la clase 1 |
|---|---|---|---|---|
| `opt` | 0.53 · 2.11 · 2.51 · 2.85 | 0.4520 | 0.42836 | 23,0 % |
| **`dist`** | 1.61 · 2.12 · 2.52 · 2.90 | 0.4500 | **0.43501** | 20,6 % |
| `mix` | 1.07 · 2.12 · 2.52 · 2.88 | 0.4512 | 0.43041 | 23,2 % |

*En train, la clase 1 es el 20,6 %. Los umbrales `opt` son el promedio de 30 bootstraps; `dist` sale de los cuantiles de la predicción de test.*

En validación por fold los tres criterios quedan a 0.002, y en Kaggle a menos de 0.007. Ninguna de esas diferencias es concluyente. Igual se dejó **`dist` por defecto**, por dos razones además del LB:

- **No depende del corte entre las clases 1 y 2 optimizado en el OOF**, que es el más inestable: su desvío entre *bootstraps* es de **0.10**, contra 0.03 a 0.06 en los otros tres cortes.
- **Reparte test en las mismas proporciones que train.** Así corrige por construcción el exceso de predicciones en la clase 1 (23 % de test con `opt`, 25,9 % en el ensamble v1).

Tiene un costo: asigna el 2,7 % de test a la clase 0 (los otros dos criterios no asignan ninguna), y casi todas esas asignaciones son errores, porque ningún modelo distingue bien esa clase. Aplicado al OOF, solo el 8 % de las mascotas que el criterio manda a la clase 0 son realmente de esa clase, y la mitad son de la clase 1. Para el QWK ese costo es bajo, porque confundir 0 con 1 penaliza poco.

## 11.4 Conclusiones sobre el ensamble

1. **El ensamble final es la mejor submission del equipo: 0.43501 en Kaggle.** Supera a la v1 (0.42654) y a todos los modelos individuales, y también es el mejor en RMSE OOF (1.0372) y en QWK validado por fold.
2. **La mejora viene de la diversidad.** Combinar *boostings* parecidos sumaba poco; sumar la red, que es el único modelo sin árboles, es lo que más aportó, y por eso se lleva el 41 % del peso.
3. **Con una versión por modelo alcanza.** Sacar LightGBM v2 y las versiones viejas de la red no empeoró el RMSE OOF del ensamble (1.0372 contra 1.0368 de la versión intermedia de seis candidatos), porque las versiones de un mismo modelo predicen casi lo mismo (correlación 0.98).
4. **Los umbrales siguen siendo el punto frágil.** El corte entre las clases 1 y 2 optimizado en el OOF es inestable. Los umbrales por distribución lo evitan y dieron el mejor LB, aunque la diferencia entre criterios está dentro del ruido.

# 12. Comparación entre modelos

- **Los modelos finales quedan muy juntos.** LightGBM, CatBoost y la red están entre 0.4435 y 0.4468 de QWK OOF, y XGBoost apenas abajo (0.4343; 0.4410 con el ajuste de la sección 8.6). Las diferencias entre ellos son más chicas que lo que varía un mismo modelo entre folds (~0.028), y el orden cambia según la métrica: CatBoost es el mejor en OOF y LightGBM en Kaggle.
- **El RMSE es la medida más estable para comparar.** El QWK suma el efecto del modelo y el de los umbrales; el RMSE mide solo la predicción continua. Por eso el ensamble elige los pesos con el RMSE, y por eso la regresión logística puede ganarle en QWK al Random Forest teniendo peor RMSE (sección 9).
- **Los umbrales son el punto débil de todos.** El corte entre las clases 1 y 2 va de 2.07 a 2.15 en los modelos finales y de 2.01 a 2.21 si se suman los baselines (Figura 3). Los modelos con ese corte más alto mandan de más a la clase 1: el Random Forest (2.21) asigna el 28 % del OOF a esa clase y el ensamble v1 (2.15), el 25,9 % de test, contra el 20,6 % de train. En el ensamble final ese corte es el más inestable, y por eso la submission final usa umbrales por distribución (sección 11).
- **Las mismas variables dominan en todos los modelos de árboles.** En LightGBM, CatBoost, XGBoost y el Random Forest, las más importantes son `age_pct_in_breed`, `img_emb_4` y agregados por rescatista y por raza. Las features del `01` ocupan cerca de la mitad de los primeros puestos.
- **Los boostings predicen casi lo mismo.** La correlación entre las predicciones OOF es de 0.942 entre CatBoost y XGBoost, 0.959 entre CatBoost y LightGBM, y 0.966 entre XGBoost y LightGBM (sección 11). La red neuronal, la única sin árboles, es la más distinta: su correlación con los *boostings* va de 0.89 a 0.93. Por eso es la que más peso recibe en el ensamble final.
- **Las features pesan más que el algoritmo, pero el *boosting* suma.** La ablación del Random Forest muestra que las features del `01` agregan +0.014 de QWK OOF. Con las mismas features, los dos baselines empatan entre sí, y los *boostings* les sacan 0.01–0.03.
- **Ningún modelo predice la clase 0.** Con los umbrales optimizados, el primer corte queda entre 0.33 y 0.48 en todos los modelos, por debajo de casi todas las predicciones. Para el QWK el costo es bajo, porque confundir 0 con 1 penaliza poco, pero ningún modelo sirve para identificar las adopciones del mismo día.

# 13. Discusión y limitaciones

- **Una sola submission por modelo.** El score de Kaggle es una única medición sobre ~4.000 mascotas, con un ruido de ±0.018. Comparar modelos con una sola submission cada uno es poco confiable para diferencias de este tamaño.
- **Ajuste de hiperparámetros limitado.** Solo XGBoost tuvo una búsqueda de hiperparámetros (sección 8.6), y la red se regularizó en dos versiones (sección 7.4). LightGBM usa los de la plantilla, y CatBoost y los baselines, una configuración de partida razonable. Las diferencias entre modelos pueden deberse tanto al algoritmo como a qué tan buena era su configuración.
- **La red neuronal v1 sobreajustaba.** Su mejor época caía entre la 1 y la 4. Las v2 y v3 lo corrigieron con más regularización (mejor época media 16) y bajaron el RMSE, aunque el QWK OOF y el de Kaggle quedaron iguales.
- **Pocas observaciones para comparar.** Con 5 folds, cualquier prueba de diferencias por fold tiene muy poca potencia.
- **Análisis desparejos entre modelos.** Para LightGBM y XGBoost se analizaron las predicciones OOF y de test (correlaciones, *bootstrap*, umbrales alternativos, mezclas). Para CatBoost, la red y la regresión logística solo se usa lo que imprimen los notebooks, porque sus archivos de salida no se analizaron.
- **Optimismo de la validación.** Los umbrales y el *early stopping* se ajustan sobre los mismos folds que se evalúan. Esto infla el QWK OOF (~0.004–0.005 según la estimación de LightGBM) de forma parecida en todos los modelos, así que la comparación sigue siendo válida, pero el valor absoluto es optimista.
- **Elección de umbrales mirando el LB.** Los tres criterios de umbrales del ensamble final empatan en validación. Que `dist` haya quedado por defecto se apoya en parte en su LB, que tiene ruido, aunque también ganó en la versión intermedia de seis candidatos. La mejora sobre la v1 no depende de esa elección: los tres criterios superan a la v1 en Kaggle.
- **Fuga de información.** Ninguna feature usa el target fuera de los folds: el target encoding del Random Forest y el preprocesamiento de la red se ajustan dentro de cada fold, y los folds agrupan por rescatista. No se detectaron fugas.

# 14. Conclusiones y trabajo futuro

**Conclusiones**

1. **Los modelos finales superan con claridad a los baselines.** Están 0.01–0.03 arriba en QWK OOF y 0.01–0.03 arriba en Kaggle, y LightGBM les gana en RMSE en los 5 folds. Lo que agregan los modelos no lineales con *boosting* es real, aunque no enorme.
2. **Entre los modelos finales no hay un ganador claro.** CatBoost es el mejor en validación cruzada (0.4468) y LightGBM en Kaggle (0.42647), pero las diferencias están dentro del ruido.
3. **El paso de predicción continua a clase es la parte más frágil.** El corte entre las clases 1 y 2 es el que más varía entre modelos y define cuántas mascotas van a la clase 1.
4. **El techo lo marcan las features.** Todos los modelos aprenden de las mismas variables y quedan en un rango estrecho. La ablación del Random Forest muestra que las features del `01` suman +0.014 de QWK, y que el target encoding no aporta.
5. **XGBoost, con la configuración de la plantilla, es el modelo final más bajo, y ajustarlo lo acerca.** La v1 pierde contra LightGBM en los 5 folds, en QWK y en RMSE, y también en Kaggle (0.41258 contra 0.42647). La v2 ajustada alcanza a LightGBM en RMSE (1.0442) y sube a 0.41813 en Kaggle. Lo que más ayudó fue que cada árbol vea menos features y promediar semillas, no achicar los árboles.
6. **La red neuronal empata con los boostings en validación.** La v1 llega a 0.4438 de QWK OOF con una red que entrena solo 1 a 4 épocas, y la v3, más regularizada y con 8 semillas, baja el RMSE a 1.0437. Es la que más cae en Kaggle (0.40993 la v3).
7. **Los dos baselines empatan entre sí.** La regresión logística gana en QWK y el Random Forest en RMSE, siempre dentro del ruido: la mayor parte de la señal ya está en las features.
8. **El ensamble final es la mejor submission del equipo: 0.43501 en Kaggle.** La v1 combinaba solo los tres *boostings* y empataba con LightGBM (0.42654). El final combina la versión oficial de cada modelo, con la red neuronal, y mejora en todas las medidas: RMSE OOF 1.0372, QWK validado por fold 0.4500 con umbrales por distribución (0.4520 con optimizados). La mejora viene de la diversidad: la red, el único modelo sin árboles, se lleva el 41 % del peso.

**Modelos usados en el ensamble final**

| Modelo | Notebook | Peso en el ensamble final |
|---|---|---|
| Red neuronal v3 | `03_nn_v3` | 0.408 |
| CatBoost | `03_catboost` | 0.231 |
| XGBoost v2 | `03_xgb_tuning` | 0.187 |
| LightGBM | `03_lgbm` | 0.174 |

Umbrales por distribución; submission en la versión 11 del kernel `kevinleichen/04-ensamble` (la 12 es igual, con la documentación del notebook actualizada).

**Próximos pasos sugeridos**

1. ~~Sumar la red neuronal al ensamble.~~ Hecho (sección 11).
2. ~~Regularizar la red.~~ Hecho en las v2 y v3 (sección 7.4). Como la red es lo que más pesa en el ensamble, cada mejora suya se traslada al resultado final: el próximo paso sería probar otras arquitecturas o más features para ella.
3. Ajustar los hiperparámetros de cada modelo **cambiando de a un parámetro por vez**, para poder atribuir cada efecto, como se hizo con XGBoost (sección 8.6). En XGBoost, lo que más rindió fue `colsample_bytree` y promediar semillas; lo mismo es lo primero para probar en LightGBM y CatBoost.
4. Hacer que los umbrales de cada modelo sean más estables, como ya hace el ensamble: promediar los umbrales obtenidos en varios *bootstraps* del OOF en lugar de una sola corrida de Nelder-Mead.
5. Para comparar modelos, priorizar el RMSE y el QWK OOF por fold, y tomar el score de Kaggle como un control con su margen de ruido, no como criterio único.

# Anexo: reproducibilidad

- **Notebooks** (repositorio del equipo `KLeichen/PetFinder`, con sus salidas):
  - LightGBM: `03_lgbm.ipynb` (en Kaggle: `03_lightgbm`).
  - CatBoost: `03_catboost.ipynb`.
  - Red neuronal: `03_nn.ipynb`, y las versiones siguientes `03_nn_v2.ipynb` y `03_nn_v3.ipynb` (en Kaggle: `red-neuronal-v3`).
  - XGBoost: `03_xgb.ipynb` (en Kaggle: `xgboost`) y su ajuste `03_xgb_tuning.ipynb` (en Kaggle: `xgboost-ajuste-de-hiperpar-metros`).
  - Baselines: `02_logreg.ipynb` y `02_rf.ipynb`.
  - Ensamble: `04_ensamble.ipynb`.
- **Input:** salida del notebook `kevinleichen/01-pre-procesamiento` (`train_features_v1.parquet`, `test_features_v1.parquet`, `feature_list_v1.json`).
- **LightGBM:** Kaggle, CPU. Regresión, `learning_rate` 0.01, `num_leaves` 70, `subsample` 0.8, `colsample_bytree` 0.6, hasta 5.000 árboles con *early stopping* de 200 rondas sobre el fold de validación. Semilla 42.
- **CatBoost:** Kaggle, CPU. Regresión RMSE, hasta 5.000 iteraciones con *early stopping* de 200, `learning_rate` 0.03, `depth` 6, `l2_leaf_reg` 3, Bernoulli con `subsample` 0.8. Semilla 42.
- **Red neuronal:** Kaggle, CPU. PyTorch, capas 512-256-64, *dropout* 0.3, pérdida MSE, AdamW (`lr` 1e-3, `weight_decay` 1e-4), `ReduceLROnPlateau` (factor 0.5, paciencia 3), lotes de 256, hasta 60 épocas con paciencia 8. Semillas 42, 43 y 44.
- **XGBoost:** Kaggle, CPU. Regresión (`reg:squarederror`), `learning_rate` 0.01, `max_depth` 7, `subsample` 0.8, `colsample_bytree` 0.6, `tree_method` `hist`, categóricas nativas, hasta 5.000 árboles con *early stopping* de 200 rondas. Semilla 42.
- **XGBoost v2:** como la v1, con `min_child_weight` 10, `reg_lambda` 5, `colsample_bytree` 0.4 y el promedio de 3 semillas por fold.
- **Red neuronal v3:** Kaggle, GPU. Capas 256-128, *dropout* 0.5, AdamW (`lr` 3e-4, `weight_decay` 1e-2), lotes de 512, paciencia 12; 8 semillas por fold.
- **Regresión logística:** copia de la plantilla con `MODELO = 'logreg'` y sin otros cambios. Kaggle, CPU. `LogisticRegression` multinomial (`C` 0.5, `max_iter` 2000), *one-hot* de las categóricas con `min_frequency` 20, numéricas estandarizadas con faltantes en −1; predicción continua = valor esperado de la clase. Semilla 42.
- **Random Forest:** Kaggle, CPU. `RandomForestRegressor` (600 árboles, `min_samples_leaf` 8, `max_features` 0.33) sobre las 283 features del `01`, con target encoding de `Breed1`, `Breed2`, `State` y los tres colores calculado dentro de cada fold (suavizado 20, `GroupKFold` interno por rescatista). Semilla 42.
- **Ensamble v1:** copia de `xx_ensamble`. Kaggle, sin Internet. Inputs: el `01` y los archivos de LightGBM, CatBoost y XGBoost. Pesos no negativos que suman 1 y minimizan el RMSE OOF (SLSQP); umbrales promediados en 30 *bootstraps* por rescatista; QWK validado por fold ajustando pesos y umbrales en 4 folds.
- **Ensamble final:** el mismo notebook con carga por versión (cada par `oof_`/`test_` se identifica por su carpeta) y tres criterios de umbrales (`opt`, `dist`, `mix`), cada uno evaluado con validación por fold. Kaggle, sin Internet, versiones 9 (`opt`), 10 (`mix`), 11 (`dist`, la final) y 12 (igual a la 11, con la documentación actualizada). Inputs: el `01`, LightGBM, CatBoost, XGBoost v2, la red v3 y el Random Forest (solo referencia), todos desde los kernels originales.
- **Scores de Kaggle:** *Late Submission* del `submission.csv` de cada notebook (9 a 11 de diciembre de 2026; ensamble final: 15 de diciembre). La competencia solo devuelve el Private Score.
- **Análisis adicionales de LightGBM y XGBoost** (correlaciones, distribución de clases en test, *bootstrap*, umbrales alternativos, mezclas): calculados sobre `oof_*.csv`, `test_*.csv`, `importancias_*.csv` y `submission.csv` de las versiones guardadas en Kaggle, con las etiquetas de `train.csv` de la competencia. El *bootstrap* usa 1.000 réplicas, remuestreando rescatistas completos hasta ~3.972 mascotas.
- **Datos de CatBoost, la red neuronal y los baselines:** métricas, umbrales, mejores iteraciones o épocas, matrices de confusión, ablación e importancias, tal como los imprimen los notebooks. El RMSE OOF de CatBoost y el de la regresión logística se reconstruyeron del RMSE por fold.
- **Figuras:** las Figuras 6, 7, 14 y 15 son los gráficos originales de los notebooks `03_catboost`, `03_nn` y `02_rf`. El resto se generó a partir de los valores que imprimen los notebooks y, para LightGBM y XGBoost, de sus archivos de salida. Las Figuras 1 y 16 se actualizaron con el ensamble final.
