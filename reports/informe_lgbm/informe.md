---
title: "PetFinder.my Adoption Prediction — Informe del modelo LightGBM: versión 1 vs. versión 2"
author: "Pia (modelo LightGBM) — equipo PetFinder"
date: "9 de diciembre de 2026"
lang: es
---

# Resumen ejecutivo

El objetivo es predecir la velocidad de adopción de mascotas (`AdoptionSpeed`, de 0 a 4) con la métrica Quadratic Weighted Kappa (QWK). Se entrenaron dos versiones de un LightGBM en modo regresión con umbrales optimizados. La **v1** usa los hiperparámetros de la plantilla del equipo. La **v2** promedia 5 semillas, regulariza más, trata la raza y el estado como numéricas y selecciona features dentro de cada fold.

La v2 mejoró en validación cruzada: QWK OOF **0.4490** contra **0.4435**, y RMSE 1.0415 contra 1.0441. En el test de Kaggle, en cambio, dio peor: **0.41232** contra **0.42647**. El análisis muestra que las dos versiones predicen casi lo mismo (correlación 0.99) y que la diferencia en Kaggle viene sobre todo de **dónde caen los umbrales**. Además, la diferencia es menor que el ruido esperable en un test de ~4.000 mascotas (±0.018). **Ninguna de las dos versiones es demostrablemente mejor.** La parte más frágil del modelo es el paso de predicción continua a clase.

# 1. Introducción y objetivo

PetFinder.my es un portal de Malasia donde se publican mascotas para adopción. La competencia de Kaggle *PetFinder.my Adoption Prediction* pide predecir cuánto tarda en adoptarse cada animal a partir de los datos de su publicación: atributos tabulares, descripción, fotos y metadata.

Dentro del trabajo en equipo, cada integrante entrena un modelo sobre las mismas features y los mismos folds, y al final se combinan en un ensamble. Este informe documenta el modelo **LightGBM** y responde tres preguntas:

1. ¿Qué cambió entre la primera y la segunda versión, y por qué?
2. ¿Esos cambios mejoraron el modelo?
3. ¿Qué conclusiones sirven para los próximos pasos y para el ensamble?

# 2. Datos

- **Fuente:** competencia *PetFinder.my Adoption Prediction* (Kaggle).
- **Tamaño:** 14.993 mascotas en train y 3.972 en test.
- **Variable objetivo:** `AdoptionSpeed`, ordinal de 0 a 4 (0 = mismo día · 1 = 1–7 días · 2 = 8–30 días · 3 = 31–90 días · 4 = no adoptada a los 100 días). Distribución en train: 2,7 % · 20,6 % · 26,9 % · 21,7 % · 28,0 %. La clase 0 es muy minoritaria.
- **Features:** las 283 que generan los notebooks comunes del equipo. El `00` aporta 171 (tabulares, agregados por rescatista y raza, texto, sentiment y metadata de Google Vision). El `01` suma 112 de procesamiento de imágenes y texto: calidad de foto (nitidez, brillo, colorido), embeddings de EfficientNet-B0 de la primera foto y de un transformer multilingüe de la descripción, publicaciones casi duplicadas y features relativas.
- **Particularidad clave:** ningún rescatista aparece a la vez en train y en test. Por eso la validación agrupa por rescatista.

# 3. Metodología común a las dos versiones

Las dos versiones parten de la plantilla del equipo (`xx_modelo_PLANTILLA`) y comparten todo lo que no es el modelo en sí:

- **Validación:** 5 folds fijos generados una sola vez con `StratifiedGroupKFold`, agrupados por `RescuerID` y estratificados por el target (semilla 42). Todos los modelos del equipo usan los mismos folds.
- **Enfoque de regresión:** el modelo predice un valor continuo. Después se buscan los **4 umbrales** que convierten esa predicción en clases 0–4 maximizando el QWK sobre las predicciones *out-of-fold* (OOF), con Nelder-Mead desde [0.5, 1.5, 2.5, 3.5].
- **Métrica:** QWK, la oficial de la competencia. Penaliza más los errores lejanos (predecir 4 cuando era 0) que los cercanos. Como complemento se reporta el **RMSE OOF**, que no depende de los umbrales.
- **Predicción de test:** promedio de los 5 modelos (uno por fold), con los umbrales ajustados en el OOF.

# 4. Qué cambia entre la v1 y la v2, y por qué

**Tabla 1: diferencias entre las dos versiones.**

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

La carga de datos, los folds, la optimización de umbrales y el formato de salida son idénticos, así que los resultados se pueden comparar directamente.

# 5. Resultados

## 5.1 Comparación general

**Tabla 2: métricas de las dos versiones y de los baselines del equipo.**

| Modelo | QWK OOF | RMSE OOF | QWK Kaggle (Private) |
|---|---|---|---|
| Baseline: Random Forest | 0.4208 | 1.0601 | — |
| Baseline: Regresión Logística | 0.4248 | — | — |
| **LightGBM v1** | 0.4435 | 1.0441 | **0.42647** |
| **LightGBM v2** | **0.4490** | **1.0415** | 0.41232 |

*QWK y RMSE OOF de los baselines tomados de la tabla de resultados del README del equipo. Los baselines no se subieron a Kaggle.*

Las dos versiones superan claramente a los baselines en QWK OOF, por unos 0.02–0.03. Entre ellas, la v2 gana en validación cruzada y pierde en Kaggle (Figura 1).

![Figura 1](figuras/fig1_oof_vs_kaggle.png)

*Figura 1: QWK de cada versión en validación cruzada y en el test de Kaggle. Las líneas se cruzan: la v2 queda arriba en el OOF y abajo en Kaggle. Las barras verticales marcan el rango de ±1 desvío que se esperaría solo por azar; las dos versiones se superponen.*

## 5.2 Validación cruzada: la v2 mejora, pero poco

La v2 mejora el QWK en 4 de los 5 folds (Figura 2) y baja el RMSE OOF de 1.0441 a 1.0415. Que el RMSE también mejore indica que la ganancia no depende solo de los umbrales.

![Figura 2](figuras/fig2_qwk_por_fold.png)

*Figura 2: QWK por fold de cada versión (valores impresos por los notebooks en Kaggle). La v2 queda arriba en los folds 0, 2 y 4, prácticamente empatada en el 1 y abajo en el 3.*

La mejora es chica en relación con el ruido. Para estimarlo se hizo un *bootstrap* sobre las predicciones OOF: se remuestrearon rescatistas completos hasta juntar ~4.000 mascotas (el tamaño del test) y se recalculó el QWK de las dos versiones 1.000 veces. Resultados:

- La diferencia v2 − v1 promedia **+0.0054**, con un intervalo del 95 % de **[−0.0062, +0.0165]**, que incluye el cero.
- La v2 queda por encima de la v1 en el **83 %** de las réplicas.

Es decir, la v2 *probablemente* es algo mejor en validación cruzada, pero la evidencia no alcanza para afirmarlo con seguridad.

## 5.3 Kaggle: la v2 cae, y la causa principal son los umbrales

En el test de Kaggle la v1 obtuvo 0.42647 y la v2 0.41232: una diferencia de −0.014. Tres observaciones ayudan a interpretarla.

**a) Los dos modelos predicen casi lo mismo.** La correlación entre las predicciones continuas de la v1 y la v2 es de **0.981** en el OOF y **0.991** en test. Sin embargo, las dos submissions asignan la misma clase solo en el **85 %** de las mascotas. Si a las predicciones de la v2 se les aplican los umbrales de la v1, la coincidencia sube al **90 %**. Buena parte de la diferencia entre submissions la generan los umbrales, no el modelo.

**b) Los umbrales de la v2 reparten mal las clases en test.** El corte entre la clase 1 y la 2 quedó en 2.171 en la v2 y en 2.074 en la v1. Esa diferencia de 0.1 cambia mucho el reparto (Figura 3): la v2 asigna la clase 1 al **27,6 %** de test, cuando en train es el 20,6 %, y la clase 2 solo al **20,4 %**, cuando en train es el 26,9 %. La v1 queda mucho más cerca de la distribución real (21,4 % y 28,3 %).

![Figura 3](figuras/fig3_distribucion_test.png)

*Figura 3: proporción de cada clase en train (real) y en las submissions de test. La v2 (naranja) sobrerrepresenta la clase 1 y subrepresenta la 2; la v1 (azul) sigue de cerca a train. Ninguna de las dos predice la clase 0.*

El mismo efecto se ve en el OOF (Figura 4): la v2 manda a la clase 1 al 35 % de las mascotas que en realidad son clase 2, contra el 28 % de la v1.

![Figura 4](figuras/fig4_confusion.png)

*Figura 4: matrices de confusión OOF, en porcentaje de cada clase real. La v2 acierta más en los extremos (clase 1: 50 % contra 42 %; clase 4: 52 % contra 49 %) a costa de la clase 2 (26 % contra 34 %). En las dos, la columna de la clase 0 está vacía.*

**c) La diferencia está dentro del ruido del test.** El *bootstrap* de la sección 5.2 estima que, en un test de ~4.000 mascotas, el QWK de un mismo modelo varía con un desvío de **±0.018** solo por qué mascotas tocan. La caída de 0.014 de la v2 es menor que ese desvío. Con una única submission por versión no se puede afirmar que la v2 generalice peor.

## 5.4 Otros hallazgos

- **Hipótesis descartada.** Se esperaba que las predicciones de test, al ser un promedio de 5 modelos, estuvieran más concentradas que las OOF, y que eso desajustara los umbrales. Los datos no lo confirman: el desvío de las predicciones es prácticamente igual en OOF y en test (v1: 0.533 y 0.540; v2: 0.525 y 0.539).
- **Optimismo del QWK OOF.** Ajustar los umbrales sobre el mismo OOF que se evalúa infla el resultado. Si los umbrales se ajustan en el 80 % de las mascotas y se evalúan en el 20 % restante (agrupando por rescatista), el QWK baja a 0.4394 en la v1 y a 0.4439 en la v2: un optimismo de ~0.004–0.005. *Esta estimación usa una partición agrupada reconstruida localmente, que no coincide exactamente con los folds del equipo.*
- **Los umbrales importan muchísimo.** Con cortes fijos en 0.5 / 1.5 / 2.5 / 3.5, el QWK OOF cae a 0.331 en las dos versiones. Con umbrales por distribución (que reproducen la proporción de clases de train) da 0.4424 en la v1 y 0.4479 en la v2, casi igual que con los optimizados.
- **Selección de features.** La v2 usó entre 203 y 207 features por fold. 66 no se eligieron en ningún fold, entre ellas casi todas las palabras clave de la descripción (`desc_kw_*`), los indicadores `has_*` (foto, video, sentiment, metadata) y las etiquetas de perro y gato de Google Vision.
- **Importancia de las features.** En las dos versiones la feature más importante es `age_pct_in_breed` (la edad relativa a otras mascotas de la misma raza), seguida de `img_emb_4`, un componente del embedding de la foto. En la v1, `Breed1` como categórica era la 3ª; en la v2, convertida a numérica, sale del top 30, y su lugar lo toman agregados por raza (`breed_combo_freq`, `breed1_fee_mean`). Casi la mitad del top 30 de las dos versiones son features del `01` (procesamiento de imágenes y texto).

# 6. Discusión y limitaciones

- **Una sola submission por versión.** El score de Kaggle es una única medición sobre ~4.000 mascotas, con un ruido de ±0.018. Comparar versiones con una sola submission cada una es poco confiable para diferencias de este tamaño.
- **Varios cambios a la vez.** La v2 cambia cinco cosas juntas. No se puede atribuir la mejora en OOF ni la caída en Kaggle a ninguna en particular. El notebook tiene flags para apagarlas de a una, pero esas corridas no se hicieron.
- **Optimismo de la validación.** Los umbrales y el early stopping se ajustan sobre los mismos folds que se evalúan. Esto infla el QWK OOF de forma parecida en todos los modelos del equipo, así que la comparación entre modelos sigue siendo válida, pero el valor absoluto es optimista.
- **La clase 0 nunca se predice.** Con los umbrales optimizados, ninguna versión asigna la clase 0 (2,7 % de los casos). Para el QWK el costo es bajo, porque confundir 0 con 1 penaliza poco, pero el modelo no sirve para identificar las adopciones del mismo día.
- **Fuga de información.** Ninguna feature usa el target fuera de los folds, la selección de features se hace dentro de cada fold y los folds agrupan por rescatista. No se detectaron fugas.

# 7. Conclusiones y trabajo futuro

**Conclusiones**

1. **Los cambios de la v2 dan, como mucho, una mejora chica.** En validación cruzada la v2 es algo mejor en QWK (+0.0055) y en RMSE (−0.0026), y gana en 4 de 5 folds, pero el intervalo de confianza de la diferencia incluye el cero.
2. **La peor nota de la v2 en Kaggle se explica más por los umbrales que por el modelo.** Las predicciones continuas de las dos versiones son casi idénticas (correlación 0.99). Lo que cambia es el corte entre las clases 1 y 2, que en la v2 manda demasiadas mascotas a la clase 1.
3. **El paso de predicción continua a clase es la parte más frágil.** Un corrimiento de 0.1 en un umbral mueve entre 6 y 8 puntos porcentuales de mascotas entre dos clases, y eso pesa en el QWK tanto como el modelo en sí.
4. **Con la evidencia actual, ninguna versión es claramente mejor.** La diferencia en Kaggle (−0.014) es menor que el ruido esperable del test (±0.018).

**Implicancias para el ensamble.** El notebook de ensamble combina las **predicciones continuas** de los modelos y **vuelve a ajustar los umbrales** sobre la combinación. Por eso el problema de umbrales de la v2 no se traslada al ensamble. Para elegir qué versión aportar, lo más pertinente es el RMSE y el QWK OOF de la predicción continua, donde la v2 es levemente mejor. Hay que agregar como input **una sola** de las dos versiones, porque las dos guardan sus archivos con el mismo nombre (`oof_lgbm.csv`, `test_lgbm.csv`).

**Próximos pasos sugeridos**

1. Subir a Kaggle el `submission_dist.csv` de la v2 (umbrales por distribución). Si se acerca o supera a la v1, confirma que la caída era de umbrales y no del modelo.
2. Hacer que los umbrales sean más estables: por ejemplo, promediar los umbrales obtenidos en varios *bootstraps* del OOF, o ajustarlos con varios puntos de partida, en lugar de una sola corrida de Nelder-Mead.
3. Correr la ablación de la v2 con los flags (`SEEDS`, `HIGH_CARD_AS_NUM`, `SELECT_FEATURES`) para saber qué cambio aporta y cuál no.
4. Para comparar versiones en el futuro, priorizar el RMSE y el QWK OOF por fold, y tomar el score de Kaggle como un control con su margen de ruido, no como criterio único.

# Anexo: reproducibilidad

- **Notebooks:** `03_lgbm.ipynb` (v1) y `03_lgbm_v2.ipynb` (v2), en el repositorio del equipo `KLeichen/PetFinder`, con sus salidas. En Kaggle: `03_lightgbm` y `03_v2_lightgbm`.
- **Input:** salida del notebook `kevinleichen/01-pre-procesamiento` (`train_features_v1.parquet`, `test_features_v1.parquet`, `feature_list_v1.json`).
- **Entorno:** Kaggle, CPU, LightGBM (regresión, `learning_rate` 0.01, hasta 5.000 árboles con early stopping de 200 rondas sobre el fold de validación).
- **Semillas:** 42 en la v1; 42, 7, 123, 2024 y 31337 en la v2.
- **Scores de Kaggle:** *Late Submission* del `submission.csv` de cada notebook (9 de diciembre de 2026). La competencia está cerrada y solo devuelve el Private Score.
- **Análisis adicionales de este informe** (correlaciones, distribución de clases, *bootstrap*, umbrales alternativos): calculados sobre `oof_lgbm.csv`, `test_lgbm.csv` y `submission.csv` de cada versión, con las etiquetas de `train.csv` de la competencia. El *bootstrap* usa 1.000 réplicas, remuestreando rescatistas completos hasta ~3.972 mascotas.
