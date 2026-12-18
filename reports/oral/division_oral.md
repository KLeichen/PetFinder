# División del oral

**Equipo:** Santi, Kevin, Pia y Cande. **Última actualización:** 15 de diciembre de 2026.

Este documento dice **qué presenta cada integrante en el oral**, para que cada uno (y su agente) sepa qué le toca explicar y de dónde sacar el material. La regla es que **cada uno explica lo que hizo** y que el tiempo quede **repartido en partes iguales**.

> **Estado: presentación armada y slides asignadas.** La presentación está en [`presentacion/`](presentacion/) (abrir `todas_las_slides.html` en el navegador para verlas todas seguidas). Cada slide tiene notas para el orador con lo que hay que decir. Usa los números del **ensamble final** (LB **0.43501**).

## Cómo se repartió

Cada uno presenta los notebooks de los que es dueño (ver la tabla "Estructura del proyecto" del [README](../../README.md)):

| Integrante | Lo que hizo |
|---|---|
| **Santi** | Baseline de regresión logística (`02_logreg`) |
| **Kevin** | Preprocesamiento avanzado (`01`), baseline Random Forest (`02_rf`) y ensamble (`04_ensamble`) |
| **Pia** | LightGBM (`03_lgbm`) y XGBoost (`03_xgb`, `03_xgb_tuning`) |
| **Cande** | CatBoost (`03_catboost`, `03_catboost_v2`), red neuronal (`03_nn`, `03_nn_v2`, `03_nn_v3`) y la primera versión del `00` |

Santi tiene menos modelos propios, así que además presenta el **marco común** (problema, métrica, validación y enfoque), que es de todo el equipo, y abre la presentación. Las dos slides de cierre se reparten según de dónde sale cada idea: la **comparación y las limitaciones** salen del análisis de Pia (validación contra Kaggle y ruido del LB), y las **conclusiones** las presenta Cande, porque la principal (combinar suma, y lo que más suma es la red) sale de su modelo.

## Slides de cada uno

Sobre 20 minutos: **5 minutos por persona**. Si el oral dura otra cosa, se mantienen las mismas proporciones.

| # | Slide | Quién | Tiempo |
|---|---|---|---|
| 1 | Portada: ¿Cuánto tarda en adoptarse una mascota? | Santi | 5' en total (las slides 1 y 2 son de 15 segundos) |
| 2 | Recorrido | Santi | |
| 3 | El problema: predecir en cuánto tiempo se adopta | Santi | |
| 4 | Tres cosas que lo hacen difícil | Santi | |
| 5 | Un mismo marco para todos los modelos | Santi | |
| 6 | Regresión logística: el piso a superar | Santi | |
| 7 | 283 features que usa todo el equipo | Kevin | 2'30" |
| 8 | Las features que más pesan | Kevin | |
| 9 | Random Forest: las features del 01 suman | Kevin | |
| 10 | Gradient boosting: árboles en cadena | Pia | 3' |
| 11 | LightGBM: los árboles crecen por hojas | Pia | |
| 12 | LightGBM: el mejor modelo solo en Kaggle | Pia | |
| 13 | XGBoost: por niveles y con penalización | Pia | |
| 14 | XGBoost: ajustar parámetros sí sumó | Pia | |
| 15 | CatBoost: el mejor QWK de un modelo solo | Cande | 4' |
| 16 | Red neuronal: el único modelo sin árboles | Cande | |
| 17 | De sobreajustar a una red estable | Cande | |
| 18 | Combinar modelos que se equivocan distinto | Kevin | 2'30" |
| 19 | La mejor submission del equipo | Kevin | |
| 20 | Todos los modelos: validación contra Kaggle | Pia | 2' |
| 21 | Lo que estos números no dicen (limitaciones) | Pia | |
| 22 | Qué nos llevamos (conclusiones) | Cande | 1' |
| 23 | ¡Gracias! (y preguntas) | Todos | |

**Clics:** las slides 5 (aparecen los umbrales), 20 (aparece el ensamble) y 22 (una conclusión por clic) tienen pasos que se muestran con un clic. Está anotado en las notas de cada slide.

## Qué explica cada uno

Los números son los de la tabla de resultados del README y del [informe de modelos](../informe_modelos/informe.md). Si cambian, hay que actualizarlos acá y en las slides.

### Santi: el problema y cómo se evalúa (slides 1 a 6)

- **Slide 3, problema:** qué es PetFinder.my y qué se predice. `AdoptionSpeed` es una variable ordinal de 0 a 4: 0 = mismo día · 1 = 1–7 días · 2 = 8–30 días · 3 = 31–90 días · 4 = no adoptada a los 100 días. 14.993 mascotas en train y 3.972 en test. La clase 0 es solo el 2,7 %.
- **Slide 4, por qué es difícil:** la métrica es Quadratic Weighted Kappa (QWK), que castiga más los errores lejanos (errar por 4 clases pesa 16 veces más que por 1); la clase 0 casi no tiene ejemplos; y los rescatistas de test no están en train.
- **Slide 5, marco común:** 5 folds fijos agrupados por rescatista (`StratifiedGroupKFold`), iguales para todos los modelos. Cada modelo predice un número continuo y 4 umbrales lo pasan a clase (con un clic aparecen los cortes).
- **Slide 6, su modelo:** regresión logística, QWK OOF **0.4248** y LB **0.39848**. Es el piso que tiene que superar cualquier modelo final.
- **Material:** informe, secciones 1 a 3 y 9.

### Kevin: los datos (slides 7 a 9) y el ensamble (slides 18 y 19)

- **Slide 7, preprocesamiento:** dos notebooks encadenados. El `00` arma 171 features base y los folds (tabulares, agregados por rescatista y raza, texto, sentiment y metadata de Google Vision). El `01` parte de la salida del `00` y suma 112: calidad de imagen, embeddings de la foto y de la descripción, publicaciones casi duplicadas y features relativas. En total **283 features**, que usan todos los modelos. La primera versión del `00` la armó Cande y Kevin la editó; se cuenta acá para presentar el preprocesamiento de una sola vez.
- **Slide 8, las features que más pesan:** las 3 más importantes del `00` y del `01` según LightGBM, con la velocidad de adopción media de cada extremo. La primera por lejos es `age_pct_in_breed` (la edad comparada con su raza); la idea es que la edad importa, pero relativa a la raza.
- **Slide 9, su baseline:** Random Forest, QWK OOF **0.4208** y LB **0.39375**. La ablación muestra que las features del `01` suman **+0.014 de QWK**.
- **Slide 18, cómo combina:** una versión por modelo (LightGBM v1, CatBoost v1, XGBoost v2 y red v3), pesos que minimizan el RMSE OOF y umbrales calculados de nuevo sobre la combinación. La red se parece poco a los *boostings* (correlación 0.92–0.93, contra 0.95–0.98 entre *boostings*).
- **Slide 19, resultado:** **LB 0.43501**, la mejor submission del equipo, +0.0085 sobre el mejor modelo solo (LightGBM, 0.42647). RMSE OOF 1.0372 y QWK OOF 0.4530. Pesos: red v3 41 %, CatBoost 23 %, XGBoost v2 19 %, LightGBM 17 %. Si preguntan por los umbrales: se compararon tres criterios, empataron en validación y quedó el de distribución.
- **Material:** README (detalle del Random Forest), informe, secciones 2, 10 y 11, y `04_ensamble.ipynb`.

### Pia: los boostings (slides 10 a 14), la comparación y las limitaciones (slides 20 y 21)

- **Slide 10, gradient boosting:** muchos árboles chicos en cadena, cada uno corrige los residuos de los anteriores; los 6 pasos y la fórmula de la predicción.
- **Slide 11, LightGBM, cómo funciona:** crece los árboles por hojas (se limita con `num_leaves`) y los parámetros de la plantilla, sin búsqueda.
- **Slide 12, LightGBM, resultados:** QWK OOF 0.4435 y LB **0.42647**, el mejor LB individual del equipo; acierta más las puntas que el medio y nunca predice la clase 0.
- **Slide 13, XGBoost, cómo funciona:** crece por niveles (profundidad 7) y la penalización λ frena las hojas con pocas mascotas.
- **Slide 14, XGBoost, ajuste:** el ajuste de hiperparámetros (issue #1) bajó el RMSE OOF de 1.0482 a **1.0442**, subió el QWK OOF de 0.4343 a **0.4410** y el LB de 0.41258 a **0.41813**.
- **Slide 20, comparación:** cada modelo con su QWK de validación y su score en Kaggle. Todos pierden algo al pasar a Kaggle, y los modelos finales quedan en un rango chico. Con un clic aparece el ensamble final, arriba en las dos medidas.
- **Slide 21, limitaciones:** el ruido del LB (±0.018), el QWK OOF algo optimista (umbrales y *early stopping* se ajustan con los mismos folds) y la clase 0, que ningún modelo distingue.
- **Material:** informe, secciones 5, 8, 12 y 13, y `03_xgb_tuning.ipynb`.

### Cande: CatBoost y red neuronal (slides 15 a 17) y las conclusiones (slide 22)

- **Slide 15, CatBoost:** codifica las categóricas de forma nativa, sin fuga de información. Es el **mejor QWK OOF individual (0.4468)**, con LB **0.41816**. La v2, con la descripción como texto, no mejoró: el `01` ya resume la descripción. Se quedó la v1.
- **Slide 16, red neuronal:** perceptrón multicapa en PyTorch, el único modelo sin árboles. Categóricas por embeddings, numéricas con QuantileTransformer, dos capas ocultas (256 y 128).
- **Slide 17, versiones:** la v1 sobreajustaba (mejor época entre la 1 y la 4); la v2 regularizó; la v3 promedia 8 semillas y logra el mejor RMSE OOF de la red (**1.0437**), con QWK OOF 0.4432 y LB 0.40993. Es la que va al ensamble.
- **Slide 22, conclusiones:** (1) los umbrales son la parte más frágil; (2) el techo lo marcan las features, no el algoritmo; (3) combinar es lo que más suma, y lo que más aporta es el modelo más distinto, la red.
- **Material:** informe, secciones 6, 7 y 14, y `03_nn_v3.ipynb`.

## Pendiente

- [x] Kevin termina el ensamble final (issues #3 y #5) y se actualizan los números de su bloque.
- [x] Pia pasa el XGBoost ajustado al notebook oficial (issue #1) y se actualizan los números de su bloque.
- [x] Se arma la presentación y se asignan **slides específicas** a cada integrante.
- [ ] Cada uno repasa sus slides y sus notas, y avisa si quiere cambiar algo.
- [ ] Confirmar la duración del oral y ajustar los tiempos.
