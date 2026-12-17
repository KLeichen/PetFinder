# PetFinder.my Adoption Prediction — Trabajo final en equipo

Competencia: [PetFinder.my Adoption Prediction](https://www.kaggle.com/c/petfinder-adoption-prediction) (Kaggle)

- **Target:** `AdoptionSpeed` (0 = mismo día · 1 = 1–7 días · 2 = 8–30 días · 3 = 31–90 días · 4 = no adoptado a los 100 días)
- **Métrica:** Quadratic Weighted Kappa (QWK)
- **Equipo:** 4 personas, un modelo cada una, y al final un ensamble.
- **Informe:** [reports/informe_modelos/informe.md](reports/informe_modelos/informe.md) · **Oral:** qué presenta cada integrante en [reports/oral/division_oral.md](reports/oral/division_oral.md)

---

## Links a los notebooks

Versión oficial de cada notebook, en orden de ejecución. La copia de GitHub incluye las salidas de la corrida.

| Notebook | GitHub | Kaggle |
|---|---|---|
| 00 · Preprocesamiento base | [00_preprocesamiento.ipynb](00_preprocesamiento.ipynb) | [candelariaperles/00-pre-procesamiento](https://www.kaggle.com/code/candelariaperles/00-pre-procesamiento) |
| 01 · Preprocesamiento avanzado | [01_preprocesamiento.ipynb](01_preprocesamiento.ipynb) | [kevinleichen/01-pre-procesamiento](https://www.kaggle.com/code/kevinleichen/01-pre-procesamiento) |
| 02 · Random Forest (baseline) | [02_rf.ipynb](02_rf.ipynb) | [kevinleichen/02-randomforest](https://www.kaggle.com/code/kevinleichen/02-randomforest) |
| 02 · Regresión logística (baseline) | [02_logreg.ipynb](02_logreg.ipynb) | [santiagociordia/02-logreg](https://www.kaggle.com/code/santiagociordia/02-logreg) |
| 03 · LightGBM v1 | [03_lgbm.ipynb](03_lgbm.ipynb) | [marapaandreuccetti/03-lightgbm](https://www.kaggle.com/code/marapaandreuccetti/03-lightgbm) |
| 03 · CatBoost v1 | [03_catboost.ipynb](03_catboost.ipynb) | [candelariaperles/03-catboost](https://www.kaggle.com/code/candelariaperles/03-catboost) |
| 03 · XGBoost v2 | [03_xgb_tuning.ipynb](03_xgb_tuning.ipynb) | [marapaandreuccetti/xgboost-ajuste-de-hiperpar-metros](https://www.kaggle.com/code/marapaandreuccetti/xgboost-ajuste-de-hiperpar-metros) |
| 03 · Red neuronal v3 | [03_nn_v3.ipynb](03_nn_v3.ipynb) | [candelariaperles/red-neuronal-v3](https://www.kaggle.com/code/candelariaperles/red-neuronal-v3) |
| 04 · Ensamble final | [04_ensamble.ipynb](04_ensamble.ipynb) | [kevinleichen/04-ensamble](https://www.kaggle.com/code/kevinleichen/04-ensamble) |

Versiones anteriores o descartadas: [03_xgb.ipynb](03_xgb.ipynb) (XGBoost v1), [03_catboost_v2.ipynb](03_catboost_v2.ipynb), [03_nn.ipynb](03_nn.ipynb) (red v1) y [03_nn_v2.ipynb](03_nn_v2.ipynb).

---

## Fases del trabajo

| Fase | Notebooks | Qué se hace | Modelos | Para qué sirve |
|---|---|---|---|---|
| **Preprocesamiento** | `00`, `01` | Dos notebooks comunes: 00 (features base + folds) y 01 (features avanzadas) | — | Que todos trabajen sobre los mismos datos y los mismos folds |
| **Baselines** | `02_*` | Modelos simples | Random Forest (`rf`) y Regresión Logística (`logreg`) | Tener un piso de QWK: cualquier modelo final tiene que superarlo |
| **Modelos finales** | `03_*` | Un modelo por persona | LightGBM, CatBoost, XGBoost, Red neuronal | Buscar el mejor score |
| **Ensamble** | `04_ensamble` | Combinar los 4 modelos finales | — | La submission final |

**No arrancar los modelos finales (03) hasta que los dos baselines (02) tengan su QWK anotado en la tabla.**

---

## Estructura del proyecto

| Notebook | Dueño | Qué hace | Genera |
|---|---|---|---|
| `00_preprocesamiento.ipynb` | 1 persona | Limpieza, features base (tabulares, texto, sentiment, metadata de imágenes) y folds | `train_features.parquet`, `test_features.parquet`, `feature_list.json`, `feature_dictionary.md`, `utils.py` |
| `01_preprocesamiento.ipynb` | 1 persona | Lee el 00 y suma calidad de imagen, embeddings de imagen y texto, duplicados y features relativas | `train_features_v1.parquet`, `test_features_v1.parquet`, `feature_list_v1.json`, `feature_dictionary_v1.md`, `utils.py`, `emb_img.npz`, `emb_txt.npz` |
| `02_rf.ipynb` (copia de `xx_modelo_PLANTILLA`) | Kevin | Baseline 1: Random Forest | `oof_rf.csv`, `test_rf.csv` |
| `02_logreg.ipynb` (copia de `xx_modelo_PLANTILLA`) | Santi | Baseline 2: Regresión Logística | `oof_logreg.csv`, `test_logreg.csv` |
| `03_lgbm.ipynb` (copia de `xx_modelo_PLANTILLA`) | Pia | Modelo 1: LightGBM | `oof_lgbm.csv`, `test_lgbm.csv` |
| `03_catboost.ipynb` (copia de `xx_modelo_PLANTILLA`) | Candelaria | Modelo 2: CatBoost | `oof_catboost.csv`, `test_catboost.csv` |
| `03_xgb.ipynb` (copia de `xx_modelo_PLANTILLA`) | Pia | Modelo 3: XGBoost | `oof_xgb.csv`, `test_xgb.csv` |
| `03_nn.ipynb` (copia de `xx_modelo_PLANTILLA`) | Candelaria | Modelo 4: Red neuronal | `oof_nn.csv`, `test_nn.csv` |
| `04_ensamble.ipynb` (copia de `xx_ensamble`) | Kevin | Combina una versión por modelo final (LightGBM v1, CatBoost v1, XGBoost v2, red v3) | `submission.csv` (+ `submission_opt/dist/mix.csv` de referencia) |

### Plantillas (`xx_`): no se tocan

| Plantilla | Se copia como |
|---|---|
| `xx_modelo_PLANTILLA.ipynb` | Una copia por modelo: baselines `02_rf`, `02_logreg`; modelos finales `03_lgbm`, `03_catboost`, `03_xgb`, `03_nn` |
| `xx_ensamble.ipynb` | `04_ensamble.ipynb` |

- Los archivos `xx_` son **esquemas**: **no se editan** ni en Kaggle ni en el repo. Garantizan que todos los modelos carguen los datos, validen y guarden igual, así se pueden comparar y ensamblar.
- Cada modelo se trabaja **por separado, en su propia copia**: misma estructura que la plantilla, más los cambios propios en las secciones marcadas con ✏️ (features propias, hiperparámetros, el modelo en sí).
- Las secciones marcadas "no tocar" (carga, validación cruzada, umbrales, guardado) quedan igual que en la plantilla en todas las copias.
- Si hace falta cambiar algo para todos (por ejemplo, cómo se carga el input), se acuerda con el equipo, se cambia la plantilla `xx_` y cada uno actualiza su copia.

Los baselines (02), los modelos finales (03) y el ensamble (04) **solo necesitan el output del 01**: el 01 ya trae todas las features del 00 más las nuevas, la columna `fold` y `utils.py`.

> 📌 **Input oficial para todos los 02, 03 y 04:** [kevinleichen/01-pre-procesamiento](https://www.kaggle.com/code/kevinleichen/01-pre-procesamiento) en Kaggle. Usen siempre este notebook como input (*Add Input → Notebook Output*), no una copia propia del 01, así todos entrenan con los mismos datos y los mismos folds.

```
competencia ──► 00 Preproc. base ──► 01 Preproc. avanzado ─┬─► 02 Random Forest ──┐
     │                                   ▲                 ├─► 02 Reg. Logística ─┴─► referencia (NO entran al ensamble)
     └── imágenes + Description ─────────┘                 ├─► 03 LightGBM ──┐
                                                           ├─► 03 CatBoost ──┤
                                                           ├─► 03 XGBoost  ──┼──► 04 Ensamble ──► submission.csv
                                                           └─► 03 Red neur. ─┘
```

**Chequeo rápido del 01** (LightGBM, mismos folds): QWK OOF 0.4296 solo con features del 00 → **0.4394** con las del 01 (RMSE 1.0527 → 1.0476).

**Regla de oro: cada notebook tiene UN solo editor.** Kaggle no combina cambios: si dos personas editan el mismo notebook, el último que guarda pisa al otro. Los demás pueden tener acceso, pero para mirar.

---

## Paso a paso

### 1. Preprocesamiento (00 y luego 01)

**00 · Preprocesamiento base**
1. En Kaggle: **Code → New Notebook → File → Import Notebook** y subir `00_preprocesamiento.ipynb`.
2. **Add Input → Competitions → PetFinder.my Adoption Prediction.** Alcanza con CPU.
3. **Save Version → Save & Run All.**

**01 · Preprocesamiento avanzado**
1. **Import Notebook** → subir `01_preprocesamiento.ipynb`.
2. **Add Input** → la **competencia** (lee las imágenes y `Description`) y el **output del 00** (*Notebook Output*).
3. **Settings → Accelerator: GPU** e **Internet: On** (baja EfficientNet-B0 y MiniLM). Sin eso, los embeddings se saltean con un aviso y el resto corre igual. Los bloques pesados se prenden o apagan con los flags `RUN_*` del setup.
4. **Save Version → Save & Run All** (unos 15–30 min con GPU).
5. **Share** → agregar a los otros 3 con permiso **Can view**: todos los 02, 03 y el 04 usan este output.

### 2. Baselines: Random Forest y Regresión Logística
Se hacen con la **misma plantilla** que los modelos finales, así el QWK se mide igual y se puede comparar.

1. **Import Notebook** → subir `xx_modelo_PLANTILLA.ipynb` y guardar la copia como `02_rf` (y otra copia aparte como `02_logreg`).
2. **Add Input → Notebook Output** → elegir [kevinleichen/01-pre-procesamiento](https://www.kaggle.com/code/kevinleichen/01-pre-procesamiento).
3. En la sección 1 poner `MODELO = 'rf'` o `MODELO = 'logreg'`. No hace falta tocar nada más.
4. **Save & Run All** y anotar el QWK OOF en la tabla.

Cómo están armados:
- **Features:** por defecto se usan todas las de `feature_list_v1.json` (00 + 01). Para comparar, se pueden usar solo `meta['base_features']` (las del 00).
- **Random Forest:** `RandomForestRegressor` (500 árboles); las categóricas entran como códigos numéricos.
- **Regresión Logística:** clasificación multinomial con one-hot de categóricas y numéricas estandarizadas. Para que sea comparable con el resto, devuelve el **valor esperado** de la clase (Σ pₖ·k) y después se le aplican los mismos umbrales optimizados.

Los baselines se guardan como `oof_rf.csv` / `oof_logreg.csv`. El ensamble los muestra como referencia pero **no los mezcla** con los modelos finales.

### 3. Modelos finales (cada uno el suyo)
1. **Import Notebook** → subir `xx_modelo_PLANTILLA.ipynb` y guardar la copia como `03_<modelo>` (por ejemplo `03_lgbm`). Cada persona trabaja solo en su copia.
2. **Add Input → Notebook Output** → elegir [kevinleichen/01-pre-procesamiento](https://www.kaggle.com/code/kevinleichen/01-pre-procesamiento).
3. En la sección 1 cambiar `MODELO = '...'` por `'lgbm'`, `'catboost'`, `'xgb'` o `'nn'`.
4. Tocar **solo las secciones marcadas con ✏️**:
   - **Sección 3:** features propias de tu modelo (aplicarlas igual a train y test).
   - **Sección 4:** la función `train_fold` (hiperparámetros o tu propio modelo).
5. **Save & Run All.** Al final se imprime `>>> QWK OOF [modelo] = ...`; anotarlo en la tabla del equipo.
6. **Share** → dar acceso de vista a los demás (lo necesita quien arme el ensamble).

> La red neuronal no está implementada en la plantilla: la persona D tiene que completar la rama `else` de `train_fold`, que debe devolver predicciones **continuas** para valid y test. Si quiere usar los embeddings completos (sin PCA), están en `emb_img.npz` y `emb_txt.npz` del output del 01, alineados por `PetID`.

### 4. Ensamble (al final)
1. **Import Notebook** → subir `xx_ensamble.ipynb` y guardar la copia como `04_ensamble`.
2. **Add Input → Notebook Output** → agregar [kevinleichen/01-pre-procesamiento](https://www.kaggle.com/code/kevinleichen/01-pre-procesamiento), los **cuatro modelos finales** y (opcional) los **dos baselines**.
3. Correr. El notebook muestra:
   - el QWK de cada modelo, con los baselines marcados como `(baseline)` para comparar,
   - la correlación entre modelos (más baja = el ensamble suma más),
   - el QWK del ensamble.
4. Ajustar los `pesos` si hace falta y **Submit** del `submission.csv` (*Late Submission*).

---

## Reglas comunes (ya están en la plantilla `xx_modelo_PLANTILLA`, no cambiarlas en las copias)

- **Mismos folds para todos:** la columna `fold` se genera **una sola vez en el 00** con `StratifiedGroupKFold(5)` agrupando por `RescuerID` y estratificando por `AdoptionSpeed` (semilla 42). El 01 la conserva sin cambios y todas las copias de la plantilla la usan tal cual. Se agrupa por rescatista para que un mismo rescatista no quede en train y valid a la vez (eso inflaría el score), y se estratifica porque la clase 0 es muy chica.
- **Misma semilla:** `SEED = 42`.
- **Regresión, no clasificación:** cada modelo predice un valor continuo; después se buscan los **umbrales** que maximizan el QWK para convertirlo a clases 0–4.
- **Formato de salida:** `oof_<modelo>.csv` y `test_<modelo>.csv`, con las columnas `PetID, pred`. El ensamble los encuentra por nombre: no cambiar el formato.

---

## Cómo trabajar sin pisarse

- **Versiones con mensaje claro:** *Save Version* → por ejemplo `v3: agrego TF-IDF de Description`.
- **Si cambia el 00 o el 01** (nueva feature común), avisar al grupo. Si cambia el 00, hay que volver a correr el 01; en los dos casos, cada uno tiene que volver a correr su 02 o 03 para tomar la versión nueva del input.
- **Features que sirven solo a un modelo** van en la sección 3 de la copia de ese modelo (`02_<modelo>.ipynb` o `03_<modelo>.ipynb`), no en el 01 ni en la plantilla.
- **GitHub:** el código vive en Kaggle. Cuando una versión funcione, descargarla (*File → Download Notebook*) y subirla acá con su nombre (`02_<modelo>.ipynb`, `03_<modelo>.ipynb` o `04_ensamble.ipynb`) y un commit que diga qué cambió. Cada uno toca solo su copia y nadie toca los `xx_`, así no hay conflictos de merge.

### Tabla de resultados

| Fecha | Persona | Fase | Modelo | Versión | Cambio | QWK OOF | LB |
|---|---|---|---|---|---|---|---|
| 2026-12-09 | Kevin | Baseline | Random Forest | v1 | todas (00 + 01) + TE, 600 árboles, leaf=8, max_features=0.33 | 0.4208 | 0.39375 |
| 2026-12-09 | Santi | Baseline | Regresión Logística | v1 | — | 0.4248 | 0.39848 |
| 2026-12-09 | Pia | Final | LightGBM | v1 | Regresión, hiperparámetros de la plantilla, sin features propias (QWK por fold 0.408–0.483) | 0.4435 | 0.42647 |
| 2026-12-09 | Candelaria | Final | CatBoost | v1 | Regresión RMSE, CPU, lr 0.03, depth 6, sin features propias (QWK por fold 0.416–0.489) | 0.4468 | 0.41816 |
| 2026-12-09 | Pia | Final | XGBoost | v1 | Regresión, hiperparámetros de la plantilla (depth 7, lr 0.01), sin features propias; RMSE 1.0482 (QWK por fold 0.402–0.460) | 0.4343 | 0.41258 |
| 2026-12-15 | Pia | Final | XGBoost | v2 | Issue #1 (`03_xgb_tuning`). Búsqueda por pasos sobre la v1, adoptando cada cambio solo si baja el RMSE OOF: `max_depth` 4–6 no mejora (queda 7); se adoptan `min_child_weight` 10, `reg_lambda` 5 y `colsample_bytree` 0.4 (el cambio que más ayuda), y se promedian 3 semillas. RMSE OOF 1.0442 (v1: 1.0482), mejora el QWK en 4 de 5 folds (QWK por fold 0.416–0.469). Reemplaza a la v1 como versión de XGBoost | 0.4410 | 0.41813 |
| 2026-12-09 | Candelaria | Final | Red neuronal | v1 | MLP en PyTorch (512-256-64, dropout 0.3), embeddings para categóricas, QuantileTransformer en numéricas, 3 semillas, CPU; RMSE 1.0457 (QWK por fold 0.408–0.476). Sobreajusta rápido: mejor época entre la 1 y la 4 | 0.4438 | 0.40973 |
| 2026-12-15 | Candelaria | Final | Red neuronal | v3 | Issue #2. Parte de la v2 (red 256-128, dropout 0.5, lr 3e-4, weight decay 1e-2, lotes de 512, paciencia 12; ya no sobreajusta: mejor época 8–29) y promedia 8 semillas por fold en vez de 3; GPU. RMSE OOF 1.0437 (v1: 1.0457), mejora el RMSE en 4 de 5 folds; QWK por fold 0.414–0.478. Reemplaza a la v1 como versión de la red | 0.4432 | 0.40993 |
| 2026-12-11 | Kevin | Ensamble | LightGBM v1 + CatBoost v1 + XGBoost v1 | v1 | Pesos que minimizan el RMSE OOF (CatBoost 0.521, LightGBM 0.316, XGBoost 0.163), umbrales promediados en 30 bootstraps por rescatista; RMSE OOF 1.0406 (promedio simple 1.0411). Sin la red neuronal (faltaban sus archivos). QWK OOF con pesos y umbrales validados por fold: 0.4487 (0.4501 ajustando sobre todo el OOF). LB de la versión 4 en Kaggle (sin Internet), con umbrales optimizados; `submission_dist.csv` no se pudo enviar porque la competencia solo acepta archivos llamados `submission.csv` | 0.4487 | 0.42654 |
| 2026-12-15 | Kevin | Ensamble | LightGBM v1 + CatBoost v1 + XGBoost v2 + Red neuronal v3 | v3 | Ensamble final: una versión por modelo, la oficial de cada uno, todas desde los kernels originales (XGBoost v2 = `03_xgb_tuning`, red v3 = `03_nn_v3`). Pesos que minimizan el RMSE OOF: red v3 0.408, CatBoost 0.231, XGBoost v2 0.187, LightGBM 0.174. RMSE OOF 1.0372 (promedio simple 1.0378). Tres criterios de umbrales, QWK validado por fold → LB: opt 0.4520 → 0.42836 · **dist 0.4500 → 0.43501** · mix 0.4512 → 0.43041. Queda `dist` por defecto (versiones 11 y 12 en Kaggle). Reemplaza a una v2 intermedia del mismo día (LB 0.43393) que también usaba LightGBM v2 y la red v1 y v2, descartadas al quedar una sola versión por modelo (issue #5) | 0.4500 | **0.43501** |

#### Detalle: Random Forest (`02_rf`, v1)

RMSE OOF 1.0601 · QWK por fold 0.4212 ± 0.0277 (de 0.3849 a 0.4597) · 283 features.

Ablación (mismo RF, mismos folds):

| Features | Target encoding | Nº features | RMSE OOF | QWK OOF |
|---|---|---|---|---|
| 00 | no | 171 | 1.0676 | 0.4069 |
| 00 + 01 | no | 283 | 1.0601 | 0.4213 |
| 00 + 01 | sí (versión anotada) | 283 | 1.0601 | 0.4208 |

- Las features del 01 suman **+0.014 de QWK** y se llevan el 52% de la importancia total del RF.
- El target encoding de raza, estado y colores **no aporta** (0.4213 sin vs. 0.4208 con): el RF ya aprovecha los frequency encodings y agregados por raza del 00.
- Los umbrales optimizados quedaron muy juntos (0.33 / 2.21 / 2.50 / 2.86): el RF predice valores comprimidos hacia el centro, típico de un promedio de árboles.

---

## Chequeo rápido de inputs

Si un notebook falla al arrancar, pegar esto en una celda para ver qué está montado:

```python
import os
for d in sorted(os.listdir('/kaggle/input')):
    print(d, '->', os.listdir(f'/kaggle/input/{d}')[:10])
```

Errores típicos:
- `No encuentro train_features_v1.parquet` (en un 02, un 03 o el 04) → falta agregar el output del notebook 01 como input.
- `No se encontraron las salidas de 00` (en el 01) → falta agregar el output del notebook 00 como input.
- `No encontré los datos de la competencia` (en el 01) o `Agregá los datos: ... → Competitions → 'PetFinder.my Adoption Prediction'` (en el 00) → falta agregar la competencia como input, o no aceptaste las reglas de la competencia (*Join Competition* / *Late Submission*). Los dos notebooks imprimen qué hay montado en `/kaggle/input` para diagnosticar.
