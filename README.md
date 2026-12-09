# PetFinder.my Adoption Prediction — Trabajo final en equipo

Competencia: [PetFinder.my Adoption Prediction](https://www.kaggle.com/c/petfinder-adoption-prediction) (Kaggle)

- **Target:** `AdoptionSpeed` (0 = mismo día · 1 = 1–7 días · 2 = 8–30 días · 3 = 31–90 días · 4 = no adoptado a los 100 días)
- **Métrica:** Quadratic Weighted Kappa (QWK)
- **Equipo:** 4 personas, un modelo cada una, y al final un ensamble.

---

## Fases del trabajo

| Fase | Qué se hace | Modelos | Para qué sirve |
|---|---|---|---|
| **0 · Preprocesamiento** | Dos notebooks comunes: 00 (features base + folds) y 01 (features avanzadas) | — | Que todos trabajen sobre los mismos datos y los mismos folds |
| **1 · Baselines** | Modelos simples | Random Forest (`rf`) y Regresión Logística (`logreg`) | Tener un piso de QWK: cualquier modelo final tiene que superarlo |
| **2 · Modelos finales** | Un modelo por persona | LightGBM, CatBoost, XGBoost, Red neuronal | Buscar el mejor score |
| **3 · Ensamble** | Combinar los 4 modelos finales | — | La submission final |

**No arrancar la fase 2 hasta que los dos baselines tengan su QWK anotado en la tabla.**

---

## Estructura del proyecto

| Notebook | Dueño | Qué hace | Genera |
|---|---|---|---|
| `00_preprocesamiento.ipynb` | 1 persona | Limpieza, features base (tabulares, texto, sentiment, metadata de imágenes) y folds | `train_features.parquet`, `test_features.parquet`, `feature_list.json`, `feature_dictionary.md`, `utils.py` |
| `01_preprocesamiento.ipynb` | 1 persona | Lee el 00 y suma calidad de imagen, embeddings de imagen y texto, duplicados y features relativas | `train_features_v1.parquet`, `test_features_v1.parquet`, `feature_list_v1.json`, `feature_dictionary_v1.md`, `utils.py`, `emb_img.npz`, `emb_txt.npz` |
| `02_modelo_PLANTILLA.ipynb` → **Random Forest** | Baseline (a definir quién) | Baseline 1 | `oof_rf.csv`, `test_rf.csv` |
| `02_modelo_PLANTILLA.ipynb` → **Regresión Logística** | Baseline (a definir quién) | Baseline 2 | `oof_logreg.csv`, `test_logreg.csv` |
| `02_modelo_PLANTILLA.ipynb` → **LightGBM** | Persona A | Modelo 1 | `oof_lgbm.csv`, `test_lgbm.csv` |
| `02_modelo_PLANTILLA.ipynb` → **CatBoost** | Persona B | Modelo 2 | `oof_catboost.csv`, `test_catboost.csv` |
| `02_modelo_PLANTILLA.ipynb` → **XGBoost** | Persona C | Modelo 3 | `oof_xgb.csv`, `test_xgb.csv` |
| `02_modelo_PLANTILLA.ipynb` → **Red neuronal** | Persona D | Modelo 4 | `oof_nn.csv`, `test_nn.csv` |
| `03_ensamble.ipynb` | Cualquiera, al final | Combina los 4 modelos | `submission.csv` |

Los modelos (02) y el ensamble (03) **solo necesitan el output del 01**: el 01 ya trae todas las features del 00 más las nuevas, la columna `fold` y `utils.py`.

```
competencia ──► 00 Preproc. base ──► 01 Preproc. avanzado ─┬─► 02 Random Forest ──┐
     │                                   ▲                 ├─► 02 Reg. Logística ─┴─► referencia (NO entran al ensamble)
     └── imágenes + Description ─────────┘                 ├─► 02 LightGBM ──┐
                                                           ├─► 02 CatBoost ──┤
                                                           ├─► 02 XGBoost  ──┼──► 03 Ensamble ──► submission.csv
                                                           └─► 02 Red neur. ─┘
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
5. **Share** → agregar a los otros 3 con permiso **Can view**: todos los 02 y el 03 usan este output.

### 2. Baselines: Random Forest y Regresión Logística
Se hacen con la **misma plantilla** que los modelos finales, así el QWK se mide igual y se puede comparar.

1. **Import Notebook** → subir `02_modelo_PLANTILLA.ipynb`, renombrarlo `02 · Baseline RF` (y otra copia `02 · Baseline LogReg`).
2. **Add Input → Notebook Output** → elegir el notebook **01**.
3. En la sección 1 poner `MODELO = 'rf'` o `MODELO = 'logreg'`. No hace falta tocar nada más.
4. **Save & Run All** y anotar el QWK OOF en la tabla.

Cómo están armados:
- **Features:** por defecto se usan todas las de `feature_list_v1.json` (00 + 01). Para comparar, se pueden usar solo `meta['base_features']` (las del 00).
- **Random Forest:** `RandomForestRegressor` (500 árboles); las categóricas entran como códigos numéricos.
- **Regresión Logística:** clasificación multinomial con one-hot de categóricas y numéricas estandarizadas. Para que sea comparable con el resto, devuelve el **valor esperado** de la clase (Σ pₖ·k) y después se le aplican los mismos umbrales optimizados.

Los baselines se guardan como `oof_rf.csv` / `oof_logreg.csv`. El ensamble los muestra como referencia pero **no los mezcla** con los modelos finales.

### 3. Modelos finales (cada uno el suyo)
1. **Import Notebook** → subir `02_modelo_PLANTILLA.ipynb` y renombrarlo, por ejemplo `02 · LightGBM`.
2. **Add Input → Notebook Output** → elegir el notebook **01**.
3. En la sección 1 cambiar `MODELO = '...'` por `'lgbm'`, `'catboost'`, `'xgb'` o `'nn'`.
4. Tocar **solo las secciones marcadas con ✏️**:
   - **Sección 3:** features propias de tu modelo (aplicarlas igual a train y test).
   - **Sección 4:** la función `train_fold` (hiperparámetros o tu propio modelo).
5. **Save & Run All.** Al final se imprime `>>> QWK OOF [modelo] = ...`; anotarlo en la tabla del equipo.
6. **Share** → dar acceso de vista a los demás (lo necesita quien arme el ensamble).

> La red neuronal no está implementada en la plantilla: la persona D tiene que completar la rama `else` de `train_fold`, que debe devolver predicciones **continuas** para valid y test. Si quiere usar los embeddings completos (sin PCA), están en `emb_img.npz` y `emb_txt.npz` del output del 01, alineados por `PetID`.

### 4. Ensamble (al final)
1. **Import Notebook** → subir `03_ensamble.ipynb`.
2. **Add Input → Notebook Output** → agregar el **01**, los **cuatro modelos finales** y (opcional) los **dos baselines**.
3. Correr. El notebook muestra:
   - el QWK de cada modelo, con los baselines marcados como `(baseline)` para comparar,
   - la correlación entre modelos (más baja = el ensamble suma más),
   - el QWK del ensamble.
4. Ajustar los `pesos` si hace falta y **Submit** del `submission.csv` (*Late Submission*).

---

## Reglas comunes (ya están en la plantilla, no cambiarlas)

- **Mismos folds para todos:** la columna `fold` se genera **una sola vez en el 00** con `StratifiedGroupKFold(5)` agrupando por `RescuerID` y estratificando por `AdoptionSpeed` (semilla 42). El 01 la conserva sin cambios y la plantilla 02 la usa tal cual. Se agrupa por rescatista para que un mismo rescatista no quede en train y valid a la vez (eso inflaría el score), y se estratifica porque la clase 0 es muy chica.
- **Misma semilla:** `SEED = 42`.
- **Regresión, no clasificación:** cada modelo predice un valor continuo; después se buscan los **umbrales** que maximizan el QWK para convertirlo a clases 0–4.
- **Formato de salida:** `oof_<modelo>.csv` y `test_<modelo>.csv`, con las columnas `PetID, pred`. El ensamble los encuentra por nombre: no cambiar el formato.

---

## Cómo trabajar sin pisarse

- **Versiones con mensaje claro:** *Save Version* → por ejemplo `v3: agrego TF-IDF de Description`.
- **Si cambia el 00 o el 01** (nueva feature común), avisar al grupo. Si cambia el 00, hay que volver a correr el 01; en los dos casos, cada uno tiene que volver a correr su 02 para tomar la versión nueva del input.
- **Features que sirven solo a un modelo** van en la sección 3 de ese modelo, no en el 01.
- **GitHub:** el código vive en Kaggle. Cuando una versión funcione, descargarla (*File → Download Notebook*) y subirla acá con un commit que diga qué cambió. Cada uno toca solo su notebook, así no hay conflictos de merge.

### Tabla de resultados

| Fecha | Persona | Fase | Modelo | Versión | Cambio | QWK OOF |
|---|---|---|---|---|---|---|
| | | Baseline | Random Forest | v1 | — | |
| | | Baseline | Regresión Logística | v1 | — | |
| | | Final | LightGBM | | | |
| | | Final | CatBoost | | | |
| | | Final | XGBoost | | | |
| | | Final | Red neuronal | | | |
| | | Ensamble | — | | | |

---

## Chequeo rápido de inputs

Si un notebook falla al arrancar, pegar esto en una celda para ver qué está montado:

```python
import os
for d in sorted(os.listdir('/kaggle/input')):
    print(d, '->', os.listdir(f'/kaggle/input/{d}')[:10])
```

Errores típicos:
- `No encuentro train_features_v1.parquet` (en un 02 o el 03) → falta agregar el output del notebook 01 como input.
- `No se encontraron las salidas de 00` (en el 01) → falta agregar el output del notebook 00 como input.
- `No encontré los datos de la competencia` (en el 01) o `Agregá los datos: ... → Competitions → 'PetFinder.my Adoption Prediction'` (en el 00) → falta agregar la competencia como input, o no aceptaste las reglas de la competencia (*Join Competition* / *Late Submission*). Los dos notebooks imprimen qué hay montado en `/kaggle/input` para diagnosticar.
