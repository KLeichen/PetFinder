# CLAUDE.md

Instrucciones para Claude Code al trabajar en este repositorio.

## Qué es este proyecto

Solución para la competencia de Kaggle PetFinder.my Adoption Prediction (ver [README.md](README.md) para el detalle de datos y objetivo). Es un proyecto de ciencia de datos basado en notebooks, no una aplicación con código de producción.

**Oral:** la división de qué explica cada integrante (Santi, Kevin, Pia, Cande) está en [reports/oral/division_oral.md](reports/oral/division_oral.md). Si el usuario prepara su parte del oral, partir de su bloque en ese documento. Las slides específicas de cada uno se asignan ahí cuando esté el ensamble final.

## Convenciones de notebooks

- Los notebooks se numeran con prefijo `NN_` en orden de ejecución (`00_preprocesamiento.ipynb` es el primero: carga datos crudos, limpia, genera features y guarda las salidas para los notebooks siguientes).
- `01_preprocesamiento.ipynb` lee las salidas de 00 (ubicación vía `PETFINDER_PRE_DIR` o búsqueda en `/kaggle/input`) y escribe versiones `_v1` (`train_features_v1.parquet`, `feature_list_v1.json`, etc.). No modifica la columna `fold`: tiene asserts que verifican mismas filas, mismo orden y mismos folds que 00. Los bloques pesados se prenden/apagan con los flags `RUN_*` del setup y los embeddings crudos se cachean en `emb_img.npz` / `emb_txt.npz`.
- Flujo de datos: competencia → `00` → `01` → baselines `02_rf`, `02_logreg` y modelos finales `03_lgbm`, `03_catboost`, `03_xgb`, `03_nn` (todos copias de la plantilla de modelo) → `04_ensamble.ipynb`. Los 02, 03 y el 04 leen **solo el output del 01**, y el input oficial del equipo es el notebook publicado [kevinleichen/01-pre-procesamiento](https://www.kaggle.com/code/kevinleichen/01-pre-procesamiento) (`train_features_v1.parquet`, `test_features_v1.parquet`, `feature_list_v1.json`); cada 02 y 03 escribe `oof_<modelo>.csv` y `test_<modelo>.csv` (`PetID, pred`), que es el formato que busca el 04. No cambiar esos nombres ni ese formato.
- **Plantillas `xx_` (esquemas): no se tocan.** `xx_modelo_PLANTILLA.ipynb` y `xx_ensamble.ipynb` no llevan número porque no se ejecutan: se copian. Para trabajar en un modelo, crear o editar su copia (`02_<modelo>.ipynb` para baselines, `03_<modelo>.ipynb` para modelos finales, `04_ensamble.ipynb` para el ensamble), con la misma estructura que la plantilla y los cambios propios solo en las secciones ✏️. Nunca editar un `xx_` salvo que el usuario pida explícitamente cambiar la plantilla para todo el equipo; en ese caso, avisarle que cada uno tiene que actualizar su copia.
- Es un trabajo en equipo: cada notebook tiene un solo dueño (ver README). Cada modelo se trabaja por separado, en su propia copia.
- Un notebook nuevo que dependa de las salidas de otro debe **leer sus archivos de salida** (parquet/json/utils.py), no repetir su lógica.
- El notebook de preprocesamiento concatena train + test en un único DataFrame (`full`) para aplicar las mismas transformaciones a ambos, y los separa al final con la columna `is_train`. Mantener ese patrón si se agregan más transformaciones no supervisadas.
- Los comentarios y el texto de los notebooks están en español; mantener ese idioma en notebooks nuevos del proyecto salvo que se indique lo contrario.

## Reglas de modelado (evitar fuga de información)

- **Ningún feature engineering debe usar `AdoptionSpeed` (el target)** fuera de los folds de entrenamiento. Las agregaciones por `RescuerID`, `Breed1`, frequency encoding, TF-IDF/SVD, etc. son no supervisadas y está bien calcularlas sobre train+test juntos.
- **Target encoding, si se usa, debe calcularse dentro de cada fold** en el notebook de modelos, nunca sobre el dataset completo.
- **Validación:** usar siempre la columna `fold` que viene en los parquet (generada una sola vez en el 00 con `StratifiedGroupKFold(5)` agrupado por `RescuerID`, semilla 42; el 01 la conserva). No generar folds nuevos: los rescatistas de test no están en train, y un split sin agrupar da un CV optimista que no coincide con el leaderboard.
- La métrica es **Quadratic Weighted Kappa (QWK)**. En notebooks nuevos usar `utils.py` (`qwk`, `OptimizedRounder`). Las plantillas `xx_` (y por lo tanto sus copias 02, 03 y 04) tienen su propia versión equivalente (Nelder-Mead sobre el QWK con umbrales iniciales 0.5/1.5/2.5/3.5); no hace falta migrarlas.

## Entorno

- Pensado para correr en Kaggle (salidas en `/kaggle/working/`). Kaggle monta los inputs en rutas que cambian (p. ej. `/kaggle/input/competitions/petfinder-adoption-prediction`, `/kaggle/input/notebooks/<usuario>/<notebook>`): buscar los archivos con `glob` recursivo en `/kaggle/input` en vez de hardcodear rutas.
- En local, las rutas se configuran con las variables de entorno `PETFINDER_DATA_DIR` y `PETFINDER_OUT_DIR`.
- Librerías clave: pandas, numpy, scikit-learn (TF-IDF, SVD, StratifiedGroupKFold), joblib/tqdm para paralelizar la lectura de JSON, matplotlib para los gráficos exploratorios.

## Al agregar código

- No reescribir `utils.py` a mano: lo genera y sobreescribe la sección 11 de `00_preprocesamiento.ipynb`. Si hace falta cambiar `qwk` o `OptimizedRounder`, editar esa celda.
- Si se agrega una nueva fuente de features (por ejemplo embeddings de imágenes o de texto), seguir el patrón existente: calcularla por separado, mergear sobre `full` por `PetID`, y documentarla en `FEATURE_DOCS` (sección 12) para que quede en `feature_dictionary.md`.
