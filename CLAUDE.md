# CLAUDE.md

Instrucciones para Claude Code al trabajar en este repositorio.

## Qué es este proyecto

Solución para la competencia de Kaggle PetFinder.my Adoption Prediction (ver [README.md](README.md) para el detalle de datos y objetivo). Es un proyecto de ciencia de datos basado en notebooks, no una aplicación con código de producción.

## Convenciones de notebooks

- Los notebooks se numeran con prefijo `NN_` en orden de ejecución (`00_preprocesamiento.ipynb` es el primero: carga datos crudos, limpia, genera features y guarda las salidas para los notebooks siguientes).
- `01_preprocesamiento.ipynb` lee las salidas de 00 (ubicación vía `PETFINDER_PRE_DIR` o búsqueda en `/kaggle/input`) y escribe versiones `_v1` (`train_features_v1.parquet`, `feature_list_v1.json`, etc.). No modifica la columna `fold`: tiene asserts que verifican mismas filas, mismo orden y mismos folds que 00. Los bloques pesados se prenden/apagan con los flags `RUN_*` del setup y los embeddings crudos se cachean en `emb_img.npz` / `emb_txt.npz`.
- Un notebook nuevo que dependa de las salidas de otro debe **leer sus archivos de salida** (parquet/json/utils.py), no repetir su lógica.
- El notebook de preprocesamiento concatena train + test en un único DataFrame (`full`) para aplicar las mismas transformaciones a ambos, y los separa al final con la columna `is_train`. Mantener ese patrón si se agregan más transformaciones no supervisadas.
- Los comentarios y el texto de los notebooks están en español; mantener ese idioma en notebooks nuevos del proyecto salvo que se indique lo contrario.

## Reglas de modelado (evitar fuga de información)

- **Ningún feature engineering debe usar `AdoptionSpeed` (el target)** fuera de los folds de entrenamiento. Las agregaciones por `RescuerID`, `Breed1`, frequency encoding, TF-IDF/SVD, etc. son no supervisadas y está bien calcularlas sobre train+test juntos.
- **Target encoding, si se usa, debe calcularse dentro de cada fold** en el notebook de modelos, nunca sobre el dataset completo.
- **Validación:** usar siempre los folds ya guardados en `train_features.parquet` (columna `fold`, generada con `StratifiedGroupKFold` agrupado por `RescuerID`). No generar folds nuevos con un KFold simple: los rescatistas de test no están en train, y un split sin agrupar da un CV optimista que no coincide con el leaderboard.
- La métrica es **Quadratic Weighted Kappa (QWK)**. Usar las utilidades de `utils.py` (`qwk`, `OptimizedRounder`) generadas por el preprocesamiento en vez de reimplementarlas.

## Entorno

- Pensado para correr en Kaggle (`/kaggle/input/petfinder-adoption-prediction`, `/kaggle/working/`).
- En local, las rutas se configuran con las variables de entorno `PETFINDER_DATA_DIR` y `PETFINDER_OUT_DIR`.
- Librerías clave: pandas, numpy, scikit-learn (TF-IDF, SVD, StratifiedGroupKFold), joblib/tqdm para paralelizar la lectura de JSON, matplotlib para los gráficos exploratorios.

## Al agregar código

- No reescribir `utils.py` a mano: lo genera y sobreescribe la sección 11 de `00_preprocesamiento.ipynb`. Si hace falta cambiar `qwk` o `OptimizedRounder`, editar esa celda.
- Si se agrega una nueva fuente de features (por ejemplo embeddings de imágenes o de texto), seguir el patrón existente: calcularla por separado, mergear sobre `full` por `PetID`, y documentarla en `FEATURE_DOCS` (sección 12) para que quede en `feature_dictionary.md`.
