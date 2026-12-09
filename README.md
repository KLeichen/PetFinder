# PetFinder.my Adoption Prediction

Proyecto basado en la competencia de Kaggle [PetFinder.my Adoption Prediction](https://www.kaggle.com/c/petfinder-adoption-prediction).

## Objetivo

Predecir **AdoptionSpeed**: qué tan rápido será adoptada una mascota publicada en PetFinder.my, a partir de sus datos tabulares, su descripción de texto, el análisis de sentimiento de esa descripción y la metadata de sus fotos.

| Clase | Significado |
|---|---|
| 0 | Adoptada el mismo día que fue publicada |
| 1 | Adoptada entre el día 1 y 7 |
| 2 | Adoptada entre el día 8 y 30 |
| 3 | Adoptada entre el día 31 y 90 |
| 4 | No adoptada a los 100 días |

**Métrica de evaluación:** Quadratic Weighted Kappa (QWK).

## Datos

Datos de la competencia (`petfinder-adoption-prediction` en Kaggle):

- `train.csv` / `test.csv`: tabla principal con atributos de cada mascota (tipo, edad, raza, color, tamaño, salud, precio de adopción, rescatista, etc.).
- `breed_labels.csv`, `color_labels.csv`, `state_labels.csv`: tablas de referencia para decodificar los IDs de raza, color y estado.
- `train_sentiment/`, `test_sentiment/`: un JSON por mascota con el análisis de sentimiento (Google Natural Language) de su descripción.
- `train_metadata/`, `test_metadata/`: un JSON por foto con metadata de Google Vision (etiquetas detectadas, colores dominantes, recorte sugerido).

## Estructura del proyecto

- **`00_preprocesamiento.ipynb`** — Notebook de preprocesamiento y feature engineering. Carga todas las fuentes, hace chequeos de calidad, limpia los datos tabulares, genera features (tabulares, de texto vía TF-IDF+SVD, de sentimiento y de metadata de imágenes), define el esquema de validación (`StratifiedGroupKFold` agrupado por `RescuerID`) y guarda las salidas listas para modelar:
  - `train_features.parquet`, `test_features.parquet`
  - `feature_list.json` (lista de features, categóricas/numéricas, columna de fold)
  - `feature_dictionary.md` (diccionario de features)
  - `utils.py` (métrica QWK y `OptimizedRounder` para convertir predicciones continuas en clases 0-4)

Notebooks futuros (modelado, ensamble, etc.) deberían leer estas salidas en vez de repetir el preprocesamiento.

## Puntos clave de diseño

- **Validación agrupada por rescatista:** los rescatistas de test no aparecen en train, así que los folds se agrupan por `RescuerID` para evitar un CV optimista que no se refleje en el leaderboard real.
- **Sin fuga de target:** todo el feature engineering de `00_preprocesamiento.ipynb` es no supervisado (no usa `AdoptionSpeed`). Si se agrega target encoding, debe calcularse dentro de cada fold en el notebook de modelos.
- **Enfoque de regresión + umbrales:** se entrena como regresión y se usa `OptimizedRounder` para buscar los cortes que maximizan el QWK sobre las predicciones out-of-fold.

## Cómo correr el preprocesamiento

El notebook está pensado para Kaggle (`/kaggle/input/...` y `/kaggle/working/`), pero también corre en local seteando variables de entorno:

```bash
export PETFINDER_DATA_DIR=/ruta/a/los/datos/de/la/competencia
export PETFINDER_OUT_DIR=/ruta/de/salida
jupyter notebook 00_preprocesamiento.ipynb
```
