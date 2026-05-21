# Técnico

## Dataset

El dataset es autogenerable y representa información de clientes para un problema de predicción de abandono.

## Variables

| Variable | Descripción |
| --- | --- |
| edad | Edad del cliente |
| ingreso | Ingreso estimado |
| antiguedad_meses | Antigüedad del cliente |
| num_productos | Número de productos contratados |
| tiene_tarjeta | Indica si el cliente tiene tarjeta |
| actividad_movil | Indica si el cliente usa canales móviles |
| abandono | Variable objetivo |

## Proceso

El notebook realiza generación de datos, análisis exploratorio, preprocesamiento, entrenamiento de modelos supervisados, comparación de resultados y segmentación con K-Means.

## Modelos

- Regresión Logística
- Árbol de Decisión
- Random Forest
- Gradient Boosting
- SVM
- KNN
- K-Means

## Reproducibilidad

Los datos pueden regenerarse desde `scripts/generar_datasets.py`.
