# Riesgo de Inversiones Públicas — aplicación Streamlit v2

Este directorio contiene el despliegue en Streamlit desarrollado a partir de `Modelo_Consolidado_Riesgo_Inversiones Publicas_v2.ipynb`. La aplicación permite consultar una inversión por su Código Único de Inversión (CUI), revisar cuatro dimensiones de riesgo supervisado y explorar un perfil descriptivo de clusterización.

La interfaz lee resultados ya calculados por CUI y metadatos livianos. Los modelos entrenados se conservan como artefactos reproducibles, pero no se cargan en memoria durante una consulta normal ni se vuelven a entrenar al abrir la aplicación.

## Ejecución

Desde el directorio que contiene esta carpeta:

```powershell
cd app_riesgo_inversiones_publicas_v2
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit mostrará la URL local, normalmente `http://localhost:8501`.

El entorno validado usa Python 3.14.0, fijado también en `.python-version` y `runtime.txt` para evitar incompatibilidades al deserializar los modelos en tareas de validación o reentrenamiento.

## Contenido de la interfaz

La aplicación organiza la consulta en siete pestañas:

1. Resumen ejecutivo y buscador por CUI.
2. Riesgo Financiero.
3. Riesgo Económico.
4. Riesgo Operativo.
5. Riesgo de Gestión o atraso físico.
6. Clusterización y perfil descriptivo de la inversión.
7. Información, fuentes, metodología, trazabilidad y límites de uso.

La versión v2 incorpora mayor separación respecto de la barra superior de Streamlit, un buscador CUI más visible, una explicación del índice global, mensajes operativos coherentes con el resultado, la vista de clusterización mejorada y accesos a las fuentes oficiales.

## Estructura

| Ruta | Función |
|---|---|
| `app.py` | Punto de entrada de Streamlit y construcción de las siete pestañas. |
| `cluster_view.py` | Vista integrada de clusterización mejorada y carga validada de sus resultados detallados. |
| `assets/styles.css` | Estilos, separación superior, componentes visuales y adaptación a pantallas pequeñas. |
| `.streamlit/config.toml` | Tema y configuración local de Streamlit. |
| `model_utils.py` | Ingeniería de variables y clases necesarias para entrenamiento y validación offline de los modelos. |
| `train_models.py` | Entrenamiento y regeneración offline de artefactos; no se ejecuta durante una consulta. |
| `artifacts/` | Modelos serializados, datos precalculados y manifiesto técnico. |
| `data/clustering/resultado_clustering_detallado.csv` | Resultados detallados usados por la vista mejorada de clusterización. |
| `tests/` | Pruebas del contrato de artefactos y del flujo principal de la aplicación. |
| `requirements.txt` | Dependencias con versiones fijadas. |

## Artefactos analíticos

| Archivo | Contenido |
|---|---|
| `artifacts/riesgo_financiero.pkl` | LightGBM optimizado, calibración isotónica con CV de tres pliegues y umbrales 0.1204/0.31. |
| `artifacts/riesgo_economico.pkl` | Pipeline LightGBM y política dinámica del 20% de mayor puntuación de la cartera. |
| `artifacts/riesgo_operativo.pkl` | Random Forest optimizado, ingeniería temporal, calibración isotónica con CV de tres pliegues y umbrales 0.1032/0.24. |
| `artifacts/riesgo_atraso.pkl` | Random Forest de 500 árboles, limpieza ex ante, calibración sigmoide y umbrales 0.3548/0.60. |
| `artifacts/clusterizacion.pkl` | Pipeline reproducible de winsorización P1/P99, RobustScaler, PCA de cuatro componentes y K-Means con cinco perfiles. |
| `artifacts/inversiones_app.parquet` | Datos ejecutivos y resultados precalculados por CUI para una respuesta rápida. |
| `artifacts/model_metadata.json` | Umbrales, familias, métricas y alcance que la interfaz puede leer sin cargar los modelos completos. |
| `artifacts/manifest.json` | Hash del dataset, firmas SHA-256 y tamaños de artefactos, versiones, fecha de generación, inventario y descripción del criterio global. |

Cada `.pkl` contiene el pipeline requerido para inferencia, no solamente el estimador. `model_utils.py` debe permanecer disponible para que joblib pueda reconstruir las clases personalizadas durante validaciones offline. Streamlit sirve las predicciones almacenadas en el Parquet y verifica su integridad contra el manifiesto; esta separación evita mantener aproximadamente 1 GB adicional de modelos en RAM.

Los artefactos incluidos en esta carpeta ya fueron regenerados después de incorporar los modelos y umbrales de los Modelos 1 y 3 del notebook v2; el Parquet y el manifiesto corresponden a esa misma corrida.

## Clusterización mejorada

La sexta pestaña integra la presentación desarrollada en `clustering_streamlit_mejorado` con el flujo común de selección de CUI. El archivo `data/clustering/resultado_clustering_detallado.csv` aporta el resultado detallado de las inversiones elegibles y permite mostrar:

- el perfil y la proporción que representa dentro del universo clusterizado;
- la posición percentil del CUI frente a las inversiones de su mismo perfil;
- la comparación entre el valor de la inversión, la mediana de su perfil y la mediana del universo;
- la distribución de los cinco perfiles;
- una interpretación y recomendación descriptiva asociada al perfil;

La interfaz distingue un CUI con perfil de uno que existe en la cartera pero no reúne la información completa exigida por la clusterización. Los identificadores de cluster son etiquetas nominales: no tienen umbral, no representan una jerarquía de riesgo y no generan una probabilidad. Por ello la clusterización no participa en el índice global.

## Cálculo del índice global normalizado

El índice global es un criterio compuesto del aplicativo. No se presenta como una quinta probabilidad ni como un modelo adicional validado.

Para hacer comparables resultados con umbrales diferentes, cada uno de los cuatro componentes se transforma primero a una severidad entre 0 y 100. Si `p` es la salida del componente, `m` su corte medio y `h` su corte alto, la transformación es lineal por tramos:

- de `p = 0` a `p = m`, la severidad avanza de 0 a 50;
- de `p = m` a `p = h`, avanza de 50 a 75;
- de `p = h` a `p = 1`, avanza de 75 a 100.

En términos exactos:

```text
p <= m:       severidad = 50 * p / m
m < p <= h:   severidad = 50 + 25 * (p - m) / (h - m)
p > h:        severidad = 75 + 25 * (p - h) / (1 - h)
```

Para Riesgo Económico se usa la posición percentil de la inversión dentro de la cartera, no la probabilidad cruda: `m = 0.80` y `h = 0.90`. Esos cortes corresponden a la regla exploratoria top 20% del notebook y no constituyen un umbral operativo aprobado. Su inclusión en el índice es un criterio analítico explícito del aplicativo. Los demás componentes usan sus probabilidades y umbrales propios.

El índice mostrado es el promedio con igual peso de las cuatro severidades:

```text
Índice global = (Financiero + Económico + Operativo + Gestión) / 4
```

El nivel categórico global se determina mediante una regla separada del valor numérico:

- **ALTO:** existe al menos un componente en nivel alto o existen dos o más alertas activas (`MEDIO` o `ALTO`).
- **MEDIO:** existe exactamente una alerta activa.
- **BAJO:** no existe ninguna alerta activa.

Esta separación evita interpretar el promedio como una probabilidad conjunta.

## Regla de presentación del Riesgo Operativo

El modelo operativo estima la probabilidad de que exista al menos una obra paralizada asociada al CUI. En el notebook v2, su corte operativo es `0.1032` (10.32%) y el corte de máximo F1 es `0.24` (24%).

El encabezado de la vista se adapta al resultado y al registro observado:

- si el nivel es `BAJO` y no existe paralización observada, se comunica que no se identifican señales relevantes de riesgo operativo;
- si existe una alerta `MEDIO` o `ALTO`, se muestran las señales de complejidad operativa y la recomendación de seguimiento correspondiente;
- los días paralizados, el estado de ejecución y la causal se presentan como datos observados y no sustituyen la probabilidad estimada.

Por ejemplo, una probabilidad de 0.3% está por debajo del umbral de 10.32%; si además no hay paralización registrada, la interfaz no debe rotular el caso como “Señales de complejidad operativa”. Un nivel bajo tampoco elimina la supervisión regular ni garantiza ausencia futura de incidencias.

## Regeneración de modelos

Si cambia el archivo fuente `Dataset_Maestro_92v.csv`, ubicado en el directorio padre de la aplicación, los artefactos de los modelos pueden regenerarse desde esta carpeta con:

```powershell
python train_models.py
```

Este proceso reemplaza los cinco archivos `.pkl`, recalcula los resultados precalculados, genera `model_metadata.json` y publica el manifiesto al final. Cada archivo se reemplaza de forma atómica y el manifiesto registra tamaño y SHA-256, por lo que la aplicación rechaza una mezcla de corridas en sus archivos de ejecución.

El archivo `data/clustering/resultado_clustering_detallado.csv` es una entrada adicional de la vista mejorada y no se regenera con este script. Debe actualizarse mediante el proceso que produce el clustering detallado antes de publicar una nueva corrida; `train_models.py` comprueba que sus CUI, IDs y perfiles coincidan exactamente con el Parquet y detiene la publicación si están desalineados.

## Fuentes oficiales

La pestaña Información incorpora accesos directos a:

- [MEF — Detalle de inversiones](https://datosabiertos.mef.gob.pe/dataset/detalle-de-inversiones/resource/f9cc4ba0-931a-4b70-86c9-eacbd8c68596)
- [Contraloría General de la República — INFOBRAS](https://infobras.contraloria.gob.pe/InfobrasWeb/DataSets)

Estos enlaces permiten consultar las páginas oficiales vigentes, pero no establecen por sí solos la fecha de extracción, licencia, periodicidad de actualización ni correspondencia exacta de la copia utilizada para entrenar los artefactos. Esa trazabilidad debe validarse para cada nueva publicación.

## Pruebas

Desde `app_riesgo_inversiones_publicas_v2`:

```powershell
python -m unittest discover -s tests -v
```

Las pruebas revisan el inventario de artefactos, la unicidad y el contrato del CUI, los rangos de probabilidades e índice global, la inferencia directa de los modelos y la apertura de la aplicación con sus siete pestañas y buscador. La aplicación no debe llamar a `.fit()` durante su apertura.

## Alcance y uso responsable

Las alertas se diseñaron para priorizar revisión humana. No constituyen una calificación oficial, no prueban causalidad, no atribuyen responsabilidad y no sustituyen el análisis técnico del expediente ni la consulta de los registros oficiales vigentes.

Los resultados pueden verse afectados por faltantes, fechas anómalas, montos con formatos inconsistentes, ausencia de registros y cambios en la composición de la cartera. Deben monitorearse la prevalencia, calibración, cobertura, umbrales y percentiles cada vez que se actualicen las fuentes. Los perfiles de clusterización son descriptivos y tampoco deben utilizarse como niveles ordinales de riesgo.
