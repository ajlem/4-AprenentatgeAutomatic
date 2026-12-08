# Aprendizaje Automático: Clasificación y Detección de Nódulos Pulmonares (NODE21)

Repositorio con la práctica de la asignatura **Aprendizaje Automático** (4º curso del Grado en Ingeniería Informática).

El proyecto aborda dos tareas clásicas de visión por computador sobre imágenes de escáneres de pulmón del dataset **NODE21**:

1. **Clasificación**: determinar si una radiografía contiene nódulos pulmonares o no (salida binaria).
2. **Detección**: localizar la posición de los nódulos mediante *bounding boxes*.

## Contenido

| Archivo | Descripción |
|---|---|
| `MEMORIA.ipynb` | Notebook principal con la explicación del proyecto, entrenamientos y evaluación de resultados |
| `mis_modelos.py` | Definición de la CNN propia y de los modelos con *transfer learning* (VGG16, ResNet50, ViT) y de detección (Faster R-CNN, SSD) |
| `train.py` | Script de entrenamiento para clasificación (CNN, VGG, ResNet, ViT) |
| `train_detection.py` | Script de entrenamiento para detección (Faster R-CNN, SSD) |
| `convertidor_imagenes.py` | Conversión de imágenes `.mha` del dataset a `.png` normalizados |
| `metadata_transform.py` | Limpieza del `metadata.csv` (cambio de extensión `.mha` -> `.png`) |
| `metadata_a_yolo.py` | Conversión de las *bounding boxes* al formato esperado por YOLO |
| `yoloData.yaml` | Configuración del dataset para entrenar YOLOv8 |
| `metadata.csv` / `metadata_clean.csv` | Metadatos originales y versión limpia del dataset |

> **Nota**: los directorios `processed_images/` (imágenes procesadas) y `MODELOS_ENTRENADOS/` (pesos de los modelos) **no se incluyen** en el repositorio por su tamaño. Se generan siguiendo los pasos descritos en la sección de ejecución.

## Estructura del repositorio

```text
.
├── MEMORIA.ipynb
├── mis_modelos.py
├── train.py
├── train_detection.py
├── convertidor_imagenes.py
├── metadata_transform.py
├── metadata_a_yolo.py
├── yoloData.yaml
├── metadata.csv
├── metadata_clean.csv
├── ESTADISTICAS_MODELOS/
└── YOLOv8/
```

## Preparación de los datos

El dataset original contiene imágenes en formato `.mha`, que deben convertirse a `.png` para poder usarse con PyTorch. El flujo es el siguiente:

1. `convertidor_imagenes.py`: lee las imágenes `.mha` de `cxr_images/proccessed_data/images/`, las normaliza a 0-255 y las guarda como `.png` en `processed_images/`.
2. `metadata_transform.py`: transforma `metadata.csv` en `metadata_clean.csv`, cambiando la extensión de los nombres de imagen de `.mha` a `.png`.
3. (Opcional, para YOLO) `metadata_a_yolo.py`: convierte las cajas delimitadoras al formato `.txt` que espera YOLO.

## Clasificación

El objetivo es responder a la pregunta: *¿hay nódulos pulmonares en esta imagen?*

Modelos implementados:

- **CNN propia**: definida desde cero en `mis_modelos.py` aplicando convoluciones, BatchNorm, ReLU, MaxPooling y Dropout (conceptos del temario).
- **Transfer learning** con modelos de `torchvision`:
  - **VGG16**: se congelan las capas convolucionales y se sustituye el último clasificador por `Linear(4096, 1)`.
  - **ResNet50**: se congelan todas las capas y se modifica la capa fully connected final.
  - **Vision Transformer (ViT-B/16)**: se congela el modelo y se modifica la cabeza de clasificación.

Entrenamiento con `train.py`:

```bash
python train.py --model cnn --output cnn.pth --debug_intermedio --guardar_stats
```

- Función de pérdida: `BCEWithLogitsLoss` (clasificación binaria).
- Optimizador: Adam (solo sobre parámetros entrenables).
- Se guardan estadísticas por época en CSV (`*_stats.csv`) y opcionalmente checkpoints parciales.
- Métricas: accuracy, precision, recall, F1, AUC y matriz de confusión.

### Resultados (100 imágenes de test)

| Modelo | Aciertos | Fallos | % Acierto |
|---|---|---|---|
| **CNN propia** | 94 | 6 | **94 %** |
| VGG16 | 81 | 19 | 81 % |
| ViT | 75 | 25 | 75 % |
| ResNet50 | 72 | 28 | 72 % |

La CNN propia obtiene los mejores resultados porque se ha entrenado específicamente para este dataset. Los modelos preentrenados en ImageNet encuentran más dificultades al tratarse de un dominio muy distinto (radiografías en blanco y negro frente a imágenes "coloridas" de ImageNet).

## Detección

El objetivo es localizar la posición de los nódulos mediante *bounding boxes*, codificadas como `(b, c, i)` donde `c=1` representa "hay nódulo".

Modelos implementados:

- **Faster R-CNN** (`fasterrcnn_resnet50_fpn`) con `num_classes=2` (fondo + nódulo).
- **SSD** (`ssd300_vgg16`) con `num_classes=2`.
- **YOLOv8** (versión `yolov8s.pt` de Ultralytics).

Entrenamiento con `train_detection.py` (para Faster R-CNN y SSD):

```bash
python train_detection.py --model fasterrcnn --output fasterrcnn.pth --debug_intermedio --guardar_stats
```

- Función de pérdida: la propia del modelo (suma de las pérdidas internas).
- Optimizador: AdamW.
- Métrica principal: `mAP` de `torchmetrics` (`map`, `map_50`, `mar_100`).

Entrenamiento con YOLOv8:

```bash
yolo detect train data=yoloData.yaml model="yolov8s.pt" epochs=50 imgsz=224 batch=16 verbose
```

Para YOLO, el dataset debe organizarse como:

```text
dataset_YOLO/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

## Entornos y tecnologías

- **Python**
- **PyTorch** + **torchvision** (modelos y entrenamiento) + **torchmetrics** (métricas de detección, `mAP`)
- **scikit-learn** (métricas de clasificación y split train/test)
- **Ultralytics** (YOLOv8)
- **SimpleITK** (lectura de `.mha`)
- **Pillow** (manejo de imágenes)
- **pandas** / **numpy** (manejo de metadatos y matrices)

## Ejecución

1. Instalar dependencias (PyTorch, torchvision, torchmetrics, scikit-learn, ultralytics, SimpleITK, Pillow, pandas).
2. Colocar las imágenes `.mha` en `cxr_images/proccessed_data/images/` y ejecutar `convertidor_imagenes.py`.
3. Ejecutar `metadata_transform.py` para generar `metadata_clean.csv`.
4. Entrenar el modelo deseado con `train.py` (clasificación) o `train_detection.py` (detección).
5. Para YOLOv8, preparar `dataset_YOLO/` con `metadata_a_yolo.py` y lanzar el comando `yolo detect train ...`.

El notebook `MEMORIA.ipynb` contiene la explicación completa del proyecto y la visualización de los resultados de cada modelo.

## Observaciones

- El código asume que las imágenes procesadas están en `processed_images/` y que `metadata_clean.csv` está en el directorio raíz.
- `train.py` limita el número de archivos procesados mediante la variable `NUM_ARCHIVOS` en `convertidor_imagenes.py` (puede ser útil para pruebas rápidas).