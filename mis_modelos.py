import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# ------- CLASIFICACIÓN DE IMÁGENES ------- 

class CNN(nn.Module): # Modelo CNN simple definido desde cero aplicando cosas que hemos visto como maxpooling, convoluciones etc (tema 3)
    def __init__(self):
        super().__init__()

        # Primero hacemos la extracción de características (features):
        # 3 canales de entrada (RGB), 32 filtros, tamaño 3x3, padding 1
        # Luego, 32 -> 64 filtros, tamaño 3x3, padding 1
        # Luego, 64 -> 128 filtros, tamaño 3x3, padding 1
        # Entre cada capa convolucional, BatchNorm + ReLU + MaxPool 2x2
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), 
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1), 
            nn.BatchNorm2d(64), 
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1), 
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Luego hacemos la clasificación:
        # Suponiendo imágenes de entrada de 224x224, después de 3 capas de pooling (cada una reduce a la mitad),
        # el tamaño será 28x28. Por lo tanto, la entrada a la capa lineal es 128*28*28.
        self.classifier = nn.Sequential(
            # Tras aplicar la extracción de características:
            # Hemos acabado con 128 filtros
            # Y al haber aplicado maxpool tres veces dividiendo por 2 cada vez -> 28
            # (224 / 2 / 2 / 2 = 28)
            # Así que por eso metemos aquí 128 * 28 * 28
            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(), 
            nn.Dropout(0.5), # Para evitar overfitting nos cargamos el 50% de las neuronas (aleatoriamente)
            nn.Linear(256, 1) # Salida binaria
        )

    def forward(self, x): 
        x = self.features(x) 
        x = x.view(x.size(0), -1) 
        return self.classifier(x)


# A partir de aquí hacemos transfer learning con algunos modelos que hemnos estado viendo y que están en torchvision

def get_vgg(): # Transfer learning: VGG16
    model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    for p in model.features.parameters(): # Congelamos las capas convolucionales
        p.requires_grad = False

    model.classifier[6] = nn.Linear(4096, 1) # Modificamos la última capa
    return model

def get_resnet(): # Transfer learning: ResNet50
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    for p in model.parameters(): # Congelamos todas las capas
        p.requires_grad = False

    model.fc = nn.Linear(model.fc.in_features, 1) # Modificamos la última capa
    return model

def get_vit(): # Transfer learning: Vision Transformer
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    for p in model.parameters(): # Congelamos todas las capas
        p.requires_grad = False

    model.heads.head = nn.Linear(model.heads.head.in_features, 1) # Modificamos la última capa
    return model





# ------- DETECCIÓN DE OBJETOS ------- 

# Ahora algunos modelos para detección de objetos. Usamos modelos preentrenados
# Aquí no congelamos capas
# (YOLO no está en torchvision, así que va a parte de este script)

def get_fasterrcnn(): # Modelo Faster R-CNN
    model = models.detection.fasterrcnn_resnet50_fpn(weights=None, num_classes=2) # 2 clases: fondo y nódulo
    return model

def get_ssd(): # Modelo SSD300 (Single Shot multibox Detector)
    model = models.detection.ssd300_vgg16(weights=None, num_classes=2) # 2 clases: fondo y nódulo
    return model

def get_model(name):
    if name == "vgg":
        return get_vgg()
    elif name == "resnet":
        return get_resnet()
    elif name == "vit":
        return get_vit()
    elif name == "fasterrcnn":
        return get_fasterrcnn()
    elif name == "ssd":
        return get_ssd()
    else:
        raise ValueError("ERROR: USA UN MODELO QUE ESTÉ DEFINIDO!!! Comprueba que hayas escrito bien.")
