import os 
import argparse 

import pandas as pd 
from PIL import Image 

# PyTorch
import torch
#import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# MÉTRICAS Y ESTADÍSTICAS
#from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from torchmetrics.detection.mean_ap import MeanAveragePrecision
#from torchmetrics.detection import IntersectionOverUnion

from sklearn.model_selection import train_test_split
import csv # para guardar en csv

# Modelos: Faster R-CNN y SSD
from mis_modelos import get_model

# ---------- CONFIG ----------
IMAGES_DIR = "processed_images"
CSV_PATH = "metadata_clean.csv"
BATCH_SIZE = 4 # batch size más pequeño que en clasificación (usamos + memoria)
EPOCHS = 10
LR = 1e-4
IMG_SIZE = 224
# ----------------------------

class Node21Dataset(Dataset):
    def __init__(self, csv_path, images_dir, transform=None):
        self.df = pd.read_csv(csv_path) # Leemos el csv de metadatos limpitos
        self.images_dir = images_dir
        self.transform = transform

        # Por si acaso comprobar que todas las imágenes del csv existen y quedarnos solo con esas
        self.df = self.df[self.df["img_name"].apply(
            lambda x: os.path.exists(os.path.join(images_dir, x))
        )]

    def __len__(self):
        return len(self.df) # Devolver num de muestras

    def __getitem__(self, idx):
        row = self.df.iloc[idx] # A partir de indice sacar fila
        img_path = os.path.join(self.images_dir, row["img_name"]) # Ruta imagen

        image = Image.open(img_path).convert("RGB") # Abrir imagen y convertir a RGB
        orig_w, orig_h = image.size  # Tamaño original
        if self.transform: # Aplicmaos transformaciones (+ hacemos resize de la imagen)
            image = self.transform(image)
            new_w, new_h = IMG_SIZE, IMG_SIZE
        else:
            new_w, new_h = orig_w, orig_h

        # Escalado de las coordenadas
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h

        if row["label"] == 1: # Solo nos interesan las imágenes con nódulo (las otras no tienen bounding boxes...)
            # Cambios de coordenadas según el escalado
            x1 = row["x"] * scale_x
            y1 = row["y"] * scale_y
            x2 = (row["x"] + row["width"]) * scale_x
            y2 = (row["y"] + row["height"]) * scale_y
            boxes = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)
            labels = torch.tensor([1], dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32) # No hay bounding boxes
            labels = torch.zeros((0,), dtype=torch.int64) # No hay etiquetas

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx])
        }
        return image, target

def evaluate_detection_torchmetrics(model, test_loader, device):
    metric = MeanAveragePrecision() # Métrica mAP de torchmetrics
    model.eval() 
    with torch.no_grad():
        for imgs, targets in test_loader:
            imgs = [img.to(device) for img in imgs]
            outputs = model(imgs) # Obtenemos predicciones del modelo
            preds = [] 
            ground_truths = []
            for out, target in zip(outputs, targets):  # Para cada imagen del batch
                preds.append({ # Añadimos las predicciones
                    "boxes": out["boxes"].cpu(), # BB predichas
                    "scores": out["scores"].cpu(), # Confianza
                    "labels": out["labels"].cpu() # Etiquetas predichas
                })
                ground_truths.append({ # Añadimos las etiquetas reales (ground truths)
                    "boxes": target["boxes"].cpu(), # BB reales
                    "labels": target["labels"].cpu() # Etiquetas reales
                })
            metric.update(preds, ground_truths) #Actuakiza
    results = metric.compute() # Cálculo de métricas finales
    # mAP, mAP_50, mAR_100
    print(f"mAP: {results['map'].item():.4f} | mAP_50: {results['map_50'].item():.4f} | mAR_100: {results['mar_100'].item():.4f}")
    return results

def train_detection(model, train_loader, test_loader, device, output_name, save_partial=0, debug_intermedio=True, guardar_stats=True):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR) # Optimizador AdamW (se supone que es mejor que Adam normal)
    stats = [] # Lista para guardar estadísticas

    for epoch in range(EPOCHS): # Bucle de entrenamiento por épocas
        model.train() # Modo entrenamiento
        total_loss = 0 # Inicializar métrica de pérdida

        # Bucle de entrenamiento principal (por batches)
        for batch_idx, (imgs, targets) in enumerate(train_loader): 
            imgs = [img.to(device) for img in imgs] # mover a GPU
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets] # mover los targets a GPU

            loss_dict = model(imgs, targets)
            loss = sum(loss for loss in loss_dict.values()) # Calcular pérdida (suma de todas las pérdidas)

            optimizer.zero_grad() # Reiniciar gradientes
            loss.backward() # Backpropagation
            optimizer.step() # Actualizar pesos

            # Métricas del batch (solo tenemos loss/pérdida)
            total_loss += loss.item()
            if debug_intermedio:
                print(f"Epoch {epoch+1}/{EPOCHS} - Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}")

        # Pérdida media en toda la época
        train_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_loss:.4f}")

        # Evaluación en test con torchmetrics
        results = evaluate_detection_torchmetrics(model, test_loader, device)
        mAP = results["map"].item()
        mAP_50 = results["map_50"].item()
        mar_100 = results["mar_100"].item()

        if guardar_stats:
            # Guardar estadísticas de la época
            stats.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "mAP": mAP,
                "mAP_50": mAP_50,
                "mar_100": mar_100
            })

            # Guardar estadísticas en CSV al final de cada época
            with open(f"{os.path.splitext(output_name)[0]}_stats.csv", "a", newline="") as f:
                writer = csv.writer(f)
                if epoch == 0:
                    writer.writerow(["epoch", "train_loss", "mAP", "mAP_50", "mar_100"])
                stat = stats[-1]
                writer.writerow([stat["epoch"], stat["train_loss"], stat["mAP"], stat["mAP_50"], stat["mar_100"]])

        # Guardado parcial del modelo cada X epochs si está activado
        if save_partial > 0 and (epoch + 1) % save_partial == 0:
            partial_name = f"{os.path.splitext(output_name)[0]}_epoch{epoch+1}.pth"
            torch.save(model.state_dict(), partial_name)
            print(f"Modelo parcial guardado en {partial_name}")

def main():
    # Gestion de argumentos pasados por cmd
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["fasterrcnn", "ssd"])
    parser.add_argument("--output", type=str, default="pesos.pth")
    parser.add_argument("--save_partial", type=int, default=0, help="Guardar modelo cada X epochs (0 para desactivar) (Por defecto 0)")
    parser.add_argument("--debug_intermedio", action="store_true", default=True, help="(Flag sin parámetros) Mostrar mensajes intermedios durante cada batch (por defecto activado)")
    parser.add_argument("--guardar_stats", action="store_true", default=True, help="(Flag sin parámetros) Guardar estadísticas de entrenamiento en CSV (por defecto activado)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Transformaciones para las imágenes: redimensionar, tensor, normalizar
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), # Redimensionar a 224*224
        transforms.ToTensor(), # Pasamos a tensor
        transforms.Normalize([0.5]*3, [0.5]*3) # Normalizar para que funcione bien con los modelos preentrenados
    ])

    dataset = Node21Dataset(CSV_PATH, IMAGES_DIR, transform)

    # Dividir dataset en train y test
    indices = list(range(len(dataset))) 
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

    # Subconjuntos de train y test
    train_subset = torch.utils.data.Subset(dataset, train_idx)
    test_subset = torch.utils.data.Subset(dataset, test_idx)

    # DataLoaders de train y test
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
    test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))

    model = get_model(args.model) # Obtener modelo pasado por parámetro

    model.to(device) # Tambiémn hay que movewr el modelo a la GPU
    # y ahora, a entrenar
    train_detection(model, train_loader, test_loader, device, args.output, args.save_partial, args.debug_intermedio, args.guardar_stats)

    # Guardar modelo final
    torch.save(model.state_dict(), args.output)
    print(f"Modelo guardado en {args.output}")

if __name__ == "__main__":
    main()