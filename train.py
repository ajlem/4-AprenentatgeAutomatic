import os 
import argparse 

import pandas as pd 
from PIL import Image 

# PyTorch
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# MÉTRICAS Y ESTADÍSTICAS
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
import csv # para guardar en csv

# Modelos: CNN es una clase, el resto: VGG, ResNet, ViT se obtienen con get_model
from mis_modelos import CNN, get_model

# ---------- CONFIG ----------
IMAGES_DIR = "processed_images"
CSV_PATH = "metadata_clean.csv"
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
IMG_SIZE = 224
# ----------------------------

# Clase para gestionar el dataset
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

    def __getitem__(self, index):
        row = self.df.iloc[index] # A partir de indice sacar fila
        img_path = os.path.join(self.images_dir, row["img_name"]) # Ruta imagen
        label = torch.tensor(row["label"], dtype=torch.float32) # Etiqueta (0/1) --> tensor float32

        image = Image.open(img_path).convert("RGB") # Abrir imagen y convertir a RGB
        if self.transform: # Si hay transformaciones, aplicarlas
            image = self.transform(image)

        return image, label


def evaluate(model, dataloader, device):
    model.eval() 

    all_labels = [] # Etiquetas reales
    all_preds = [] # Etiquetas predichas
    all_probs = [] # Probabilidades predichas

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device) 
            labels = labels.to(device).unsqueeze(1) # Ajustar dimensiones

            outputs = model(imgs) 
            probs = torch.sigmoid(outputs) # Sigmoide --> Probabilidades
            preds = probs > 0.5 # Umbral 0.5 --> Etiquetas predichas

            # Guardar resultados, en este orden: etiquetas reales, etiquetas predichas, probabilidades predichas
            all_labels.extend(labels.cpu().numpy().flatten())
            all_preds.extend(preds.cpu().numpy().flatten())
            all_probs.extend(probs.cpu().numpy().flatten())

    # Métricas
    acc = accuracy_score(all_labels, all_preds) # Accuracy
    prec = precision_score(all_labels, all_preds) # Precision
    rec = recall_score(all_labels, all_preds) # Recall
    f1 = f1_score(all_labels, all_preds) # F1-score

    try:
        auc = roc_auc_score(all_labels, all_probs) # AUC
    except ValueError:
        auc = float('nan') 

    cm = confusion_matrix(all_labels, all_preds) # Matriz de confusión
    return acc, prec, rec, f1, auc, cm


def train(model, train_loader, test_loader, device, output_name, save_partial, debug_intermedio, guardar_stats=True):
    loss_fn = nn.BCEWithLogitsLoss() # Función de pérdida que debería ir bien para nuestro caso de clasificación binaria

    # Optimizador Adam solo para parámetros entrenables (los no congelados).
    # En el caso de nuestra CNN propia, todos son entrenables
    # En el caso de los modelos preentrenados, solo las capas finales
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR) 

    stats = []  # Lista para guardar estadísticas en cada epoch/época

    for epoch in range(EPOCHS): # Bucle de entrenamiento por épocas
        model.train() # Modo entrenamiento

        # Inicializar métricas de la época
        total_loss = 0
        total_correct = 0
        total_samples = 0

        # Bucle de entrenamiento principal (por batches)
        for batch_idx, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device) # mover a GPU
            labels = labels.to(device).unsqueeze(1) # Ajustar dimensiones de etiquetas

            optimizer.zero_grad() # Reiniciar gradientes
            outputs = model(imgs) # Forward pass
            loss = loss_fn(outputs, labels) # Calcular pérdida
            loss.backward() # Backpropagation
            optimizer.step() # Actualizar pesos

            # Actualizar métricas del batch
            total_loss += loss.item()
            preds = torch.sigmoid(outputs) > 0.5
            correct = (preds == labels).sum().item()
            batch_acc = correct / labels.size(0)
            total_correct += correct
            total_samples += labels.size(0)

            # Mensajes intermedios por batch si se ha activado el flag
            if debug_intermedio:
                print(f"Epoch {epoch+1}/{EPOCHS} - Batch {batch_idx+1}/{len(train_loader)} - Batch Loss: {loss.item():.4f} - Batch Acc: {batch_acc:.4f}")

        # Calculamos accuracy y loss en toda la época
        epoch_acc = total_correct / total_samples
        train_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_loss:.4f} - Train Acc: {epoch_acc:.4f}")

        # Validación. Métricas: accuracy, precision, recall, f1, AUC, confusion matrix
        acc, prec, rec, f1, auc, cm = evaluate(model, test_loader, device)
        print(f"Epoch {epoch+1}/{EPOCHS} - Test Acc: {acc:.4f} - Prec: {prec:.4f} - Rec: {rec:.4f} - F1: {f1:.4f} - AUC: {auc:.4f}")
        print(f"Confusion Matrix:\n{cm}")

        if guardar_stats:
            # Guardar estadísticas de la época
            stats.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": epoch_acc,
                "test_acc": acc,
                "test_prec": prec,
                "test_rec": rec,
                "test_f1": f1,
                "test_auc": auc,
                "conf_matrix": cm.tolist()
            })

            # Guardar estadísticas en CSV al final de cada época
            with open(f"{os.path.splitext(output_name)[0]}_stats.csv", "a", newline="") as f:
                writer = csv.writer(f)
                if epoch == 0:
                    writer.writerow([
                        "epoch", "train_loss", "train_acc", "test_acc", "test_prec", "test_rec", "test_f1", "test_auc", "conf_matrix"
                    ])
                stat = stats[-1]
                writer.writerow([
                    stat["epoch"], stat["train_loss"], stat["train_acc"],
                    stat["test_acc"], stat["test_prec"], stat["test_rec"],
                    stat["test_f1"], stat["test_auc"], stat["conf_matrix"]
                ])

        # Guardado parcial del modelo cada X epochs si está activado
        if save_partial > 0 and (epoch + 1) % save_partial == 0:
            partial_name = f"{os.path.splitext(output_name)[0]}_epoch{epoch+1}.pth"
            torch.save(model.state_dict(), partial_name)
            print(f"Modelo parcial guardado en {partial_name}")
            
def main():
    # Gestion de argumentos pasados por cmd
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["cnn", "vgg", "resnet", "vit"])
    parser.add_argument("--output", type=str, default="pesos.pth")
    parser.add_argument("--save_partial", type=int, default=0, help="Guardar modelo cada X epochs (0 para desactivar) (Por defecto 0)")
    parser.add_argument("--debug_intermedio", action="store_true", default=True, help="(Flag sin parámetros) Mostrar mensajes intermedios durante cada batch (por defecto activado)")
    parser.add_argument("--guardar_stats", action="store_true", default=True, help="(Flag sin parámetros) Guardar estadísticas de entrenamiento en CSV (por defecto activado)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Usar GPU
    
    # Transformaciones para entrenamiento
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), # Redimensionar a 224*224
        transforms.RandomHorizontalFlip(), # Flip horizontal aleatorio
        transforms.RandomRotation(10), # Rotación aleatoria de +-10 grados
        transforms.ColorJitter(brightness=0.1, contrast=0.1), # Ajuste aleatorio de brillo y contraste
        transforms.ToTensor(), # Pasamos a tensor
        transforms.Normalize([0.5]*3, [0.5]*3) # Normalizar los 3 canales con media 0.5 y desv estándar 0.5
    ])

    # Transformaciones para test
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), #224*224
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    dataset = Node21Dataset(CSV_PATH, IMAGES_DIR, transform=None) # Crear dataset sin transformaciones
    
    # Dividir dataset en train y test
    indices = list(range(len(dataset)))
    train_split, test_split = train_test_split(indices, test_size=0.2, random_state=42)

    # Subconjuntos de train y test
    train_subset = torch.utils.data.Subset(dataset, train_split)
    test_subset = torch.utils.data.Subset(dataset, test_split)

    # Aplicar transformaciones específicas a cada subset
    train_subset.dataset.transform = train_transform
    test_subset.dataset.transform = test_transform

    # DataLoaders de train y test
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False)

    if args.model == "cnn": # Seleccionar modelos según lo pasado en consola
        model = CNN()
    else:
        model = get_model(args.model)

    model.to(device) # Tambiémn hay que movewr el modelo a la GPU
    # y ahora, a entrenar
    train(model, train_loader, test_loader, device, args.output, args.save_partial, args.debug_intermedio, args.guardar_stats)

    # Guardar modelo final
    torch.save(model.state_dict(), args.output)
    print(f"Modelo guardado en {args.output}")


if __name__ == "__main__":
    main()
