import os
import pandas as pd
from PIL import Image

CSV_PATH = "metadata_clean.csv"
IMAGES_DIR = "processed_images"
YOLO_LABELS_DIR = "labels_yolo_test3"

IMAGE_WIDTH = 1024
IMAGE_HEIGHT = 1024

os.makedirs(YOLO_LABELS_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df = df[df['label'] == 1] # solo nodulos

os.makedirs(YOLO_LABELS_DIR, exist_ok=True)

for img_name, group in df.groupby('img_name'):
    # Obtenemos el tamaño real de la imagen
    img_path = os.path.join(IMAGES_DIR, img_name)
    with Image.open(img_path) as img:
        orig_w, orig_h = img.size

    yolo_lines = []
    for _, row in group.iterrows():
        # Convertimos (x, y) de esquina superior izquierda a centro
        x_center = row['x'] + row['width'] / 2
        y_center = row['y'] + row['height'] / 2
        width = row['width']
        height = row['height']

        # Normalizamos
        x_center_norm = x_center / orig_w
        y_center_norm = y_center / orig_h
        width_norm = width / orig_w
        height_norm = height / orig_h
        yolo_line = f"0 {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}"
        yolo_lines.append(yolo_line)
    
    # Guardamos .txt
    txt_filename = os.path.splitext(img_name)[0] + '.txt'
    txt_path = os.path.join(YOLO_LABELS_DIR, txt_filename)
    with open(txt_path, 'w') as f:
        f.write('\n'.join(yolo_lines))

print("Archivos .txt YOLO creados en:", YOLO_LABELS_DIR)