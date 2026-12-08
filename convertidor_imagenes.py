import os
from glob import glob
#import opencxr
import numpy as np
from PIL import Image
import SimpleITK as sitk  

# Variable global para limitar el número de archivos a convertir (esto está aquí para probar que funciona sin convertir las +4000 imágenes)
NUM_ARCHIVOS = 0  # Dejar a 0 para que procese todos los archivos. 

# Directorios de entrada y salida (tenemos las carpetas en el mismo nivel que este script, así que cogemos: "cxr_images/proccessed_data/images" y lo sacamos en "processed_images/")
INPUT_DIR = os.path.join("cxr_images", "proccessed_data", "images")
OUTPUT_DIR = "processed_images"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Buscar archivos .mha
mha_files = sorted(glob(os.path.join(INPUT_DIR, "*.mha")))

if NUM_ARCHIVOS > 0: # Limitar número de archivos si se ha especificado
    mha_files = mha_files[:NUM_ARCHIVOS]

for mha_path in mha_files:
    # Leer imagen mha usando SimpleITK
    img_sitk = sitk.ReadImage(mha_path)
    img_np = sitk.GetArrayFromImage(img_sitk)
    if img_np.ndim == 3:
        img_np = img_np[0]  # Asegura que sea 2D

    img_np = img_np.astype(np.float32)  # Asegura tipo float para normalización

    # Debug: imprime valores mínimo y máximo
    print(f"{mha_path}: min={img_np.min()}, max={img_np.max()}")

    rango = np.ptp(img_np)
    if rango == 0:
        img_norm = np.full(img_np.shape, 128, dtype=np.uint8)
    else:
        img_norm = (255 * (img_np - np.min(img_np)) / rango).astype(np.uint8) # Normalización a 0-255 para que se vea bien

    # Guardar como PNG
    base_name = os.path.splitext(os.path.basename(mha_path))[0]
    png_path = os.path.join(OUTPUT_DIR, f"{base_name}.png")
    Image.fromarray(img_norm).save(png_path)
