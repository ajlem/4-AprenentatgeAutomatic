import pandas as pd

df = pd.read_csv("metadata.csv")

# Cambiar .mha a .png
df["img_name"] = df["img_name"].str.replace(".mha", ".png", regex=False)

# Guardar el nuevo CSV
df.to_csv("metadata_clean.csv", index=False)

print("metadata_clean.csv creado con nombres de imágenes .png.") # y... ya.