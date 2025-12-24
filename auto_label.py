import os
from PIL import Image
import shutil

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
SIZE = (448, 448)

os.makedirs(f"{OUT_DIR}/good", exist_ok=True)
os.makedirs(f"{OUT_DIR}/bad", exist_ok=True)

for label in ["good", "bad"]:
    label_path = os.path.join(RAW_DIR, label)
    if not os.path.exists(label_path):
        continue

    for root, _, files in os.walk(label_path):
        for f in files:
            if f.lower().endswith((".jpg", ".png", ".jpeg")):
                src = os.path.join(root, f)
                dst = os.path.join(OUT_DIR, label, f"{label}_{f}")

                try:
                    img = Image.open(src).convert("RGB")
                    img = img.resize(SIZE)
                    img.save(dst, "JPEG", quality=95)
                except:
                    pass
