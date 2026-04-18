import os
import random
import shutil
from pathlib import Path

random.seed(42)

SOURCE_DIR = "PlantVillage"
TARGET_DIR = "dataset"

train_ratio = 0.7
val_ratio = 0.15

classes = os.listdir(SOURCE_DIR)

for cls in classes:

    class_path = os.path.join(SOURCE_DIR, cls)
    images = os.listdir(class_path)

    random.shuffle(images)

    total = len(images)

    train_end = int(train_ratio * total)
    val_end = int((train_ratio + val_ratio) * total)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in splits.items():

        dest_dir = os.path.join(TARGET_DIR, split, cls)
        os.makedirs(dest_dir, exist_ok=True)

        for f in files:
            src = os.path.join(class_path, f)
            dst = os.path.join(dest_dir, f)
            shutil.copy(src, dst)

print("PlantVillage dataset successfully structured!")