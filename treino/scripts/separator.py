import os
import shutil
import random

# Parâmetros
src_images = "datasets_balanced/images"
src_labels = "datasets_balanced/labels"
train_ratio = 0.8

image_files = [f for f in os.listdir(src_images) if f.endswith(".jpg") or f.endswith(".png")]
random.shuffle(image_files)
split = int(len(image_files) * train_ratio)
train_files = image_files[:split]
val_files = image_files[split:]

for folder in ["images/train", "images/val", "labels/train", "labels/val"]:
    os.makedirs(f"dataset/{folder}", exist_ok=True)

for f in train_files:
    shutil.copy(f"{src_images}/{f}", f"dataset/images/train/{f}")
    shutil.copy(f"{src_labels}/{f.replace('.jpg', '.txt').replace('.png', '.txt')}", f"dataset/labels/train/{f.replace('.jpg', '.txt').replace('.png', '.txt')}")

for f in val_files:
    shutil.copy(f"{src_images}/{f}", f"dataset/images/val/{f}")
    shutil.copy(f"{src_labels}/{f.replace('.jpg', '.txt').replace('.png', '.txt')}", f"dataset/labels/val/{f.replace('.jpg', '.txt').replace('.png', '.txt')}")
