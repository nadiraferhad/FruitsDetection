import fiftyone as fo
import fiftyone.zoo as foz
import shutil
import os
import random

# Step 1: Download dataset
dataset = foz.load_zoo_dataset(
    "open-images-v7",
    split="train",
    label_types=["detections"],
    classes=["Apple", "Banana", "Orange", "Mango"],
    max_samples=200
)

print("Dataset downloaded!")

# Step 2: Export ALL data (no split yet)
dataset.export(
    export_dir="dataset_full",
    dataset_type=fo.types.YOLOv5Dataset   # ✅ FIXED HERE
)

print("Exported full dataset!")

# Step 3: Create YOLO folders
os.makedirs("dataset/images/train", exist_ok=True)
os.makedirs("dataset/images/val", exist_ok=True)
os.makedirs("dataset/labels/train", exist_ok=True)
os.makedirs("dataset/labels/val", exist_ok=True)

# Step 4: Read files
image_dir = "dataset_full/images"
label_dir = "dataset_full/labels"

images = [f for f in os.listdir(image_dir) if f.endswith((".jpg", ".png"))]
random.shuffle(images)

# Split 80-20
split_idx = int(0.8 * len(images))
train_images = images[:split_idx]
val_images = images[split_idx:]

# Step 5: Move TRAIN
for img in train_images:
    shutil.copy(os.path.join(image_dir, img), f"dataset/images/train/{img}")

    label = img.rsplit(".", 1)[0] + ".txt"
    label_path = os.path.join(label_dir, label)

    if os.path.exists(label_path):
        shutil.copy(label_path, f"dataset/labels/train/{label}")

# Step 6: Move VAL
for img in val_images:
    shutil.copy(os.path.join(image_dir, img), f"dataset/images/val/{img}")

    label = img.rsplit(".", 1)[0] + ".txt"
    label_path = os.path.join(label_dir, label)

    if os.path.exists(label_path):
        shutil.copy(label_path, f"dataset/labels/val/{label}")

print("Dataset split successfully!")