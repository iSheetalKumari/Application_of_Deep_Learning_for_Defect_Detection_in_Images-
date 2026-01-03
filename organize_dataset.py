import os
import shutil
import random

# Paths
raw_data_dir = r"C:\Users\win11\Desktop\Tata_Steel\idc_detection\breast_histopathology_images\IDC_regular_ps50_idx5"
output_dir = "dataset"

# Train/Val/Test split ratio
train_split = 0.7
val_split = 0.15
test_split = 0.15

# Classes
classes = ["0", "1"]

# Create folders if not exist
for split in ["train", "val", "test"]:
    for cls in classes:
        os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

# Collect all images
all_images = []
for root, _, files in os.walk(raw_data_dir):
    for file in files:
        if file.endswith((".png", ".jpg", ".jpeg")):
            label = os.path.basename(root)   # folder name = "0" or "1"
            if label not in classes:
                continue
            all_images.append((os.path.join(root, file), label))

print(f" Total images found: {len(all_images)}")

# Shuffle
random.shuffle(all_images)

# Split
train_end = int(len(all_images) * train_split)
val_end = train_end + int(len(all_images) * val_split)

train_files = all_images[:train_end]
val_files = all_images[train_end:val_end]
test_files = all_images[val_end:]

# Function to copy
def copy_files(files, split):
    for src, label in files:
        dst = os.path.join(output_dir, split, label, os.path.basename(src))
        shutil.copy(src, dst)

# Copy files
copy_files(train_files, "train")
copy_files(val_files, "val")
copy_files(test_files, "test")

print(" Dataset successfully organized!")
