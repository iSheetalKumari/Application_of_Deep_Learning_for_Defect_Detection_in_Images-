import os
import csv
import torch
from model import SimpleCNN
from utils import predict_image

# -----------------------------
# Configuration
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN()
model.load_state_dict(torch.load("idc_model.pth", map_location=device))
model.to(device)
model.eval()

test_folder = r"C:\Users\win11\Desktop\Tata_Steel\idc_detection\dataset\test"
output_csv = r"C:\Users\win11\Desktop\Tata_Steel\idc_detection\test_predictions.csv"

# -----------------------------
# Collect all image paths
# -----------------------------
image_paths = []
for root, dirs, files in os.walk(test_folder):
    for file in files:
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            image_paths.append(os.path.join(root, file))

# -----------------------------
# Predict and save results
# -----------------------------
with open(output_csv, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "predicted_label", "confidence"])

    for img_path in image_paths:
        label, conf = predict_image(model, img_path, device=device)
        writer.writerow([img_path, label, round(conf, 4)])
        print(f"Predicted: {label} ({conf:.2f}) -> {img_path}")

print(f"\nAll predictions saved to {output_csv}")
