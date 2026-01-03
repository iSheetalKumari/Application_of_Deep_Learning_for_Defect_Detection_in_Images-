import os
import shutil
from model import SimpleCNN
from utils import predict_image
import torch

# Device and model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN()
model.load_state_dict(torch.load("idc_model.pth", map_location=device))
model.to(device)
model.eval()

# Paths
test_folder = r"dataset/test"
present_folder = os.path.join(test_folder, "IDC_Present")
not_present_folder = os.path.join(test_folder, "IDC_Not_Present")

os.makedirs(present_folder, exist_ok=True)
os.makedirs(not_present_folder, exist_ok=True)

# Loop through images
for root, dirs, files in os.walk(test_folder):
    for file in files:
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            img_path = os.path.join(root, file)
            label, conf = predict_image(model, img_path, device=device)
            
            if label == "IDC Present":
                shutil.move(img_path, os.path.join(present_folder, file))
            else:
                shutil.move(img_path, os.path.join(not_present_folder, file))

            print(f"{file}: {label} ({conf:.2f})")

print("All images organized successfully.")
