import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from model import SimpleCNN  

# Load the trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN()
model.load_state_dict(torch.load("idc_model.pth", map_location=device))
model.to(device)
model.eval()

# Define preprocessing (same as training transforms)
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Function to predict a single image
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)

    label = "IDC Present" if predicted.item() == 1 else "IDC Not Present"

    # Show and save image with prediction
    plt.imshow(image)
    plt.title(f"Prediction: {label}")
    plt.axis("off")
    plt.savefig("prediction_result.png")
    print("Prediction saved as prediction_result.png")

    return label

# Example usage
img_path = r"C:\Users\win11\Desktop\Tata_Steel\idc_detection\dataset\test\1\8863_idx5_x251_y1351_class0.png"
print(f"Prediction for {img_path}: {predict_image(img_path)}")
