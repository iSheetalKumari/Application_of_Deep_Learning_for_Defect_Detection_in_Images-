import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image

# -----------------------------
# Dataloaders for training, validation, testing
# -----------------------------
def get_dataloaders(data_dir="dataset", batch_size=32, img_size=128):
    """
    Returns PyTorch DataLoaders and datasets for train, val, test.
    """
    transform = {
        "train": transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        "val": transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        "test": transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    }

    train_dataset = datasets.ImageFolder(root=f"{data_dir}/train", transform=transform["train"])
    val_dataset   = datasets.ImageFolder(root=f"{data_dir}/val", transform=transform["val"])
    test_dataset  = datasets.ImageFolder(root=f"{data_dir}/test", transform=transform["test"])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset


# -----------------------------
# Single image preprocessing for inference
# -----------------------------
def preprocess_image(image_path, img_size=128, device="cpu"):
    """
    Loads and preprocesses a single image for prediction.
    Returns a tensor of shape [1, C, H, W] on the specified device.
    """
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)  # add batch dimension
    return image.to(device)


# -----------------------------
# Predict single image
# -----------------------------
def predict_image(model, image_path, device="cpu", class_names=["IDC Not Present", "IDC Present"]):
    """
    Predicts the class of a single image.
    Returns predicted label and probability.
    """
    model.eval()  # make sure model is in eval mode
    image = preprocess_image(image_path, device=device)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)
        label = class_names[pred.item()]
    return label, conf.item()
