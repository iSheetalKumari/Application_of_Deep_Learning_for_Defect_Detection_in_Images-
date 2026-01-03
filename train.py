import torch
import torch.nn as nn
import torch.optim as optim
from model import SimpleCNN
from utils import get_dataloaders
import matplotlib.pyplot as plt

def train():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load Data
    train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset = get_dataloaders("dataset", batch_size=32)

    # Compute class weights for imbalance
    num_class0 = sum([1 for _, label in train_dataset if label == 0])
    num_class1 = sum([1 for _, label in train_dataset if label == 1])
    total = num_class0 + num_class1
    class_weights = torch.tensor([total/num_class0, total/num_class1]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Model and optimizer
    model = SimpleCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # History for plotting
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    # Training Loop
    epochs = 10
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = 100 * correct / total
        train_losses.append(running_loss / len(train_loader))
        train_accuracies.append(train_acc)

        # Validation
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = outputs.argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = 100 * correct / total
        val_losses.append(val_loss / len(val_loader))
        val_accuracies.append(val_acc)

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Loss: {train_losses[-1]:.4f}, Train Acc: {train_acc:.2f}% "
              f"Val Loss: {val_losses[-1]:.4f}, Val Acc: {val_acc:.2f}%")

    # Save trained model
    torch.save(model.state_dict(), "idc_model.pth")
    print("Model saved as idc_model.pth")

    # ---- Plot Loss and Accuracy ----
    plt.figure(figsize=(12,5))

    # Loss plot
    plt.subplot(1,2,1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()

    # Accuracy plot
    plt.subplot(1,2,2)
    plt.plot(train_accuracies, label="Train Acc")
    plt.plot(val_accuracies, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Curve")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png")  # saves graph as image
    plt.show()

if __name__ == "__main__":
    train()
