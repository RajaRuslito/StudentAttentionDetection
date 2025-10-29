import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.nn import CrossEntropyLoss
from torch.cuda.amp import GradScaler
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

from model import EngagementModel
from dataset import DaiseeDataset


def evaluate(model, loader, device):
    model.eval()
    correct, total, running_loss = 0, 0, 0
    criterion = CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast('cuda'):
                logits = model(x)
                loss = criterion(logits, y)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            running_loss += loss.item() * x.size(0)
    avg_loss = running_loss / len(loader.dataset)
    return correct / total if total > 0 else 0.0, avg_loss


def train(
    epochs=60,
    batch_size=8,
    lr=3e-4,
    seq_len=32,
    device=None,
    checkpoint_dir="outputs/checkpoints_balanced",
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # === Dataset ===
    train_csv = "../data/DAiSEE/Labels/TrainLabels.csv"
    val_csv = "../data/DAiSEE/Labels/ValidationLabels.csv"
    train_ds = DaiseeDataset(split="Train", label_csv=train_csv, seq_len=seq_len)
    val_ds = DaiseeDataset(split="Validation", label_csv=val_csv, seq_len=seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # === Class Weights ===
    labels = pd.read_csv(train_csv)["Engagement"].values
    class_weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    print(f"Class Weights: {class_weights}")

    # === Model ===
    model = EngagementModel(num_classes=4, hidden_size=256, dropout=0.5).to(device)
    criterion = CrossEntropyLoss(weight=weights)
    optimizer = Adam(model.parameters(), lr=lr)
    scaler = GradScaler()

    best_val_acc = 0.0
    train_losses, train_accuracies, val_accuracies, val_losses = [], [], [], []

    # === Training Loop ===
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * x.size(0)
            _, predicted = torch.max(logits.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()

            avg_loss = running_loss / total
            pbar.set_postfix(loss=avg_loss)

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = 100 * correct / total

        val_acc, val_loss = evaluate(model, val_loader, device)
        val_acc *= 100

        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        val_losses.append(val_loss)

        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        # === Save Best Model ===
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
            }, os.path.join(checkpoint_dir, "best_model.pth"))
            print(f"✅ Saved new best model (val_acc={val_acc:.2f}%)")

    # === Visualization ===
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss", color="red")
    plt.plot(val_losses, label="Val Loss", color="orange")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label="Train Acc", color="green")
    plt.plot(val_accuracies, label="Val Acc", color="blue")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(checkpoint_dir, "training_log.png"))
    plt.show()

    print(f"🎯 Training finished. Best val acc: {best_val_acc:.2f}%")


if __name__ == "__main__":
    train()
