import os
os.environ["TORCHAUDIO_USE_CODEC"] = "0"

import matplotlib.pyplot as plt
import torchaudio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import Adam
from tqdm import tqdm

from audio_dataset import RAVDESSDataset
from audio_model import SmallAudioCNN


device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# Dataset + Train/Val split (80/20)
# ============================================================
dataset = RAVDESSDataset(root="../data/RAVDESS")
train_len = int(0.8 * len(dataset))
val_len = len(dataset) - train_len

train_ds, val_ds = random_split(dataset, [train_len, val_len])

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

# ============================================================
# Model + Optimizer
# ============================================================
model = SmallAudioCNN().to(device)
optimizer = Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

best_val_acc = 0

# For visualization
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

# ============================================================
# Training Loop
# ============================================================
for epoch in range(30):
    model.train()
    correct = 0
    total = 0
    running_loss = 0

    for mel, label in tqdm(train_loader, desc=f"Epoch {epoch+1}/30"):
        mel = mel.to(device)
        label = label.to(device)

        optimizer.zero_grad()
        out = model(mel)
        loss = criterion(out, label)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * mel.size(0)

        pred = out.argmax(1)
        correct += (pred == label).sum().item()
        total += label.size(0)

    train_acc = 100 * correct / total
    train_loss = running_loss / total

    # ============================================================
    # Validation
    # ============================================================
    model.eval()
    val_correct = 0
    val_total = 0
    val_running_loss = 0

    with torch.no_grad():
        for mel, label in val_loader:
            mel = mel.to(device)
            label = label.to(device)

            out = model(mel)
            loss = criterion(out, label)

            val_running_loss += loss.item() * mel.size(0)

            pred = out.argmax(1)
            val_correct += (pred == label).sum().item()
            val_total += label.size(0)

    val_acc = 100 * val_correct / val_total
    val_loss = val_running_loss / val_total

    # ============================================================
    # Logging
    # ============================================================
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(f"Epoch {epoch+1} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        os.makedirs("outputs/checkpoints", exist_ok=True)
        torch.save(model.state_dict(), "outputs/checkpoints/audio_best.pth")
        print("Saved best model!")

# ============================================================
# Visualization
# ============================================================
plt.figure(figsize=(12, 5))

# Loss Plot
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss", color="red")
plt.plot(val_losses, label="Val Loss", color="orange")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

# Accuracy Plot
plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label="Train Acc", color="green")
plt.plot(val_accuracies, label="Val Acc", color="blue")
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()

plt.tight_layout()
os.makedirs("outputs/plots", exist_ok=True)
plt.savefig("outputs/plots/audio_training_log.png")
plt.show()

print(f"Training finished. Best val acc: {best_val_acc:.2f}%")
