import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.nn import CrossEntropyLoss
from torch.cuda.amp import GradScaler
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import EngagementModel
from dataset import DaiseeDataset


# --- Kita pilih 1 urutan emosi dan pakai itu konsisten di seluruh kode ---
EMOTION_KEYS = ["Engagement", "Boredom", "Confusion", "Frustration"]


def evaluate(model, loader, device):
    model.eval()
    criterion = CrossEntropyLoss()

    # total benar & total sampel per emotion (ordered same as EMOTION_KEYS)
    total_correct = [0 for _ in EMOTION_KEYS]
    total_count = [0 for _ in EMOTION_KEYS]
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for x, label_dict in loader:
            x = x.to(device)
            # ambil label sesuai urutan EMOTION_KEYS
            ys = [label_dict[k].to(device) for k in EMOTION_KEYS]

            with torch.amp.autocast('cuda'):
                outputs = model(x)  # model harus return list/tuple with same order as EMOTION_KEYS
                # outputs[i] dan ys[i] aligned
                losses = []
                for i in range(len(EMOTION_KEYS)):
                    loss_i = criterion(outputs[i], ys[i])
                    losses.append(loss_i)
                    preds = outputs[i].argmax(dim=1)
                    total_correct[i] += (preds == ys[i]).sum().item()
                    total_count[i] += ys[i].size(0)

                total_loss += sum([l.item() for l in losses]) / len(losses)
                num_batches += 1

    # akurasi per emotion, returned as list in EMOTION_KEYS order
    accuracies = [100.0 * total_correct[i] / total_count[i] if total_count[i] > 0 else 0.0
                  for i in range(len(EMOTION_KEYS))]
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return accuracies, avg_loss


def train(
    epochs=60,
    batch_size=8,
    lr=3e-4,
    seq_len=32,
    device=None,
    checkpoint_dir="outputs/checkpoints_multitask",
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

    # === Model ===
    model = EngagementModel(num_classes=4, hidden_size=256, dropout=0.5).to(device)
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler()  # silencing futurewarning is optional; this works

    best_val_acc = 0.0
    train_losses, val_losses = [], []
    val_accuracies_all = []

    # === Training Loop ===
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for x, label_dict in pbar:
            x = x.to(device)
            # pastikan ambil label sesuai urutan EMOTION_KEYS
            ys = [label_dict[k].to(device) for k in EMOTION_KEYS]

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(x)
                # outputs must be list/tuple with same order as EMOTION_KEYS
                losses = [criterion(outputs[i], ys[i]) for i in range(len(EMOTION_KEYS))]
                loss = sum(losses) / len(losses)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * x.size(0)
            pbar.set_postfix(loss=loss.item())

        train_loss = running_loss / len(train_loader.dataset)
        val_accuracies, val_loss = evaluate(model, val_loader, device)
        avg_val_acc = np.mean(val_accuracies)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies_all.append(val_accuracies)

        # print in EMOTION_KEYS order
        acc_str = " | ".join([f"{k}={val_accuracies[i]:.2f}%" for i, k in enumerate(EMOTION_KEYS)])
        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print("Validation Accuracies:", acc_str)

        # === Save Best Model (based on average val acc across tasks) ===
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": avg_val_acc,
            }, os.path.join(checkpoint_dir, "best_model.pth"))
            print(f"✅ Saved new best model (avg_val_acc={avg_val_acc:.2f}%)")

    # === Visualization ===
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss (Multi-task)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(checkpoint_dir, "training_log_multitask.png"))
    plt.show()

    print(f"Training finished. Best average val acc: {best_val_acc:.2f}%")


if __name__ == "__main__":
    train()
