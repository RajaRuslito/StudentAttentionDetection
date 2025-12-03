import os
os.environ["TORCHAUDIO_USE_CODEC"] = "0"

import torchaudio
# torchaudio.set_audio_backend("soundfile")
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm
from audio_dataset import RAVDESSDataset
from audio_model import SmallAudioCNN

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = RAVDESSDataset(root="../data/RAVDESS")
loader = DataLoader(dataset, batch_size=16, shuffle=True)

model = SmallAudioCNN().to(device)
optimizer = Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

best_acc = 0

for epoch in range(30):
    model.train()
    correct = 0
    total = 0

    for mel, label in tqdm(loader):
        mel = mel.to(device)
        label = label.to(device)

        optimizer.zero_grad()
        out = model(mel)
        loss = criterion(out, label)
        loss.backward()
        optimizer.step()

        pred = out.argmax(1)
        correct += (pred == label).sum().item()
        total += label.size(0)

    acc = 100 * correct / total
    print(f"Epoch {epoch+1} | Acc: {acc:.2f}%")

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), "outputs/checkpoints/audio_best.pth")
        print("Saved best model!")
