import torch
import torch.nn as nn
import os
os.environ["TORCHAUDIO_USE_CODEC"] = "0"

class SmallAudioCNN(nn.Module):
    def __init__(self, n_mels=64, hidden_size=256, num_classes=8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d((2,2)),

            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d((2,2)),

            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )

        self.fc = nn.Linear(64, hidden_size)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x = [B, 1, n_mels, T]
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return self.head(x)
