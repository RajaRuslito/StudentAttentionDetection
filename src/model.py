import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

class EngagementModel(nn.Module):
    def __init__(self, num_classes=4, hidden_size=256, dropout=0.5):
        super().__init__()
        backbone = mobilenet_v2(weights="IMAGENET1K_V1")
        self.feature_extractor = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.lstm = nn.LSTM(
            input_size=1280,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        # Empat head untuk empat emosi
        self.head_boredom = nn.Linear(hidden_size * 2, num_classes)
        self.head_engagement = nn.Linear(hidden_size * 2, num_classes)
        self.head_confusion = nn.Linear(hidden_size * 2, num_classes)
        self.head_frustration = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.feature_extractor(x)
        feats = self.pool(feats).view(B, T, -1)

        out, _ = self.lstm(feats)
        out = out[:, -1, :]

        # Urutan output: [Engagement, Boredom, Confusion, Frustration]
        boredom = self.head_boredom(out)
        engagement = self.head_engagement(out)
        confusion = self.head_confusion(out)
        frustration = self.head_frustration(out)

        # Return sebagai list biar bisa diakses via index (outputs[0], outputs[1], dst.)
        return [engagement, boredom, confusion, frustration]
