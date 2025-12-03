# src/multimodal_model.py
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
from audio_model import AudioEncoder

class VideoEncoder(nn.Module):
    def __init__(self, hidden_size=256, embed_size=512):
        super().__init__()
        backbone = mobilenet_v2(weights="IMAGENET1K_V1")
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.lstm = nn.LSTM(input_size=1280, hidden_size=hidden_size, num_layers=2,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size*2, embed_size)

    def forward(self, x):
        # x [B, T, C, H, W]
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)
        feats = self.pool(self.features(x)).view(B, T, -1)  # [B, T, 1280]
        out, _ = self.lstm(feats)  # [B, T, hidden*2]
        pooled = out[:, -1, :]
        emb = self.fc(pooled)
        return emb  # [B, embed_size]

class MultimodalModel(nn.Module):
    def __init__(self, num_classes=4, vid_embed=512, aud_embed=512, fusion_size=512, hidden_size=128):
        super().__init__()
        self.video = VideoEncoder(embed_size=vid_embed)
        self.audio = AudioEncoder(embed_size=aud_embed, n_mels=64, use_panns=False)  # set use_panns True if available
        self.fusion = nn.Sequential(
            nn.Linear(vid_embed + aud_embed, fusion_size),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(fusion_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        # 4 heads, each head -> num_classes logits
        self.heads = nn.ModuleDict({
            "Engagement": nn.Linear(hidden_size, num_classes),
            "Boredom": nn.Linear(hidden_size, num_classes),
            "Confusion": nn.Linear(hidden_size, num_classes),
            "Frustration": nn.Linear(hidden_size, num_classes)
        })

    def forward(self, video_x, audio_x):
        # video_x: [B, T, C, H, W]; audio_x: [B, seq_len, n_mels]
        v = self.video(video_x)
        a = self.audio(audio_x)
        fused = torch.cat([v, a], dim=1)
        f = self.fusion(fused)
        outputs = {k: head(f) for k, head in self.heads.items()}
        # return list with order consistent to EMOTION_KEYS elsewhere
        return [outputs[k] for k in ["Engagement","Boredom","Confusion","Frustration"]]
