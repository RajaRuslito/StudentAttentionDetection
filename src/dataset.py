import os
import glob
import cv2
import torch
from torch.utils.data import Dataset
import pandas as pd
from torchvision import transforms

class DaiseeDataset(Dataset):
    def __init__(self, split="Train", root="../data/processed", label_csv="../data/DAiSEE/Labels/TrainLabels.csv", seq_len=32):
        self.seq_len = seq_len
        self.root = os.path.join(root, split)
        df = pd.read_csv(label_csv)
        df.columns = df.columns.str.strip() 

        # Ambil kolom untuk 4 emosi
        self.samples = []
        for _, row in df.iterrows():
            vid = str(row["ClipID"]).split(".")[0]
            labels = {
                "Boredom": int(row["Boredom"]),
                "Engagement": int(row["Engagement"]),
                "Confusion": int(row["Confusion"]),
                "Frustration": int(row["Frustration"])
            }
            frames = sorted(glob.glob(os.path.join(self.root, f"*{vid}", "*.jpg")))
            if len(frames) >= seq_len:
                self.samples.append((frames[:seq_len], labels))

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224, 224)),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frames, labels = self.samples[idx]
        imgs = []
        for f in frames:
            img = cv2.imread(f)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            imgs.append(self.transform(img))
        imgs = torch.stack(imgs)  # [T, C, H, W]

        # Kembalikan semua label sebagai tensor
        label_tensors = {k: torch.tensor(v, dtype=torch.long) for k, v in labels.items()}
        return imgs, label_tensors
