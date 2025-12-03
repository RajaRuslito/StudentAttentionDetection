import os
import glob
import torch
import os
os.environ["TORCHAUDIO_USE_CODEC"] = "0"
import torchaudio
# torchaudio.set_audio_backend("soundfile")
from torch.utils.data import Dataset
import soundfile as sf

class RAVDESSDataset(Dataset):
    def __init__(self, root="data/RAVDESS", sr=16000, n_mels=64, augment=False):
        self.root = root
        self.sr = sr
        self.n_mels = n_mels
        self.augment = augment

        self.files = glob.glob(os.path.join(root, "**", "*.wav"), recursive=True)

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr,
            n_fft=1024,
            hop_length=256,
            n_mels=n_mels
        )

        self.db_transform = torchaudio.transforms.AmplitudeToDB()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        wav_path = self.files[idx]
        wav, sr = sf.read(wav_path)

        if wav.ndim == 2:    
            wav = wav.mean(axis=1)
            
        wav = torch.tensor(wav, dtype=torch.float32).unsqueeze(0)

        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)

        mel = self.mel_transform(wav)
        mel = self.db_transform(mel)

        max_len = 300   # bebas, misal 300 frame (~4–5 detik)

        T = mel.size(-1)
        if T < max_len:
            mel = torch.nn.functional.pad(mel, (0, max_len - T))
        else:
            mel = mel[:, :, :max_len]

        mel = (mel - mel.mean()) / (mel.std() + 1e-5)  # normalize

        filename = os.path.basename(wav_path)
        emotion = int(filename.split("-")[2]) - 1  # RAVDESS convention

        return mel, torch.tensor(emotion, dtype=torch.long)
