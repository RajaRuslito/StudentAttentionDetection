import torch
import torchaudio
from audio_model import SmallAudioCNN
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = SmallAudioCNN().to(device)
model.load_state_dict(torch.load("outputs/checkpoints/audio_best.pth", map_location=device))
model.eval()

# same mel config as dataset
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000,
    n_fft=1024,
    hop_length=512,
    n_mels=64,
)

class_names = [
    "Neutral",
    "Calm",
    "Happy",
    "Sad",
    "Angry",
    "Fearful",
    "Disgust",
    "Surprised",
]

def predict_audio(path):
    wav, sr = torchaudio.load(path)

    # resample to 16k
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)

    mel = mel_transform(wav).unsqueeze(0).to(device)  # [1, 1, Mel, Time]

    with torch.no_grad():
        logits = model(mel)
        probs = F.softmax(logits, dim=1)

    conf, pred = torch.max(probs, dim=1)
    return class_names[pred.item()], conf.item(), probs.cpu()


if __name__ == "__main__":
    audio_path = "test.wav"
    label, conf, probs = predict_audio(audio_path)

    print("Prediction:", label)
    print(f"Confidence: {conf*100:.2f}%")
    print("Full probabilities:")
    print(probs)
