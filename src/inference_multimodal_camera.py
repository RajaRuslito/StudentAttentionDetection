import cv2
import torch
import torchaudio
import queue
import threading
import torch.nn.functional as F
from torchvision import transforms
from collections import deque
import soundfile as sf
from model import EngagementModel
from audio_model import SmallAudioCNN

# ============================================================
# CONFIG
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

seq_len = 32
class_names = ["Very Low", "Low", "High", "Very High"]

# Weighted fusion
W_VIS = 0.6
W_AUDIO = 0.4

# ============================================================
# LOAD VISUAL MODEL (Multitask)
# ============================================================
vis_model = EngagementModel(num_classes=4, hidden_size=256).to(device)
ckpt = torch.load("outputs/checkpoints/best_model.pth", map_location=device)
model_dict = vis_model.state_dict()
pretrained_dict = {k: v for k, v in ckpt["model_state_dict"].items() if k in model_dict}
model_dict.update(pretrained_dict)
vis_model.load_state_dict(model_dict)
vis_model.eval()

# ============================================================
# LOAD AUDIO MODEL
# ============================================================
audio_model = SmallAudioCNN().to(device)
audio_model.load_state_dict(torch.load("outputs/checkpoints/audio_best.pth", map_location=device))
audio_model.eval()

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000, n_fft=1024, hop_length=512, n_mels=64
).to(device)

ravdess_labels = [
    "Neutral","Calm","Happy","Sad","Angry","Fearful","Disgust","Surprised"
]

# Map audio emotion → engagement class index
audio_to_eng = {
    "Neutral": 1,
    "Calm": 1,
    "Sad": 1,
    "Happy": 2,
    "Disgust": 2,
    "Angry": 3,
    "Fearful": 3,
    "Surprised": 3,
}

# ============================================================
# TRANSFORMS & FACE DETECTOR
# ============================================================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

face_det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

frame_buffer = deque(maxlen=seq_len)
pred_buffer = deque(maxlen=10)

# ============================================================
# AUDIO RECORD THREAD (NON-BLOCKING)
# ============================================================
audio_queue = queue.Queue()

def audio_worker():
    import sounddevice as sd
    while True:
        wav = sd.rec(int(0.6 * 16000), samplerate=16000, channels=1)
        sd.wait()
        audio_queue.put(wav.copy())

threading.Thread(target=audio_worker, daemon=True).start()

# ============================================================
# AUDIO PREDICTOR
# ============================================================
def predict_audio_from_array(wav):
    wav = wav.squeeze()

    # Convert ke tensor
    wav_t = torch.tensor(wav, dtype=torch.float32)
    if wav_t.ndim > 1:
        wav_t = wav_t.mean(dim=1)

    # Mel
    wav_t = wav_t.unsqueeze(0).unsqueeze(0).to(device)
    mel = mel_transform(wav_t)

    with torch.no_grad():
        logits = audio_model(mel)
        probs = F.softmax(logits, dim=1)[0]

    idx = probs.argmax().item()
    emotion = ravdess_labels[idx]
    mapped = audio_to_eng[emotion]

    audio_prob = torch.zeros(4).to(device)
    audio_prob[mapped] = 1

    return audio_prob, emotion

# ============================================================
# OPEN WEBCAM
# ============================================================
cap = cv2.VideoCapture(0)
import time
last_audio_time = 0
last_audio_prob = torch.zeros(4).to(device)
last_audio_emotion = "None"

if not cap.isOpened():
    print("ERROR: Webcam gagal dibuka")
    exit()

print("Multimodal Webcam aktif. Tekan 'q' untuk keluar.")

with torch.no_grad():
    while True:
        
        ret, frame = cap.read()
        if not ret: break

        # ---------------- VISUAL PIPELINE ----------------
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_det.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            x,y,w,h = faces[0]
            face = frame[y:y+h, x:x+w]
            img = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        img_t = transform(img)
        frame_buffer.append(img_t)

        vis_probs = torch.zeros(4).to(device)

        if len(frame_buffer) == seq_len:
            seq = torch.stack(list(frame_buffer), dim=0).unsqueeze(0).to(device)
            outputs = vis_model(seq)

            # engagement output index = 0
            logits_eng = outputs[0]
            vis_probs = F.softmax(logits_eng, dim=1)[0]

        # ---------------- AUDIO PIPELINE ----------------
        if time.time() - last_audio_time > 1.2 and not audio_queue.empty():
            wav = audio_queue.get()
            last_audio_prob, last_audio_emotion = predict_audio_from_array(wav)
            last_audio_time = time.time()


        # ---------------- FUSION ----------------
        fused = W_VIS * vis_probs + W_AUDIO * last_audio_prob
        pred = fused.argmax().item()
        conf = fused[pred].item()

        pred_buffer.append(pred)
        smooth_pred = max(set(pred_buffer), key=pred_buffer.count)

        label = class_names[smooth_pred]
        color = (0,255,0) if label in ["High","Very High"] else (0,0,255)

        cv2.putText(frame, f"Engagement: {label} ({conf*100:.1f}%)",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        cv2.putText(frame, f"Audio Emotion: {last_audio_emotion}",
            (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        # Visual probabilities
        y0 = 80
        for i, cls in enumerate(class_names):
            cv2.putText(frame, f"{cls}: {vis_probs[i].item()*100:.1f}%",
                        (20, y0 + i*30), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
            
        for i, val in enumerate(last_audio_prob):
            cv2.putText(frame, f"A{i}: {val*100:.1f}%",
                        (20, 270 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        cv2.imshow("Multimodal Fusion Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
print("Webcam ditutup.")
