import cv2
import torch
from torchvision import transforms
from collections import deque
from model import EngagementModel  # model dari training multitask

# --- Konfigurasi ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 4
class_names = ['Very Low', 'Low', 'High', 'Very High']
seq_len = 32  # sesuai DAiSEE

# --- Load model ---
model = EngagementModel(num_classes=num_classes, hidden_size=256).to(device)
checkpoint = torch.load("outputs/checkpoints_multitask/best_model.pth", map_location=device, weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# --- Transformasi gambar ---
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- Face detector ---
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# --- Buffer frame & prediksi ---
frame_buffer = deque(maxlen=seq_len)
pred_buffer = deque(maxlen=10)  # smoothing hasil prediksi

# --- Open webcam ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Kamera tidak bisa dibuka.")
    exit()

print("Webcam aktif. Tekan 'q' untuk keluar.")

with torch.no_grad():
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame dari kamera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        if len(faces) > 0:
            (x, y, w, h) = faces[0]  # ambil wajah pertama
            face = frame[y:y+h, x:x+w]
            img_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        img_tensor = transform(img_rgb)
        frame_buffer.append(img_tensor)

        # Inference hanya kalau buffer sudah penuh
        if len(frame_buffer) == seq_len:
            seq_tensor = torch.stack(list(frame_buffer), dim=0).unsqueeze(0).to(device)  # [1, T, C, H, W]

            # Model multitask -> list of 4 outputs (logits)
            outputs = model(seq_tensor)

            # --- ambil task utama: Engagement ---
            engagement_logits = outputs[0]  # index 0 = "Engagement"
            probs = torch.softmax(engagement_logits, dim=1)
            conf, pred = torch.max(probs, 1)

            pred_label = class_names[pred.item()]
            conf_value = conf.item()

            pred_buffer.append(pred_label)
            smoothed_label = max(set(pred_buffer), key=pred_buffer.count)

            # --- Overlay hasil utama ---
            color = (0, 255, 0) if smoothed_label in ["High", "Very High"] else (0, 0, 255)
            text = f"{smoothed_label} ({conf_value*100:.1f}%)"
            cv2.putText(frame, text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

            # --- Tampilkan probabilitas setiap kelas engagement ---
            for i, cls in enumerate(class_names):
                prob = probs[0][i].item() * 100
                cv2.putText(frame, f"{cls}: {prob:.1f}%", (20, 80 + i*30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # --- Tampilkan task lain opsional ---
            other_tasks = ["Boredom", "Confusion", "Frustration"]
            for t_idx, t_name in enumerate(other_tasks, start=1):
                logits = outputs[t_idx]
                probs_t = torch.softmax(logits, dim=1)
                pred_t = torch.argmax(probs_t, 1)
                pred_label_t = class_names[pred_t.item()]
                conf_t = probs_t[0][pred_t.item()].item() * 100

                cv2.putText(frame, f"{t_name}: {pred_label_t} ({conf_t:.1f}%)",
                            (300, 40 + t_idx*30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # --- Show frame ---
        cv2.imshow("Multitask Emotion Detection (Press 'q' to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Webcam ditutup.")
