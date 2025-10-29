# src/extract_frames.py
import os
import cv2

def extract_frames(fps=5):
    input_root = os.path.join(os.path.dirname(os.getcwd()), 'data', 'DAiSEE', 'DataSet')
    output_root = os.path.join(os.path.dirname(os.getcwd()), 'data', 'processed')
    splits = ['Train', 'Validation', 'Test']
    for split in splits:
        split_dir = os.path.join(input_root, split)
        if not os.path.isdir(split_dir):
            print(f"[SKIP] Folder not found: {split_dir}")
            continue
        print(f"\n=== Processing {split} ===")
        for root, _, files in os.walk(split_dir):
            for file in files:
                if not file.lower().endswith(('.mp4', '.avi', '.mov')):
                    continue
                video_path = os.path.join(root, file)
                rel = os.path.relpath(root, split_dir).replace(os.sep, '_')
                out_dir = os.path.join(output_root, split, rel)
                os.makedirs(out_dir, exist_ok=True)
                print(f"→ Extracting {video_path} ...", flush=True)
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    print(f"  [ERROR] Cannot open {file}")
                    continue
                fps_orig = cap.get(cv2.CAP_PROP_FPS) or 30
                interval = max(int(fps_orig // fps), 1)
                frame_idx = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % interval == 0:
                        out_path = os.path.join(out_dir, f"frame_{frame_idx:05d}.jpg")
                        cv2.imwrite(out_path, frame)
                    frame_idx += 1
                cap.release()
                print(f"  Done {frame_idx} frames")
    print("\n✅ Extraction completed.")

if __name__ == '__main__':
    extract_frames(fps=5)