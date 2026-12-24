
import os, cv2, numpy as np, torch
from config import CFG
from model import DeepfakeDetector
from train import safe_load_model

# Cell 12: Interactive Demo

import ipywidgets as widgets
from IPython.display import display, clear_output

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DeepfakeDetector(CFG).to(device)
state_dict = safe_load_model(
    '/kaggle/input/datasets/azmainislamlogno/trained-model/vit_bigru_best_model.pkl', map_location=device
)
model.load_state_dict(state_dict)
model.eval()
print("✅ ViT+BiGRU Model loaded for demo!\n")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def process_video_for_demo(video_path, num_frames=15):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Error: Could not open video."
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        num_frames = total_frames
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames_tensor = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
        )
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            margin = int(max(w, h) * 0.2)
            x1 = max(0, x - margin); y1 = max(0, y - margin)
            x2 = min(frame.shape[1], x + w + margin)
            y2 = min(frame.shape[0], y + h + margin)
            face_crop = frame[y1:y2, x1:x2]
            face_resized = cv2.resize(face_crop, (224, 224))
            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        else:
            face_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_rgb = cv2.resize(face_rgb, (224, 224))
        face_rgb = face_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        face_rgb = (face_rgb - mean) / std
        face_rgb = np.transpose(face_rgb, (2, 0, 1))
        frames_tensor.append(face_rgb)
    cap.release()
    
    if len(frames_tensor) == 0:
        return "Error: No face detected in the video."
    while len(frames_tensor) < num_frames:
        frames_tensor.append(frames_tensor[-1])
    return torch.tensor(np.array(frames_tensor), dtype=torch.float32).unsqueeze(0).to(device)

upload_btn = widgets.FileUpload(accept='.mp4,.avi,.mov', multiple=False,
    description='Choose Video', button_style='info')
detect_btn = widgets.Button(description='🔍 Detect', button_style='success', icon='check')
out = widgets.Output()

def on_detect_click(b):
    with out:
        clear_output()
        if not upload_btn.value:
            print("⚠️ Please upload a video first!")
            return
        uploaded = upload_btn.value[0]
        filename = uploaded['name']
        content  = uploaded['content']
        temp_path = f'/kaggle/working/{filename}'
        with open(temp_path, 'wb') as f:
            f.write(content)
        print(f"🎥 Processing '{filename}'...")
        tensor_input = process_video_for_demo(temp_path)
        if isinstance(tensor_input, str):
            print(tensor_input)
        else:
            with torch.no_grad():
                output = model(tensor_input)
                prob = torch.sigmoid(output).item()
            print(f"\n{'='*40}")
            print(f"  Confidence Score: {prob:.4f}")
            if prob > 0.5:
                print(f"  🔴 FAKE ({prob*100:.2f}%)")
            else:
                print(f"  🟢 REAL ({(1-prob)*100:.2f}%)")
            print(f"{'='*40}")
        if os.path.exists(temp_path):
            os.remove(temp_path)

detect_btn.on_click(on_detect_click)
print(f"{'='*40}\n  STEP 1: Click 'Choose Video'\n  STEP 2: Click 'Detect'\n{'='*40}\n")
display(widgets.VBox([upload_btn, detect_btn, out]))
