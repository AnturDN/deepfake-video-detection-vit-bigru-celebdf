
import os, cv2, torch, numpy as np
from tqdm.auto import tqdm
from config import CFG

#Cell 3: Video Preprocessing

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def process_video(video_path, num_frames=20):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        cap.release()
        return None

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []

    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            frames.append(None)
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
        )

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            margin = int(max(w, h) * 0.2)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(frame.shape[1], x + w + margin)
            y2 = min(frame.shape[0], y + h + margin)
            face_img = frame_rgb[y1:y2, x1:x2]
            face_resized = cv2.resize(
                face_img, (CFG.IMG_SIZE, CFG.IMG_SIZE),
                interpolation=cv2.INTER_AREA
            )
        else:
            face_resized = cv2.resize(
                frame_rgb, (CFG.IMG_SIZE, CFG.IMG_SIZE),
                interpolation=cv2.INTER_AREA
            )

        face_tensor = torch.from_numpy(face_resized).permute(2, 0, 1).float() / 255.0
        frames.append(face_tensor)

    cap.release()
    valid_frames = [f for f in frames if f is not None]
    if len(valid_frames) < 5:
        return None
    while len(valid_frames) < num_frames:
        valid_frames.append(valid_frames[-1])
    return torch.stack(valid_frames[:num_frames])

print("✅ Video preprocessing ready!")

# Cell 8: Preprocess & Save
SAVE_DIR = '/kaggle/working/processed_faces'
os.makedirs(SAVE_DIR, exist_ok=True)

def preprocess_and_save(video_paths, labels, split_name):
    saved_paths, saved_labels = [], []
    processed, skipped = 0, 0

    print(f"Pre-processing {split_name} ({len(video_paths)} videos)...")
    for i, video_path in enumerate(tqdm(video_paths)):
        video_name = os.path.basename(video_path).split('.')[0]
        label_name = "real" if labels[i] == 0 else "fake"
        save_path = os.path.join(SAVE_DIR, f"{split_name}_{label_name}_{video_name}.npy")

        if os.path.exists(save_path):
            saved_paths.append(save_path)
            saved_labels.append(labels[i])
            skipped += 1
            continue

        video_tensor = process_video(video_path, CFG.NUM_FRAMES)
        if video_tensor is not None:
            np.save(save_path, (video_tensor * 255).byte().numpy())
            saved_paths.append(save_path)
            saved_labels.append(labels[i])
            processed += 1

    print(f"  → Processed: {processed} | Cached: {skipped}")
    return saved_paths, saved_labels

train_paths, train_lbl = preprocess_and_save(train_videos, train_labels, "train")
val_paths,   val_lbl   = preprocess_and_save(val_videos,   val_labels,   "val")
test_paths,  test_lbl  = preprocess_and_save(test_videos,  test_labels,  "test")

print(f"\nTrain: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")
