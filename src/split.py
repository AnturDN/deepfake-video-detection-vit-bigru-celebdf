
import os, re
from sklearn.model_selection import train_test_split
from config import CFG

# Cell 4: Identity-based Split
all_videos = []
all_labels = []
all_identities = []

def extract_identity(filepath):
    filename = os.path.basename(filepath)
    if 'YouTube' in filepath:
        return 'yt_' + filename.split('_')[0]
    match = re.match(r'(id\d+)_', filename)
    return match.group(1) if match else filename.split('.')[0]

def scan_directory(directory, label):
    if not os.path.exists(directory):
        print(f"❌ Not found: {directory}")
        return
    for filename in os.listdir(directory):
        if filename.endswith(('.mp4', '.avi', '.mov')):
            filepath = os.path.join(directory, filename)
            all_videos.append(filepath)
            all_labels.append(label)
            all_identities.append(extract_identity(filepath))

print("Scanning datasets...")
scan_directory(CFG.REAL_DIR,    label=0)
scan_directory(CFG.YOUTUBE_DIR, label=0)
scan_directory(CFG.FAKE_DIR,    label=1)

print(f"Total videos: {len(all_videos)}")
print(f"Real: {all_labels.count(0)} | Fake: {all_labels.count(1)}")
print(f"Unique identities: {len(set(all_identities))}")

unique_ids = list(set(all_identities))
train_ids, temp_ids = train_test_split(unique_ids, test_size=0.3, random_state=CFG.SEED)
val_ids, test_ids    = train_test_split(temp_ids, test_size=0.5, random_state=CFG.SEED)

train_videos, train_labels = [], []
val_videos,   val_labels   = [], []
test_videos,  test_labels  = [], []

for v, l, i in zip(all_videos, all_labels, all_identities):
    if i in train_ids:
        train_videos.append(v); train_labels.append(l)
    elif i in val_ids:
        val_videos.append(v);   val_labels.append(l)
    else:
        test_videos.append(v);  test_labels.append(l)

print(f"\n{'='*50}")
print(f"Train: {len(train_videos):>5} | Real: {train_labels.count(0):>4} | Fake: {train_labels.count(1):>4}")
print(f"Val:   {len(val_videos):>5} | Real: {val_labels.count(0):>4} | Fake: {val_labels.count(1):>4}")
print(f"Test:  {len(test_videos):>5} | Real: {test_labels.count(0):>4} | Fake: {test_labels.count(1):>4}")
print(f"{'='*50}")
