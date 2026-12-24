# Cell 1: Imports
import os, cv2, torch, numpy as np, re, shutil, pickle, importlib
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, accuracy_score,
                              confusion_matrix, classification_report,
                              roc_curve, balanced_accuracy_score, f1_score)
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')

try:
    import timm
    timm.create_model('vit_base_patch16_224', pretrained=False)
    print(f"✅ timm {timm.__version__} working!")
  
except Exception:
    os.system("pip install timm==0.9.16 -q")
    importlib.invalidate_caches()
    import timm
    print(f"✅ timm {timm.__version__} installed!")

print(f"✅ PyTorch: {torch.__version__}")

#Cell 2: Configuration
class CFG:
    DATASET_BASE = '/kaggle/input/datasets/reubensuju/celeb-df-v2'
    REAL_DIR     = os.path.join(DATASET_BASE, 'Celeb-real')
    YOUTUBE_DIR  = os.path.join(DATASET_BASE, 'YouTube-real')
    FAKE_DIR     = os.path.join(DATASET_BASE, 'Celeb-synthesis')

    MODEL_NAME   = 'vit_base_patch16_224'
    NUM_FRAMES   = 20        
    IMG_SIZE     = 224
    BiGRU_HIDDEN = 64
    BiGRU_LAYERS = 1
    DROPOUT      = 0.3

    ATTN_HEADS   = 4
    LABEL_SMOOTH = 0.05
    MIXUP_ALPHA  = 0.2

    EPOCHS       = 50
    BATCH_SIZE   = 8
    LR           = 5e-5      
    WEIGHT_DECAY = 1e-4
    PATIENCE     = 7
    T_MAX        = 50

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    SEED   = 42

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True

set_seed(CFG.SEED)
print(f"✅ Config updated! (20 Frames, LR=5e-5)")
