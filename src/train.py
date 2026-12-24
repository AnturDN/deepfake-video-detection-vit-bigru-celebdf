import os, pickle, importlib, numpy as np, torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score
from config import CFG
from model import DeepfakeDetector

# Cell 6: Early Stopping

import pickle

def safe_save_model(model, path):
   
    state_dict_np = {k: v.cpu().numpy() for k, v in model.state_dict().items()}
    with open(path, 'wb') as f:
        pickle.dump(state_dict_np, f)

def safe_load_model(path, map_location='cpu'):
    
    with open(path, 'rb') as f:
        state_dict_np = pickle.load(f)
    return {k: torch.from_numpy(v).to(map_location) for k, v in state_dict_np.items()}


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * bce_loss
        return focal_loss.mean()


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience   = patience
        self.verbose    = verbose
        self.counter    = 0
        self.best_score = None
        self.early_stop = False
        self.val_auc_max = float('-inf') 
        self.delta      = delta

    def __call__(self, val_auc, model): 
        score = val_auc

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_auc, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
           
            if self.verbose:
                print(f'  EarlyStopping: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_auc, model)
            self.counter = 0

    def save_checkpoint(self, val_auc, model):
        if self.verbose:
            print(f'  ✅ Val AUC increased ({self.val_auc_max:.4f} → {val_auc:.4f}). Saving...')
        safe_save_model(model, '/kaggle/working/vit_bigru_best_model.pkl')
        self.val_auc_max = val_auc

print("✅ Cell 6 Ready !")

# Cell 7: Training & Validation Engine
import torch.amp

def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    running_loss = 0.0
    preds_list = []
    original_labels_list = []

    loop = tqdm(loader, desc="  Train", leave=False)
    for videos, labels in loop:
        videos = videos.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        original_labels_list.extend(labels.cpu().numpy().flatten())

        labels_smooth = labels * (1 - 2 * CFG.LABEL_SMOOTH) + CFG.LABEL_SMOOTH

        if CFG.MIXUP_ALPHA > 0:
            videos, labels_smooth = mixup_data(videos, labels_smooth, alpha=CFG.MIXUP_ALPHA)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            outputs = model(videos)
            loss = criterion(outputs, labels_smooth)

        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * videos.size(0)
        probs = torch.sigmoid(outputs).detach().float().cpu().numpy()
        preds_list.extend(probs)
        loop.set_postfix(loss=f"{loss.item():.4f}")

    epoch_loss = running_loss / len(loader.dataset)
    preds_arr = np.array(preds_list)
    orig_arr = np.array(original_labels_list)
    binary = (preds_arr > 0.5).astype(int)
    return epoch_loss, accuracy_score(orig_arr, binary), roc_auc_score(orig_arr, preds_arr)

def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    preds_list, labels_list = [], []

    loop = tqdm(loader, desc="  Val", leave=False)
    with torch.no_grad():
        for videos, labels in loop:
            videos = videos.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            
            
            with torch.amp.autocast(device_type='cuda', enabled=(device.type == 'cuda')):
                outputs = model(videos)
                loss = criterion(outputs, labels)
                
            running_loss += loss.item() * videos.size(0)
            probs = torch.sigmoid(outputs).cpu().float().numpy()
            preds_list.extend(probs)
            labels_list.extend(labels.cpu().numpy())
            loop.set_postfix(loss=f"{loss.item():.4f}")

    epoch_loss = running_loss / len(loader.dataset)
    preds_arr  = np.array(preds_list)
    labels_arr = np.array(labels_list)
    binary     = (preds_arr > 0.5).astype(int)
    return epoch_loss, accuracy_score(labels_arr, binary), roc_auc_score(labels_arr, preds_arr)

print("✅ Training engine ready !")

# Cell 10: Training Loop
import sys, importlib

for mod_name in ['torch._utils', 'torch._dynamo', 'torch._guards']:
    mod = importlib.import_module(mod_name)
    short = mod_name.split('.')[-1]
    torch.__dict__[short] = mod
print("✅ torch._utils fix applied!\n")

model = DeepfakeDetector(CFG).to(CFG.DEVICE)
criterion  = FocalLoss(alpha=0.5, gamma=2.0)  
optimizer  = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY
)

scaler = torch.amp.GradScaler(enabled=(CFG.DEVICE.type == 'cuda'))

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.T_MAX, eta_min=1e-6)
early_stop = EarlyStopping(patience=CFG.PATIENCE, verbose=True)

history = {
    'train_loss': [], 'train_acc': [], 'train_auc': [],
    'val_loss':   [], 'val_acc':   [], 'val_auc':   []
}

print(f"{'='*60}")
print(f"  Training: ViT + BiGRU + Attention (AMP Enabled)")
print(f"{'='*60}\n")

for epoch in range(CFG.EPOCHS):
    print(f"Epoch {epoch+1}/{CFG.EPOCHS}")

    
    tr_loss, tr_acc, tr_auc = train_one_epoch(
        model, train_loader, criterion, optimizer, CFG.DEVICE, scaler
    )
    va_loss, va_acc, va_auc = validate_one_epoch(
        model, val_loader, criterion, CFG.DEVICE
    )
    scheduler.step()

    history['train_loss'].append(tr_loss)
    history['train_acc'].append(tr_acc)
    history['train_auc'].append(tr_auc)
    history['val_loss'].append(va_loss)
    history['val_acc'].append(va_acc)
    history['val_auc'].append(va_auc)

    print(f"  Train — Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f}  AUC: {tr_auc:.4f}")
    print(f"  Val   — Loss: {va_loss:.4f}  Acc: {va_acc:.4f}  AUC: {va_auc:.4f}")
    print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
    print(f"  {'─'*50}")

    early_stop(va_auc, model)
    if early_stop.early_stop:
        print("\n⛔ Early stopping triggered!")
        break

print(f"\n{'='*60}")
print(f"  Training Complete! Best Val AUC: {early_stop.val_auc_max:.4f}")
print(f"{'='*60}")
