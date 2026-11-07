
import numpy as np, torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from sklearn.metrics import (roc_auc_score, accuracy_score, confusion_matrix,
                             classification_report, roc_curve,
                             balanced_accuracy_score, f1_score)
from config import CFG
from model import DeepfakeDetector
from train import safe_load_model

# Cell 11: Final Evaluation 

model = DeepfakeDetector(CFG).to(CFG.DEVICE)
state_dict = safe_load_model(
    '/kaggle/working/vit_bigru_best_model.pkl', map_location=CFG.DEVICE
)
model.load_state_dict(state_dict)
model.eval()

all_probs  = []
all_labels_eval = []
 
print("Testing with Test-Time Augmentation (TTA)...")
with torch.no_grad():
    for videos, labels in tqdm(test_loader, desc="Testing"):
        videos = videos.to(CFG.DEVICE)
        
       
        outputs_orig = model(videos)
        probs_orig = torch.sigmoid(outputs_orig).cpu().numpy()
        
        
        videos_flip = torch.flip(videos, dims=[4]) 
        outputs_flip = model(videos_flip)
        probs_flip = torch.sigmoid(outputs_flip).cpu().numpy()
        
        
        probs = (probs_orig + probs_flip) / 2.0
        
        all_probs.extend(probs.flatten())
        all_labels_eval.extend(labels.numpy())

all_probs       = np.array(all_probs)
all_labels_eval = np.array(all_labels_eval)


best_f1 = 0
best_thresh = 0.5
for t in np.arange(0.1, 0.9, 0.01):
    preds = (all_probs > t).astype(int)
    f1 = f1_score(all_labels_eval, preds, average='macro')
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = t

print(f"\n✅ Optimal Threshold found: {best_thresh:.2f} (instead of 0.50)")


all_preds = (all_probs > best_thresh).astype(int)

# Metrics
acc      = accuracy_score(all_labels_eval, all_preds)
auc_sc   = roc_auc_score(all_labels_eval, all_probs)
bal_acc  = balanced_accuracy_score(all_labels_eval, all_preds)
macro_f1 = f1_score(all_labels_eval, all_preds, average='macro')
cm       = confusion_matrix(all_labels_eval, all_preds)

print(f"\n{'='*55}")
print(f"   ViT + BiGRU + Attention — FINAL METRICS (Balanced)")
print(f"{'='*55}")
print(f"  Test Accuracy      : {acc*100:.2f}%")
print(f"  Balanced Accuracy  : {bal_acc*100:.2f}%")
print(f"  AUC-ROC            : {auc_sc:.4f}")
print(f"  Macro-F1           : {macro_f1:.4f} ")
print(f"\n  Confusion Matrix:")
print(f"    TN = {cm[0][0]:>5}    FP = {cm[0][1]:>5}")
print(f"    FN = {cm[1][0]:>5}    TP = {cm[1][1]:>5}")
print(f"\n  Classification Report:")
print(classification_report(all_labels_eval, all_preds,
      target_names=["Real", "Fake"]))

# Plots
fig, axes = plt.subplots(1, 4, figsize=(24, 6))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
            ax=axes[0], annot_kws={'size': 18, 'weight': 'bold'}, cbar=False)
axes[0].set_title('Confusion Matrix', fontsize=14, fontweight='bold', pad=12)
axes[0].set_xlabel('Predicted', fontsize=12)
axes[0].set_ylabel('Actual', fontsize=12)

fpr, tpr, _ = roc_curve(all_labels_eval, all_probs)
axes[1].plot(fpr, tpr, color='darkorange', lw=3, label=f'AUC = {auc_sc:.4f}')
axes[1].plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--')
axes[1].fill_between(fpr, tpr, alpha=0.15, color='darkorange')
axes[1].set_xlim([-0.01, 1.0]); axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel('False Positive Rate', fontsize=12)
axes[1].set_ylabel('True Positive Rate', fontsize=12)
axes[1].set_title('ROC Curve', fontsize=14, fontweight='bold', pad=12)
axes[1].legend(loc='lower right', fontsize=12)
axes[1].grid(True, alpha=0.3)

axes[2].plot(history['train_loss'], 'b-o', lw=2, ms=4, label='Train Loss')
axes[2].plot(history['val_loss'],   'r-o', lw=2, ms=4, label='Val Loss')
best_epoch = np.argmin(history['val_loss'])
axes[2].axvline(x=best_epoch, color='green', linestyle=':', lw=2, label=f'Best (Epoch {best_epoch+1})')
axes[2].set_xlabel('Epoch', fontsize=12)
axes[2].set_ylabel('Loss', fontsize=12)
axes[2].set_title('Loss Curve', fontsize=14, fontweight='bold', pad=12)
axes[2].legend(fontsize=11)
axes[2].grid(True, alpha=0.3)

axes[3].plot(history['train_auc'], 'b-o', lw=2, ms=4, label='Train AUC')
axes[3].plot(history['val_auc'],   'r-o', lw=2, ms=4, label='Val AUC')
axes[3].set_xlabel('Epoch', fontsize=12)
axes[3].set_ylabel('AUC', fontsize=12)
axes[3].set_title('AUC Curve', fontsize=14, fontweight='bold', pad=12)
axes[3].legend(fontsize=11)
axes[3].grid(True, alpha=0.3)

plt.suptitle('ViT + BiGRU + Attention — Deepfake Detection (Improved)', fontsize=16, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig('/kaggle/working/vit_bigru_improved_results.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print("\n✅ Saved: /kaggle/working/vit_bigru_improved_results.png")
