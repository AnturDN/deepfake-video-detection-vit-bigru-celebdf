
import cv2, numpy as np, torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from config import CFG

# Cell 9: Dataset + Data Augmentation 
class FastCelebDFDataset(Dataset):
    def __init__(self, tensor_paths, labels, is_train=False):
        self.tensor_paths = tensor_paths
        self.labels = labels
        self.is_train = is_train
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.tensor_paths)

    def __getitem__(self, idx):
        t = torch.from_numpy(np.load(self.tensor_paths[idx])).float() / 255.0

        
        if self.is_train:
            
            if np.random.rand() > 0.5:
                 t = torch.flip(t, dims=[3])

           
            angle = np.random.uniform(-10, 10)
            
            rotated = []
            for f in range(t.shape[0]):
                img = t[f].numpy()  
                img = np.transpose(img, (1, 2, 0))  
                M = cv2.getRotationMatrix2D(
                    (img.shape[1]/2, img.shape[0]/2), angle, 1.0
                )
                img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                                     borderMode=cv2.BORDER_REFLECT)
                rotated.append(torch.from_numpy(
                    np.transpose(img, (2, 0, 1)).copy()
                ))
            t = torch.stack(rotated)

           

        
        t = (t - self.mean) / self.std
        return t, self.labels[idx]

# Datasets
train_dataset = FastCelebDFDataset(train_paths, train_lbl, is_train=True)
val_dataset   = FastCelebDFDataset(val_paths,   val_lbl,   is_train=False)
test_dataset  = FastCelebDFDataset(test_paths,  test_lbl,  is_train=False)

# WeightedRandomSampler
class_counts  = [train_lbl.count(0), train_lbl.count(1)]
class_weights = [1.0 / class_counts[0], 1.0 / class_counts[1]]
sample_weights = torch.tensor(
    [class_weights[l] for l in train_lbl], dtype=torch.float
)
sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=CFG.BATCH_SIZE,
                         sampler=sampler, num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=CFG.BATCH_SIZE,
                         shuffle=False,  num_workers=0, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=CFG.BATCH_SIZE,
                         shuffle=False,  num_workers=0, pin_memory=True)

print(f"Train — Real: {class_counts[0]} | Fake: {class_counts[1]}")
print("✅ DataLoaders ready!")
