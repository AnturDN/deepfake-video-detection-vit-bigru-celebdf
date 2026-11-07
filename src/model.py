
import timm, torch.nn as nn
from config import CFG

# Cell 5: Model Architecture
class DeepfakeDetector(nn.Module):
    def __init__(self, cfg):
        super(DeepfakeDetector, self).__init__()

        # 1. ViT Backbone
        self.vit = timm.create_model(cfg.MODEL_NAME, pretrained=True)
        
        
        for param in self.vit.parameters():
            param.requires_grad = False
            
        
        for param in self.vit.blocks[-2:].parameters():
            param.requires_grad = True
            
        self.vit.reset_classifier(0)
        vit_feature_dim = self.vit.embed_dim  

        # 2. BiGRU Temporal Modeling
        self.bigru = nn.GRU(
            input_size=vit_feature_dim,
            hidden_size=cfg.BiGRU_HIDDEN,
            num_layers=cfg.BiGRU_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if cfg.BiGRU_LAYERS > 1 else 0
        )

        bigru_out_dim = cfg.BiGRU_HIDDEN * 2  

        
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=bigru_out_dim,
            num_heads=cfg.ATTN_HEADS,
            dropout=0.1,
            batch_first=True
        )
        self.temporal_norm = nn.LayerNorm(bigru_out_dim)

       
        self.frame_scorer = nn.Sequential(
            nn.Linear(bigru_out_dim, 1),
            nn.Sigmoid()
        )

        
        self.dropout = nn.Dropout(cfg.DROPOUT)
        self.fc = nn.Linear(bigru_out_dim, 1)

    def forward(self, x):
        batch_size, num_frames, c, h, w = x.shape

        x = x.view(batch_size * num_frames, c, h, w)
        features = self.vit(x)
        features = features.view(batch_size, num_frames, -1)

        gru_out, _ = self.bigru(features)

        attn_out, _ = self.temporal_attn(gru_out, gru_out, gru_out)
        gru_out = self.temporal_norm(gru_out + attn_out)

        frame_weights = self.frame_scorer(gru_out)
        frame_weights = frame_weights / (frame_weights.sum(dim=1, keepdim=True) + 1e-8)
        pooled = (gru_out * frame_weights).sum(dim=1)

        out = self.dropout(pooled)
        out = self.fc(out)
        return out

model = DeepfakeDetector(CFG).to(CFG.DEVICE)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Total Parameters:     {total:,}")
print(f"Trainable Parameters: {trainable:,} (BiGRU + Attention + Last 2 ViT Blocks + FC)")
