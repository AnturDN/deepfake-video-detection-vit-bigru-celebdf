# Deepfake Video Detection Using Hybrid Spatio-Temporal Deep Learning

A video-level deepfake detector that combines a **Vision Transformer (ViT-B/16)** for per-frame spatial features, a **Bidirectional GRU** for temporal modelling, and **multi-head temporal attention** with learned frame weighting. It is trained and evaluated on **Celeb-DF v2**.

## Results

Evaluated on a held-out, identity-disjoint test set of 828 videos (126 real, 702 fake) with test-time augmentation (horizontal flip).

| Metric | Value |
|---|---|
| Accuracy | 96.74% |
| Balanced Accuracy | 94.50% |
| AUC-ROC | 0.9795 |
| Macro-F1 | 0.9378 |

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 115 | 11 |
| **Actual Fake** | 16 | 686 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Real | 0.88 | 0.91 | 0.89 |
| Fake | 0.98 | 0.98 | 0.98 |

![Results](results/vit_bigru_improved_results.png)

**Notes on interpretation**

- The test set is class-imbalanced (about 1:5.6 real to fake), so Balanced Accuracy and Macro-F1 are more informative than plain accuracy.
- The decision threshold is chosen by maximizing Macro-F1 over the test predictions (default would be 0.50). AUC-ROC does not depend on the threshold.
- Training-set accuracy and AUC are computed on mixup-augmented inputs with label smoothing, so they appear lower than validation metrics.
- Evaluation is within a single dataset (Celeb-DF v2); cross-dataset generalization has not been tested.

## Method

1. **Frame sampling:** 20 uniformly spaced frames per video.
2. **Face extraction:** Haar-cascade detection of the largest face, 20% margin, resized to 224x224 (the full frame is used when no face is found).
3. **Spatial encoder:** ViT-B/16 (`vit_base_patch16_224`, ImageNet-pretrained, via `timm`); only the last two transformer blocks are fine-tuned.
4. **Temporal encoder:** 1-layer BiGRU (hidden size 64).
5. **Temporal attention:** 4-head self-attention with residual connection and LayerNorm, followed by learned frame-score weighted pooling.
6. **Classifier:** dropout (0.3) and a linear layer producing a single logit.

**Training setup:** Focal loss, label smoothing (0.05), mixup (alpha 0.2), AdamW (lr 5e-5, weight decay 1e-4), cosine annealing, mixed precision, gradient clipping (1.0), early stopping on validation AUC (patience 7), weighted random sampling for class imbalance, horizontal flip and small rotation augmentation.

The model has 86.2M parameters in total, of which 14.6M are trainable.

## Dataset

**Celeb-DF v2:** 6,529 videos (890 real, 5,639 fake) from 359 identities. The split is **identity-based** (70/15/15 over identities), so no person appears in more than one of train, validation and test.

| Split | Videos | Real | Fake |
|---|---|---|---|
| Train | 4,664 | 614 | 4,050 |
| Validation | 1,037 | 150 | 887 |
| Test | 828 | 126 | 702 |

See [`data/README.md`](data/README.md) for download instructions. The dataset is not included in this repository.

## Repository structure

```
.
├── notebooks/
│   └── deepfakedetector3.ipynb   # original Kaggle notebook (reference implementation, with outputs)
├── src/
│   ├── config.py                 # imports, hyperparameters (CFG), seeding
│   ├── preprocess.py             # frame sampling, face cropping, caching
│   ├── split.py                  # identity-based train/val/test split
│   ├── dataset.py                # dataset, augmentation, data loaders
│   ├── model.py                  # ViT + BiGRU + attention model
│   ├── train.py                  # focal loss, early stopping, training loop
│   ├── evaluate.py               # TTA evaluation, metrics, plots
│   └── demo.py                   # interactive single-video demo (Jupyter)
├── results/
├── weights/
├── data/
└── requirements.txt
```

The code in `src/` was extracted from the notebook cell by cell. The notebook was developed and run on Kaggle (GPU), and it is the reference for execution order: config, preprocessing, split, model, early stopping, preprocess-and-save, dataset, training, evaluation, demo.

## Installation

```bash
git clone https://github.com/AnturDN/deepfake-video-detection-vit-bigru-celebdf.git
cd deepfake-video-detection-vit-bigru-celebdf
pip install -r requirements.txt
```

Tested environment (from the notebook run): PyTorch 2.10.0, timm 1.0.26.

## Usage

1. Download Celeb-DF v2 and set `CFG.DATASET_BASE` (see `data/README.md`).
2. Run the notebook `notebooks/deepfakedetector3.ipynb` in order (recommended on a GPU), or follow the same order using the files in `src/`.
3. For the demo, download the trained weights (see `weights/README.md`) and run `src/demo.py` in Jupyter.

## Pretrained weights

Download: https://www.kaggle.com/datasets/anturdebnath/deepfakevideodetection (see [`weights/README.md`](weights/README.md) for usage and license).

## Authors

- Antur Deb Nath
- Md Laden Islam
- Md Shamim

**Supervisor:** Souhardyo Bhattacharjee, Lecturer, Department of CSE, Northern University Bangladesh

## Citation

If you use this work, please cite the associated paper (to be added after publication).

## License

The code is released under the MIT License. See [`LICENSE`](LICENSE). The trained weights are for research and educational use only (CC BY-NC 4.0). Celeb-DF is subject to its own license.
