# Dataset

This project uses **Celeb-DF (v2)**. The videos are not redistributed in this repository.

1. Request and download the dataset from the official source: https://github.com/yuezunli/celeb-deepfakeforensics
2. Arrange it as follows (the folder names are the ones expected by `src/config.py`):

```
celeb-df-v2/
├── Celeb-real/
├── YouTube-real/
└── Celeb-synthesis/
```

3. Set `CFG.DATASET_BASE` in `src/config.py` to the location of `celeb-df-v2/`.

Please follow the dataset's own license and terms of use.
