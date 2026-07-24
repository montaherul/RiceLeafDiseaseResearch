# Installation

## Prerequisites

- Python 3.9+
- pip
- (Optional) GPU with CUDA for faster training

## Setup

```bash
# Clone the repository
git clone https://github.com/montaherul/RiceLeafDiseaseResearch.git
cd RiceLeafDiseaseResearch

# Install dependencies
pip install -r requirements.txt
```

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| tensorflow | >=2.15 | Deep learning framework |
| keras | (bundled) | High-level API |
| numpy | latest | Numerical operations |
| pandas | latest | Data handling, CSV I/O |
| matplotlib | latest | Plotting |
| opencv-python | latest | Image I/O and processing |
| scikit-learn | latest | Metrics, class weights |
| jupyter | latest | Notebooks |
| seaborn | latest | Statistical plots |
| pillow | latest | Image loading |

## Dataset

The RiceGuard 19K dataset is expected at `dataset/train/`, `dataset/val/`, `dataset/test/` with subdirectories per class:

```
dataset/
├── train/
│   ├── blast/
│   ├── healthy/
│   ├── insect/
│   ├── leaf_folder/
│   ├── scald/
│   ├── stripes/
│   └── tungro/
├── val/
│   └── (same structure)
└── test/
    └── (same structure)
```

Each subdirectory should contain `.jpg`, `.png`, or `.jpeg` images.

**Note:** The dataset is excluded from git tracking (see `.gitignore`). You can download it from Kaggle or use your own rice leaf images following the same structure.

## Verify Installation

```python
from src.cnn_model import build_cnn
model = build_cnn()
model.summary()
```
