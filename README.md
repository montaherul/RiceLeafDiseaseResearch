# Rice Leaf Disease Research

Deep learning-based classification of rice leaf diseases using a custom CNN and MobileNetV2 (transfer learning). Achieves **71.35% accuracy** (macro F1: 0.645) with the custom CNN across 7 disease classes using the RiceGuard 19K dataset.

## Dataset: RiceGuard 19K

**18,558 images** across 7 classes, split 70/15/15 (train/val/test):

| Class | Train | Val | Test | Total |
|-------|-------|-----|------|-------|
| blast | 3,601 | 770 | 775 | 5,146 |
| healthy | 3,229 | 691 | 694 | 4,614 |
| insect | 1,654 | 354 | 357 | 2,365 |
| leaf_folder | 1,332 | 285 | 288 | 1,905 |
| scald | 294 | 63 | 64 | 421 |
| stripes | 1,458 | 311 | 315 | 2,084 |
| tungro | 1,415 | 302 | 306 | 2,023 |
| **Total** | **12,983** | **2,776** | **2,799** | **18,558** |

## Models

### Custom CNN
- 4 convolutional blocks (32→64→128→256 filters) + dense head
- BatchNorm, Dropout, GlobalAveragePooling, data augmentation
- **Test accuracy: 71.35%** | Best val accuracy: 72.8% | Macro F1: 0.645

### MobileNetV2 (Transfer Learning)
- Frozen ImageNet backbone + custom classification head
- **Test accuracy: 33.48%** | Macro F1: 0.207 (limited by frozen backbone; fine-tuning needed)

## Results Summary

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|-------|----------|-------------------|----------------|------------|
| Custom CNN | **71.35%** | 0.658 | 0.645 | 0.645 |
| MobileNetV2 | **33.48%** | 0.221 | 0.249 | 0.207 |

## Project Structure

```
├── src/               # Modular Python package
│   ├── cnn_model.py          # Custom CNN architecture
│   ├── mobilenetv2_model.py  # MobileNetV2 transfer learning
│   ├── data_loader.py        # Dataset loading & augmentation
│   ├── preprocessing.py      # Normalization & class weights
│   ├── train.py              # Training loop with callbacks
│   ├── evaluate.py           # Evaluation (CM, ROC, PR curves)
│   └── utils.py              # Constants, plotting utilities
├── scripts/
│   └── train_cnn.py          # Standalone CNN training script
├── notebooks/          # Jupyter notebooks (pipeline steps 1-5)
├── results/            # CSV metrics, logs, predictions
├── figures/            # 15+ publication-quality figures
├── models/             # Saved model weights
├── dataset/            # RiceGuard 19K (train/val/test)
├── paper/              # Research paper draft & references
└── requirements.txt
```

## Pipeline

1. **Dataset Preprocessing** – Inspection, statistics, class weights
2. **Baseline CNN** – Build & train with augmentation + class weights
3. **CNN Evaluation** – Confusion matrix, ROC, PR curves
4. **MobileNetV2** – Transfer learning training & evaluation
5. **Model Comparison** – Side-by-side comparison, paper draft

## Usage

```bash
pip install -r requirements.txt
```

**Python (modular):**
```python
from src.data_loader import load_dataset
from src.cnn_model import build_cnn, compile_cnn
from src.train import train_model_with_weights

train_ds = load_dataset('train', shuffle=True, augment=True)
val_ds = load_dataset('val')
model = build_cnn()
model = compile_cnn(model)
history, time = train_model_with_weights(model, train_ds, val_ds, model_name='cnn')
```

**Script:**
```bash
python scripts/train_cnn.py
```

**Notebooks:** Open `notebooks/01_Dataset_Preprocessing.ipynb` through `05_Model_Comparison.ipynb`. A standalone Kaggle notebook (`notebooks/notebookkaggle.ipynb`) runs the full pipeline end-to-end.

## Requirements

tensorflow, keras, numpy, pandas, matplotlib, opencv-python, scikit-learn, jupyter, seaborn, pillow

## Citation

If you use this work, please cite the repository and the associated research paper.

## Author

**Montaherul Islam** — [GitHub](https://github.com/montaherul)
