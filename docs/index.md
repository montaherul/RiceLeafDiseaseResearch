# Rice Leaf Disease Research — Documentation

Deep learning-based classification of rice leaf diseases using a custom CNN and MobileNetV2 transfer learning.

- **Test accuracy:** 71.35% (Custom CNN) | 33.48% (MobileNetV2)
- **Dataset:** RiceGuard 19K — 18,558 images, 7 classes
- **Paper:** IEEE-format LaTeX paper available in `paper/main.tex`

## Quick Links

| Document | Description |
|----------|-------------|
| [Installation](installation.md) | Setup instructions, dependencies, dataset |
| [Usage](usage.md) | Training, evaluation, inference commands |
| [Modules](modules.md) | API reference for `src/` package |
| [Models](models.md) | Architecture details for CNN and MobileNetV2 |
| [Results](results.md) | Full results, figures, model comparison |
| [Notebooks](notebooks.md) | Guide to Jupyter notebooks & Kaggle |

## Project Structure

```
├── src/                  # Python package
│   ├── cnn_model.py      # Custom CNN architecture
│   ├── mobilenetv2_model.py
│   ├── data_loader.py    # Dataset loading & augmentation
│   ├── preprocessing.py  # Normalization & class weights
│   ├── train.py          # Training loop & callbacks
│   ├── evaluate.py       # Evaluation metrics & plots
│   └── utils.py          # Constants & helpers
├── scripts/
│   ├── train_cnn.py      # Standalone training script
│   └── kaggle_submission.py  # Kaggle inference script
├── notebooks/
│   ├── 01-05_*.ipynb     # Pipeline notebooks
│   └── notebookkaggle.ipynb  # Monolithic Kaggle notebook
├── results/              # CSV metrics & logs
├── figures/              # 17 publication figures
├── models/               # Saved .keras weights
├── dataset/              # RiceGuard 19K (train/val/test)
├── paper/                # LaTeX paper, draft, references
└── docs/                 # This documentation
```
