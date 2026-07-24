# Rice Leaf Disease Research

Deep learning-based classification of rice leaf diseases using a custom CNN and MobileNetV2 (transfer learning). Achieves **71.35% accuracy** (macro F1: 0.645) with the custom CNN across 7 disease classes using the RiceGuard 19K dataset.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/tensorflow-2.15%2B-orange)

## Quick Links

| Resource | Link |
|----------|------|
| Docs | [`docs/index.md`](docs/index.md) |
| Paper | [`paper/main.tex`](paper/main.tex) (IEEE format) |
| Kaggle Notebook | [`notebooks/notebookkaggle.ipynb`](notebooks/notebookkaggle.ipynb) |
| Results | [`results/`](results/) |
| Figures | [`figures/`](figures/) |

## Results Summary

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|-------|----------|-------------------|----------------|------------|
| Custom CNN | **71.35%** | 0.658 | 0.645 | 0.645 |
| MobileNetV2 | **33.48%** | 0.221 | 0.249 | 0.207 |

## Project Structure

```
├── src/               # Python package (modular API)
├── scripts/           # CLI training & inference scripts
├── notebooks/         # Jupyter notebooks (pipeline steps + Kaggle)
├── results/           # CSV metrics, logs, predictions
├── figures/           # 17 publication-quality figures
├── models/            # Saved model weights (.keras)
├── dataset/           # RiceGuard 19K (train/val/test)
├── paper/             # IEEE LaTeX paper & draft
└── docs/              # Documentation
```

## Quick Start

```bash
pip install -r requirements.txt
python scripts/train_cnn.py
```

**Python API:**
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

## Documentation

Full documentation is available in [`docs/`](docs/index.md):

- [Installation](docs/installation.md) — setup, dependencies, dataset structure
- [Usage](docs/usage.md) — training, evaluation, inference, fine-tuning
- [API Reference](docs/modules.md) — all `src/` module functions
- [Models](docs/models.md) — CNN & MobileNetV2 architecture details
- [Results](docs/results.md) — full metrics, per-class reports, figure list
- [Notebooks](docs/notebooks.md) — pipeline guide & Kaggle notebook

## Requirements

tensorflow, keras, numpy, pandas, matplotlib, opencv-python, scikit-learn, jupyter, seaborn, pillow

## Citation

If you use this work, please cite the repository and the associated research paper.

```bibtex
@article{islam2026rice,
  title={Rice Leaf Disease Classification: A Comparative Study of Custom CNN and MobileNetV2 Transfer Learning},
  author={Islam, Montaherul},
  year={2026}
}
```

## Author

**Montaherul Islam** — [GitHub](https://github.com/montaherul)
