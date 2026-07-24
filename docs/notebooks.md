# Notebooks

## Overview

The project provides six Jupyter notebooks covering the full pipeline:

| Notebook | Steps | Description |
|----------|-------|-------------|
| `01_Dataset_Preprocessing.ipynb` | Inspection, statistics, class weights | Explore dataset, visualize samples, compute class weights |
| `02_Baseline_CNN.ipynb` | Build & train CNN | Define architecture, train with augmentation and class weights |
| `03_CNN_Evaluation.ipynb` | Evaluation & plots | Confusion matrix, ROC, PR curves, sample predictions |
| `04_MobileNetV2.ipynb` | Transfer learning | Build MobileNetV2, train head, evaluate |
| `05_Model_Comparison.ipynb` | Side-by-side | Compare metrics, generate comparison figure, paper draft |
| `notebookkaggle.ipynb` | Full pipeline (monolithic) | All steps in one notebook, Kaggle-compatible |

## Running Locally

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Open notebooks in numerical order — each builds on the previous.

## Kaggle

The `notebookkaggle.ipynb` is a self-contained monolithic notebook designed for Kaggle:

- **Auto-detects Kaggle dataset path** — searches for train/val/test directories
- **Handles resume logic** — if a training log exists, continues from last epoch
- **Saves all outputs** — figures to `figures/`, metrics to `results/`, model to `models/`
- **Generates paper assets** — auto-writes `paper_draft.txt` and `references.bib`

### Using on Kaggle

1. Upload dataset to Kaggle as `montaherulislam/ricediseaseresearch`
2. Create a new notebook with GPU accelerator
3. Add the dataset as input
4. Run all cells — all outputs save to `/kaggle/working/`

### What the Kaggle notebook produces:

```
/kaggle/working/
├── figures/  (17 PNG figures)
├── models/   (cnn_best.keras, mobilenet_best.keras)
├── results/  (15 CSV files)
└── paper/    (paper_draft.txt, references.bib)
```

## Notebook Structure (notebookkaggle.ipynb)

1. **Setup** — imports, path detection, constants
2. **Dataset** — statistics, sample visualization, class distribution
3. **CNN Training** — augmentation, model build/resume, training, history plots
4. **CNN Evaluation** — predictions, confusion matrix, ROC, PR, samples, misclassified
5. **MobileNetV2** — build, train, evaluate, confusion matrix, ROC, samples
6. **Comparison** — metrics table, comparison bar chart, paper draft generation
7. **Output** — list all generated files with sizes
