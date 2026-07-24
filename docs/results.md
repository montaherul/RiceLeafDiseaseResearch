# Results

## Model Comparison

| Metric | Custom CNN | MobileNetV2 | Difference |
|--------|-----------|-------------|------------|
| Accuracy | **71.35%** | 33.48% | +37.87pp |
| Precision (macro) | **0.658** | 0.221 | +0.437 |
| Recall (macro) | **0.645** | 0.249 | +0.396 |
| F1-Score (macro) | **0.645** | 0.207 | +0.438 |

## Per-Class Performance: Custom CNN

| Class | Precision | Recall | F1-Score | Support | Train Samples |
|-------|-----------|--------|----------|---------|---------------|
| blast | 0.842 | 0.757 | **0.798** | 775 | 3,601 |
| healthy | 0.683 | 0.741 | **0.710** | 694 | 3,229 |
| insect | 0.485 | 0.485 | **0.485** | 357 | 1,654 |
| leaf_folder | 0.801 | 0.896 | **0.846** | 288 | 1,332 |
| scald | 0.333 | 0.172 | **0.227** | 64 | 294 |
| stripes | 0.845 | 0.708 | **0.770** | 315 | 1,458 |
| tungro | 0.619 | 0.755 | **0.680** | 306 | 1,415 |

**Best:** leaf_folder (F1=0.846) — high recall, well-separated symptoms
**Worst:** scald (F1=0.227) — severe class imbalance (294 train samples)

## Per-Class Performance: MobileNetV2

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| blast | 0.359 | 0.545 | **0.433** |
| healthy | 0.411 | 0.399 | **0.405** |
| insect | 0.286 | 0.006 | **0.011** |
| leaf_folder | 0.272 | 0.531 | **0.360** |
| scald | 0.000 | 0.000 | **0.000** |
| stripes | 0.220 | 0.263 | **0.240** |
| tungro | 0.000 | 0.000 | **0.000** |

MobileNetV2 fails entirely on scald and tungro, and nearly so on insect. Only blast and healthy show reasonable performance.

## Generated Figures

All figures are saved in `figures/` at 300 DPI.

| # | File | Description |
|---|------|-------------|
| 1 | `Figure_1_Dataset_Samples.png` | Sample images per class |
| 2 | `Figure_2_Class_Distribution.png` | Bar chart of class counts |
| 3 | `Figure_3_Class_Distribution_Pie.png` | Pie chart |
| 4 | `Figure_4_CNN_Accuracy.png` | CNN training/val accuracy |
| 5 | `Figure_5_CNN_Loss.png` | CNN training/val loss |
| 6 | `Figure_6_CNN_Confusion_Matrix.png` | CNN confusion matrix |
| 7 | `Figure_7_CNN_ROC_Curve.png` | CNN ROC curves |
| 8 | `Figure_8_CNN_PR_Curve.png` | CNN precision-recall curves |
| 9 | `Figure_9_CNN_Sample_Predictions.png` | CNN sample predictions |
| 10 | `Figure_10_CNN_Misclassified.png` | CNN misclassified samples |
| 11 | `Figure_11_MobileNetV2_Accuracy.png` | MobileNetV2 accuracy |
| 12 | `Figure_12_MobileNetV2_Loss.png` | MobileNetV2 loss |
| 13 | `Figure_13_MobileNetV2_Confusion_Matrix.png` | MobileNetV2 confusion matrix |
| 14 | `Figure_14_MobileNetV2_ROC_Curve.png` | MobileNetV2 ROC curves |
| 15 | `Figure_15_MobileNetV2_Sample_Predictions.png` | MobileNetV2 predictions |
| — | `Figure_Methodology_Flowchart.png` | Pipeline methodology |
| — | `Figure_Model_Comparison.png` | Side-by-side bar chart |

## Metrics Files (CSV)

All CSVs in `results/`:

| File | Contents |
|------|----------|
| `dataset_statistics.csv` | Per-class image counts per split |
| `cnn_metrics.csv` | CNN accuracy, precision, recall, F1 |
| `mobilenet_metrics.csv` | MobileNetV2 metrics |
| `model_comparison.csv` | Side-by-side comparison |
| `cnn_classification_report.csv` | CNN per-class report |
| `mobilenet_classification_report.csv` | MobileNetV2 per-class report |
| `cnn_predictions.csv` | CNN per-image predictions |
| `mobilenet_predictions.csv` | MobileNetV2 per-image predictions |
| `cnn_history.csv` | Training history per epoch |
| `mobilenet_history.csv` | Training history per epoch |
| `cnn_training_log.csv` | Training log with callbacks |
| `mobilenet_training_log.csv` | Training log with callbacks |
| `cnn_experiment_log.csv` | Experiment metadata |
| `class_weights.csv` | Computed inverse-frequency weights |
| `image_resolution.csv` | Image dimension analysis |
