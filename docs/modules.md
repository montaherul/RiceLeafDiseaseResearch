# API Reference

## `src.utils`

Constants and shared utilities.

```python
from src.utils import (
    CLASS_NAMES,         # ['blast', 'healthy', 'insect', 'leaf_folder', 'scald', 'stripes', 'tungro']
    NUM_CLASSES,         # 7
    IMG_SIZE,            # 224
    BATCH_SIZE,          # 32
    EPOCHS_CNN,          # 25
    EPOCHS_MOBILENET,    # 25
    PROJECT_ROOT,
    DATASET_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    MODELS_DIR
)
```

**Functions:**

| Function | Description |
|----------|-------------|
| `save_figure(fig, filename, dpi=300)` | Save matplotlib figure to `figures/` |
| `save_csv(df, filename)` | Save DataFrame to `results/` |
| `save_experiment_log(params, filename)` | Append experiment log |
| `plot_training_history(history, title_prefix)` | Plot accuracy/loss curves |
| `plot_confusion_matrix(cm, class_names, title, save_name)` | Heatmap confusion matrix |
| `plot_roc_curve(fpr, tpr, roc_auc, class_names, title, save_name)` | Multi-class ROC |
| `plot_precision_recall_curve(...)` | Multi-class PR curves |

---

## `src.data_loader`

```python
from src.data_loader import load_dataset, get_dataset_statistics
```

| Function | Description |
|----------|-------------|
| `load_dataset(split, shuffle, augment)` | Returns `tf.data.Dataset` for train/val/test |
| `get_dataset_statistics()` | Returns DataFrame with per-class counts per split |
| `count_images_per_class(data_dir)` | Count images in each class subdirectory |

**Parameters for `load_dataset`:**
- `split`: `'train'`, `'val'`, or `'test'`
- `shuffle`: bool, enable shuffling
- `augment`: bool, apply random flip/rotation/zoom/contrast

---

## `src.preprocessing`

```python
from src.preprocessing import normalize_image, get_class_weights
```

| Function | Description |
|----------|-------------|
| `normalize_image(image, label)` | Scale pixel values to [0, 1] |
| `get_class_weights(ds, class_names)` | Compute inverse-frequency class weights |

---

## `src.cnn_model`

```python
from src.cnn_model import build_cnn, compile_cnn
```

| Function | Description |
|----------|-------------|
| `build_cnn(input_shape, num_classes)` | Build 4-block CNN architecture |
| `compile_cnn(model, learning_rate)` | Compile with Adam + categorical crossentropy |

**Architecture (224×224×3 → 7):**
```
Input → Conv2D 32 → BN → MaxPool → Dropout(0.25)
      → Conv2D 64 → BN → MaxPool → Dropout(0.25)
      → Conv2D 128 → BN → MaxPool → Dropout(0.25)
      → Conv2D 256 → BN → MaxPool → Dropout(0.25)
      → GlobalAvgPool → Dense 512 → BN → Dropout(0.5)
      → Softmax 7
```

---

## `src.mobilenetv2_model`

```python
from src.mobilenetv2_model import build_mobilenetv2, compile_mobilenetv2, finetune_mobilenetv2
```

| Function | Description |
|----------|-------------|
| `build_mobilenetv2(input_shape, num_classes, freeze_backbone, weights)` | Build MobileNetV2 with custom head |
| `compile_mobilenetv2(model, learning_rate)` | Compile with Adam |
| `finetune_mobilenetv2(model, base_model, learning_rate)` | Unfreeze top layers for fine-tuning |

---

## `src.train`

```python
from src.train import train_model, train_model_with_weights
```

| Function | Description |
|----------|-------------|
| `train_model(model, train_ds, val_ds, model_name, epochs)` | Standard training |
| `train_model_with_weights(model, train_ds, val_ds, class_weights, model_name, epochs)` | Training with class weights |

**Callbacks used:**
- `ModelCheckpoint` — saves best model to `models/{name}_best.keras`
- `ReduceLROnPlateau` — reduces LR by 0.5 on val_loss plateau
- `EarlyStopping` — patience of 7 on val_accuracy
- `CSVLogger` — logs to `results/{name}_training_log.csv`

---

## `src.evaluate`

```python
from src.evaluate import evaluate_model, plot_sample_predictions, plot_misclassified
```

| Function | Description |
|----------|-------------|
| `evaluate_model(model, test_ds, model_name)` | Full evaluation: predictions, CM, ROC, PR, metrics CSV |
| `plot_sample_predictions(test_ds, model, model_name, num_samples)` | Grid of 16 predictions |
| `plot_misclassified(test_ds, model, model_name, num_samples)` | Grid of misclassified samples |
