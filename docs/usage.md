# Usage

## Quick Start (Modular API)

```python
from src.data_loader import load_dataset
from src.cnn_model import build_cnn, compile_cnn
from src.preprocessing import get_class_weights
from src.train import train_model_with_weights
from src.evaluate import evaluate_model

# 1. Load data
train_ds = load_dataset('train', shuffle=True, augment=True)
val_ds = load_dataset('val')
test_ds = load_dataset('test')

# 2. Compute class weights
class_weights = get_class_weights(train_ds, CLASS_NAMES)

# 3. Build and compile
model = build_cnn()
model = compile_cnn(model)

# 4. Train
history, training_time = train_model_with_weights(
    model, train_ds, val_ds,
    class_weights=class_weights,
    model_name='cnn'
)

# 5. Evaluate
metrics = evaluate_model(model, test_ds, model_name='cnn')
print(f"Accuracy: {metrics['accuracy']:.4f}")
```

## Training Script

```bash
# Train CNN from scratch
python scripts/train_cnn.py

# Train with custom parameters (edit script variables):
#   IMG_SIZE = 224
#   BATCH_SIZE = 32
#   EPOCHS = 25
```

The script supports resuming from checkpoints automatically if `models/cnn_best.keras` exists.

## Kaggle Inference

```bash
python scripts/kaggle_submission.py \
    --model models/cnn_best.keras \
    --test_dir dataset/test \
    --output submission.csv
```

Arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | required | Path to `.keras` model file |
| `--test_dir` | required | Directory of test images |
| `--output` | submission.csv | Output CSV path |
| `--model_type` | cnn | `cnn` or `mobilenet` |

Output CSV format:

```csv
image_id,predicted_class,confidence
img001.jpg,blast,0.9234
img002.jpg,healthy,0.8712
```

## Notebooks

```bash
jupyter notebook notebooks/
```

Open sequentially:
1. `01_Dataset_Preprocessing.ipynb`
2. `02_Baseline_CNN.ipynb`
3. `03_CNN_Evaluation.ipynb`
4. `04_MobileNetV2.ipynb`
5. `05_Model_Comparison.ipynb`

For Kaggle, use the monolithic `notebookkaggle.ipynb`.

## Training CNN Only (MobileNetV2)

```python
from src.mobilenetv2_model import build_mobilenetv2, compile_mobilenetv2

model, base_model = build_mobilenetv2(freeze_backbone=True)
model = compile_mobilenetv2(model)
history, time = train_model_with_weights(
    model, train_ds, val_ds,
    class_weights=class_weights,
    model_name='mobilenet'
)
```

## Fine-tuning MobileNetV2

```python
from src.mobilenetv2_model import finetune_mobilenetv2

model = finetune_mobilenetv2(model, base_model, learning_rate=1e-5)
history = model.fit(train_ds, epochs=10, validation_data=val_ds)
```
