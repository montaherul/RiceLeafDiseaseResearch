# Models

## Custom CNN

A lightweight convolutional neural network designed for rice leaf disease classification.

```
Layer                  Output Shape       Params
─────────────────────────────────────────────────
Input                  (224, 224, 3)      0
Conv2D 32, 3×3, ReLU   (224, 224, 32)     896
BatchNormalization     (224, 224, 32)     128
MaxPooling2D 2×2       (112, 112, 32)     0
Dropout 0.25           (112, 112, 32)     0
Conv2D 64, 3×3, ReLU   (112, 112, 64)     18,496
BatchNormalization     (112, 112, 64)     256
MaxPooling2D 2×2       (56, 56, 64)       0
Dropout 0.25           (56, 56, 64)       0
Conv2D 128, 3×3, ReLU  (56, 56, 128)      73,856
BatchNormalization     (56, 56, 128)      512
MaxPooling2D 2×2       (28, 28, 128)      0
Dropout 0.25           (28, 28, 128)      0
Conv2D 256, 3×3, ReLU  (28, 28, 256)      295,168
BatchNormalization     (28, 28, 256)      1,024
MaxPooling2D 2×2       (14, 14, 256)      0
Dropout 0.25           (14, 14, 256)      0
GlobalAveragePooling2D (256)              0
Dense 512, ReLU        (512)              131,584
BatchNormalization     (512)              2,048
Dropout 0.5            (512)              0
Dense 7, Softmax       (7)                3,591
─────────────────────────────────────────────────
Total params: ~527,559
```

**Key design choices:**
- Progressive filter increase (32 → 64 → 128 → 256)
- Batch normalization after each conv layer for training stability
- 25% dropout after each pooling, 50% before the final layer
- Global average pooling instead of flatten (fewer parameters)
- 512-unit dense layer as classifier head

**Training:**
- Optimizer: Adam (lr=0.001)
- Loss: Categorical crossentropy
- Epochs: 25 (with early stopping patience=7)
- Class weights: Inverse frequency
- Data augmentation: Random flip, rotation (0.15), zoom (0.1), contrast (0.1)

---

## MobileNetV2 (Transfer Learning)

MobileNetV2 pretrained on ImageNet, used as a frozen feature extractor.

```
Layer                  Output Shape       Params
─────────────────────────────────────────────────
Input                  (224, 224, 3)      0
MobileNetV2 (frozen)   (7, 7, 1280)       3,538,984
GlobalAveragePooling2D (1280)             0
Dense 256, ReLU        (256)              327,936
BatchNormalization     (256)              1,024
Dropout 0.5            (256)              0
Dense 7, Softmax       (7)                1,799
─────────────────────────────────────────────────
Total params: ~3.87M
Trainable params: ~330,759
Non-trainable params: ~3.54M
```

**Key design choices:**
- Frozen ImageNet backbone (no fine-tuning)
- 256-unit dense head with batch norm and dropout
- `preprocess_input` applied to match MobileNetV2's expected input distribution

**Training:**
- Optimizer: Adam (lr=0.001)
- Loss: Sparse categorical crossentropy
- Epochs: 25
- Only the classification head is trained

---

## Comparison

| Property | Custom CNN | MobileNetV2 |
|----------|-----------|-------------|
| Total parameters | 0.53M | 3.87M |
| Trainable params | 0.53M | 0.33M |
| Test accuracy | 71.35% | 33.48% |
| Macro F1 | 0.645 | 0.207 |
| Training time | ~15 min (GPU) | ~10 min (GPU) |
| Inference speed | Fast | Moderate |

**Why CNN outperforms MobileNetV2:**
- Domain-specific features: CNN learns leaf lesion patterns from scratch
- Dataset mismatch: ImageNet features (objects, animals) don't transfer well to leaf disease
- Architecture fit: CNN's progressive filter sizing matches the multi-scale nature of leaf lesions
