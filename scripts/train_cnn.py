import os, sys, warnings, time, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

COLAB = 'google.colab' in sys.modules
if COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    ROOT = '/content/drive/MyDrive/RiceDiseaseResearch'
else:
    ROOT = os.path.dirname(os.getcwd())

for d in ['figures', 'models', 'results']:
    os.makedirs(os.path.join(ROOT, d), exist_ok=True)

IMG_SIZE, BATCH_SIZE, EPOCHS = 224, 32, 25
DATASET_DIR = os.path.join(ROOT, 'dataset')
CLASS_NAMES = sorted(os.listdir(os.path.join(DATASET_DIR, 'train')))
NUM_CLASSES = len(CLASS_NAMES)

def load_ds(split, shuffle=False):
    ds = tf.keras.preprocessing.image_dataset_from_directory(
        os.path.join(DATASET_DIR, split), labels='inferred', label_mode='categorical',
        class_names=CLASS_NAMES, image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, shuffle=shuffle, seed=42)
    return ds.map(lambda x, y: (tf.cast(x, tf.float32)/255.0, y)).cache().prefetch(tf.data.AUTOTUNE)

train_ds = load_ds('train', True)
val_ds = load_ds('val')
test_ds = load_ds('test')

aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'), tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.1), tf.keras.layers.RandomContrast(0.1)])
train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y)).cache().prefetch(tf.data.AUTOTUNE)

cnt = np.array([len(os.listdir(os.path.join(DATASET_DIR, 'train', cls))) for cls in CLASS_NAMES])
w = compute_class_weight('balanced', classes=np.arange(NUM_CLASSES), y=np.repeat(np.arange(NUM_CLASSES), cnt))
class_weights = dict(enumerate(w))
pd.DataFrame({'class': CLASS_NAMES, 'weight': w}).to_csv(os.path.join(ROOT, 'results', 'class_weights.csv'), index=False)

def build_cnn():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2), tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2), tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2), tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Conv2D(256, 3, activation='relu', padding='same'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2), tf.keras.layers.Dropout(0.25),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(512, 'relu'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5), tf.keras.layers.Dense(NUM_CLASSES, 'softmax')])

# Resume from log
csv_path = os.path.join(ROOT, 'results', 'cnn_training_log.csv')
model_path = os.path.join(ROOT, 'models', 'cnn_best.keras')
initial_epoch = 0

if os.path.exists(csv_path):
    log_df = pd.read_csv(csv_path)
    if len(log_df) > 0:
        initial_epoch = int(log_df['epoch'].iloc[-1]) + 1
        print(f'Found existing log: {initial_epoch} of {EPOCHS} epochs completed')
    else:
        print('CSV exists but empty, starting fresh')
else:
    print('No existing log found, starting fresh')

if initial_epoch == 0:
    model = build_cnn()
    model.summary()
elif os.path.exists(model_path):
    model = tf.keras.models.load_model(model_path)
    print(f'Loaded saved model from {model_path} for resuming at epoch {initial_epoch}')
else:
    model = build_cnn()
    print('No saved model file found, building fresh')
    model.summary()

try:
    tf.keras.utils.plot_model(model, to_file=os.path.join(ROOT, 'figures', 'Figure_3_CNN_Architecture.png'),
                               show_shapes=True, show_layer_names=True, dpi=100)
except:
    print('plot_model skipped')

model.compile(tf.keras.optimizers.Adam(0.001), 'categorical_crossentropy', ['accuracy'])
cb = [
    tf.keras.callbacks.ModelCheckpoint(model_path,
                                        monitor='val_accuracy', save_best_only=True, mode='max'),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7),
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True),
    tf.keras.callbacks.CSVLogger(csv_path, append=True)]

t = 0
if initial_epoch >= EPOCHS:
    print(f'Training already complete ({initial_epoch}/{EPOCHS} epochs). Skipping fit.')
    hist_df = pd.read_csv(csv_path)
    hist_dict = hist_df.to_dict(orient='list')
    for k in ['accuracy', 'val_accuracy']:
        if k not in hist_dict:
            hist_dict[k] = [0.0] * len(hist_df)
    hist = type('', (), {'history': hist_dict})()
else:
    start = time.time()
    hist = model.fit(train_ds, epochs=EPOCHS, initial_epoch=initial_epoch, class_weight=class_weights, callbacks=cb, verbose=1, validation_data=val_ds)
    t = time.time() - start
    print(f'Done in {t:.1f}s ({t/60:.1f} min)')
pd.DataFrame(hist.history).to_csv(os.path.join(ROOT, 'results', 'cnn_history.csv'), index=False)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
a1.plot(hist.history['accuracy'], label='Train', marker='o')
a1.plot(hist.history['val_accuracy'], label='Val', marker='o')
a1.set_title('CNN Accuracy'); a1.legend(); a1.grid(True)
a2.plot(hist.history['loss'], label='Train', marker='o')
a2.plot(hist.history['val_loss'], label='Val', marker='o')
a2.set_title('CNN Loss'); a2.legend(); a2.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(ROOT, 'figures', 'Figure_4_CNN_Accuracy.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(ROOT, 'figures', 'Figure_5_CNN_Loss.png'), dpi=300, bbox_inches='tight')
plt.show()

pd.DataFrame([{'model': 'CNN', 'epochs': len(hist.history['loss']),
    'best_val_acc': max(hist.history['val_accuracy']),
    'training_time_sec': round(t, 1)}]).to_csv(os.path.join(ROOT, 'results', 'cnn_experiment_log.csv'), index=False)

print('Done.')
