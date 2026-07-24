import os
import tensorflow as tf
import pandas as pd
from src.utils import DATASET_DIR, CLASS_NAMES, IMG_SIZE, BATCH_SIZE

def count_images_per_class(data_dir):
    records = []
    for cls in sorted(os.listdir(data_dir)):
        cls_path = os.path.join(data_dir, cls)
        if os.path.isdir(cls_path):
            count = len([f for f in os.listdir(cls_path)
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))])
            records.append({'class': cls, 'count': count})
    return pd.DataFrame(records)

def get_dataset_statistics():
    stats = []
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(DATASET_DIR, split)
        if os.path.exists(split_path):
            df = count_images_per_class(split_path)
            df['split'] = split
            stats.append(df)
    result = pd.concat(stats, ignore_index=True)
    return result.pivot_table(index='class', columns='split', values='count',
                              fill_value=0).reset_index()

def check_image_resolutions(data_dir, max_samples=50):
    import cv2
    records = []
    for cls in sorted(os.listdir(data_dir)):
        cls_path = os.path.join(data_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        files = [f for f in os.listdir(cls_path)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        for f in files[:max_samples]:
            path = os.path.join(cls_path, f)
            img = cv2.imread(path)
            if img is not None:
                h, w = img.shape[:2]
                records.append({'class': cls, 'file': f, 'width': w, 'height': h})
    return pd.DataFrame(records)

def detect_corrupted_images(data_dir):
    import cv2
    corrupted = []
    for cls in sorted(os.listdir(data_dir)):
        cls_path = os.path.join(data_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        for f in os.listdir(cls_path):
            if not f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                continue
            path = os.path.join(cls_path, f)
            try:
                img = cv2.imread(path)
                if img is None:
                    corrupted.append({'class': cls, 'file': f, 'reason': 'imread returned None'})
            except Exception as e:
                corrupted.append({'class': cls, 'file': f, 'reason': str(e)})
    return pd.DataFrame(corrupted)

def load_dataset(split, img_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False,
                 augment=False, cache=True):
    split_path = os.path.join(DATASET_DIR, split)
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Split path not found: {split_path}")

    ds = tf.keras.preprocessing.image_dataset_from_directory(
        split_path,
        labels='inferred',
        label_mode='categorical',
        class_names=CLASS_NAMES,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=42
    )

    if cache:
        ds = ds.cache()

    if augment and split == 'train':
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip('horizontal'),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ])
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
