import tensorflow as tf
from src.utils import IMG_SIZE

def normalize_image(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def create_preprocessing_pipeline(ds):
    return ds.map(normalize_image, num_parallel_calls=tf.data.AUTOTUNE)

def get_class_weights(ds, class_names):
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np
    labels = []
    for _, batch_labels in ds.unbatch():
        labels.append(np.argmax(batch_labels.numpy()))
    labels = np.array(labels)
    classes = np.arange(len(class_names))
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=labels)
    return dict(enumerate(weights))
