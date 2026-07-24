import os, sys, warnings, argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

IMG_SIZE = 224
BATCH_SIZE = 32
CLASS_NAMES = ['blast', 'healthy', 'insect', 'leaf_folder', 'scald', 'stripes', 'tungro']

def load_test_images(test_dir):
    paths, filenames = [], []
    for f in sorted(os.listdir(test_dir)):
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
            paths.append(os.path.join(test_dir, f))
            filenames.append(f)
    return paths, filenames

def create_dataset(paths, batch_size=BATCH_SIZE):
    def gen():
        for p in paths:
            img = tf.keras.preprocessing.image.load_img(p, target_size=(IMG_SIZE, IMG_SIZE))
            img = tf.keras.preprocessing.image.img_to_array(img) / 255.0
            yield img
    ds = tf.data.Dataset.from_generator(gen, output_types=tf.float32,
                                         output_shapes=(IMG_SIZE, IMG_SIZE, 3))
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

def predict(model_path, test_dir, output_csv, model_type='cnn'):
    print(f'Loading model from {model_path} ...')
    model = tf.keras.models.load_model(model_path)

    paths, filenames = load_test_images(test_dir)
    print(f'Found {len(paths)} test images in {test_dir}')

    ds = create_dataset(paths)
    preds = model.predict(ds, verbose=1)
    pred_classes = np.argmax(preds, axis=1)
    confidences = np.max(preds, axis=1)

    results = pd.DataFrame({
        'image_id': filenames,
        'predicted_class': [CLASS_NAMES[i] for i in pred_classes],
        'confidence': confidences
    })
    results.to_csv(output_csv, index=False)
    print(f'Saved predictions to {output_csv}')
    print(results.head())
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Kaggle inference on rice disease test set')
    parser.add_argument('--model', required=True, help='Path to .keras model file')
    parser.add_argument('--test_dir', required=True, help='Directory with test images')
    parser.add_argument('--output', default='submission.csv', help='Output CSV path')
    parser.add_argument('--model_type', default='cnn', choices=['cnn', 'mobilenet'])
    args = parser.parse_args()

    predict(args.model, args.test_dir, args.output, args.model_type)
