import os
import time
import tensorflow as tf
import pandas as pd
from src.utils import MODELS_DIR, RESULTS_DIR, save_csv, save_experiment_log, EPOCHS_CNN, EPOCHS_MOBILENET

def get_callbacks(model_name='cnn', patience=7):
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(MODELS_DIR, f'{model_name}_best.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.CSVLogger(
            os.path.join(RESULTS_DIR, f'{model_name}_training_log.csv')
        )
    ]
    return callbacks

def train_model(model, train_ds, val_ds, model_name='cnn', epochs=25):
    callbacks = get_callbacks(model_name=model_name)

    start_time = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    training_time = time.time() - start_time

    history_df = pd.DataFrame(history.history)
    save_csv(history_df, f'{model_name}_history.csv')

    experiment_params = {
        'model': model_name,
        'epochs_completed': len(history.history['loss']),
        'best_val_accuracy': max(history.history['val_accuracy']),
        'final_val_accuracy': history.history['val_accuracy'][-1],
        'training_time_seconds': round(training_time, 2),
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    save_experiment_log(experiment_params, f'{model_name}_training_log.csv')

    return history, training_time

def train_model_with_weights(model, train_ds, val_ds, class_weights, model_name='cnn', epochs=25):
    callbacks = get_callbacks(model_name=model_name)

    start_time = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    training_time = time.time() - start_time

    history_df = pd.DataFrame(history.history)
    save_csv(history_df, f'{model_name}_history.csv')

    experiment_params = {
        'model': model_name,
        'epochs_completed': len(history.history['loss']),
        'best_val_accuracy': max(history.history['val_accuracy']),
        'final_val_accuracy': history.history['val_accuracy'][-1],
        'training_time_seconds': round(training_time, 2),
        'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    save_experiment_log(experiment_params, f'{model_name}_training_log.csv')

    return history, training_time
