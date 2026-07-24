import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import time
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, 'dataset')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'figures')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
PAPER_DIR = os.path.join(PROJECT_ROOT, 'paper')
LOGS_DIR = os.path.join(PROJECT_ROOT, 'logs')
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, 'notebooks')

CLASS_NAMES = ['blast', 'healthy', 'insect', 'leaf_folder', 'scald', 'stripes', 'tungro']
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_CNN = 25
EPOCHS_MOBILENET = 25

def create_dirs():
    for d in [FIGURES_DIR, MODELS_DIR, RESULTS_DIR, PAPER_DIR, LOGS_DIR]:
        os.makedirs(d, exist_ok=True)

def get_class_name_from_index(idx):
    return CLASS_NAMES[idx]

def get_index_from_class_name(name):
    return CLASS_NAMES.index(name)

def save_figure(fig, filename, dpi=300):
    create_dirs()
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return path

def save_csv(df, filename):
    create_dirs()
    path = os.path.join(RESULTS_DIR, filename)
    df.to_csv(path, index=False)
    return path

def save_model_summary(model, filename):
    create_dirs()
    path = os.path.join(RESULTS_DIR, filename)
    stringlist = []
    model.summary(print_fn=lambda x: stringlist.append(x))
    summary = '\n'.join(stringlist)
    with open(path, 'w') as f:
        f.write(summary)
    return path

def plot_training_history(history, title_prefix='CNN', save=True):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', marker='o')
    ax1.set_title(f'{title_prefix} Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(history.history['loss'], label='Train Loss', marker='o')
    ax2.plot(history.history['val_loss'], label='Val Loss', marker='o')
    ax2.set_title(f'{title_prefix} Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()

    if save:
        acc_path = save_figure(fig, f'{title_prefix.lower()}_accuracy.png')
        return fig, acc_path
    return fig, None

def plot_confusion_matrix(cm, class_names, title='Confusion Matrix', save_name=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names,
                yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    plt.tight_layout()
    if save_name:
        save_figure(fig, save_name)
    return fig

def plot_roc_curve(fpr, tpr, roc_auc, class_names, title='ROC Curve', save_name=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    for i in range(len(class_names)):
        ax.plot(fpr[i], tpr[i], color=colors[i], lw=2,
                label=f'{class_names[i]} (AUC = {roc_auc[i]:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True)
    plt.tight_layout()
    if save_name:
        save_figure(fig, save_name)
    return fig

def plot_precision_recall_curve(precision, recall, avg_precision, class_names,
                                 title='Precision-Recall Curve', save_name=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    for i in range(len(class_names)):
        ax.plot(recall[i], precision[i], color=colors[i], lw=2,
                label=f'{class_names[i]} (AP = {avg_precision[i]:.3f})')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(title)
    ax.legend(loc='lower left')
    ax.grid(True)
    plt.tight_layout()
    if save_name:
        save_figure(fig, save_name)
    return fig

def save_experiment_log(params, filename='experiment_log.csv'):
    create_dirs()
    path = os.path.join(RESULTS_DIR, filename)
    df = pd.DataFrame([params])
    if os.path.exists(path):
        existing = pd.read_csv(path)
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(path, index=False)
    return path
