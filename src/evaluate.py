import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_curve, auc, precision_recall_curve,
                             average_precision_score)
from src.utils import (CLASS_NAMES, FIGURES_DIR, RESULTS_DIR, save_csv, save_figure,
                       plot_confusion_matrix, plot_roc_curve,
                       plot_precision_recall_curve)

def predict_model(model, test_ds):
    y_true = []
    y_pred_probs = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred_probs.append(preds)
        y_true.append(labels.numpy())

    y_true = np.concatenate(y_true, axis=0)
    y_pred_probs = np.concatenate(y_pred_probs, axis=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true_idx = np.argmax(y_true, axis=1)

    return y_true_idx, y_pred, y_pred_probs

def save_predictions(y_true, y_pred, y_pred_probs, filename='predictions.csv'):
    records = []
    for i in range(len(y_true)):
        records.append({
            'true_class': CLASS_NAMES[y_true[i]],
            'predicted_class': CLASS_NAMES[y_pred[i]],
            'correct': y_true[i] == y_pred[i],
            'confidence': float(np.max(y_pred_probs[i]))
        })
    for i, cls in enumerate(CLASS_NAMES):
        records[-1][f'prob_{cls}'] = float(y_pred_probs[-1][i])
    df = pd.DataFrame(records)
    return save_csv(df, filename)

def evaluate_model(model, test_ds, model_name='cnn'):
    y_true, y_pred, y_pred_probs = predict_model(model, test_ds)

    predictions_df = save_predictions(y_true, y_pred, y_pred_probs,
                                      f'{model_name}_predictions.csv')

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, CLASS_NAMES,
                          title=f'{model_name.upper()} Confusion Matrix',
                          save_name=f'{model_name}_confusion_matrix.png')

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                   output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    save_csv(report_df, f'{model_name}_classification_report.csv')

    accuracy = np.mean(y_true == y_pred)
    precision = report['macro avg']['precision']
    recall = report['macro avg']['recall']
    f1 = report['macro avg']['f1-score']

    metrics_df = pd.DataFrame([{
        'model': model_name,
        'accuracy': round(accuracy, 4),
        'precision_macro': round(precision, 4),
        'recall_macro': round(recall, 4),
        'f1_macro': round(f1, 4)
    }])
    save_csv(metrics_df, f'{model_name}_metrics.csv')

    n_classes = len(CLASS_NAMES)
    y_true_bin = tf.keras.utils.to_categorical(y_true, num_classes=n_classes)

    fpr = {}
    tpr = {}
    roc_auc = {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plot_roc_curve(fpr, tpr, roc_auc, CLASS_NAMES,
                   title=f'{model_name.upper()} ROC Curve',
                   save_name=f'{model_name}_roc_curve.png')

    precision_curves = {}
    recall_curves = {}
    avg_precision = {}
    for i in range(n_classes):
        precision_curves[i], recall_curves[i], _ = precision_recall_curve(
            y_true_bin[:, i], y_pred_probs[:, i])
        avg_precision[i] = average_precision_score(y_true_bin[:, i], y_pred_probs[:, i])

    plot_precision_recall_curve(
        precision_curves, recall_curves, avg_precision, CLASS_NAMES,
        title=f'{model_name.upper()} Precision-Recall Curve',
        save_name=f'{model_name}_pr_curve.png'
    )

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'cm': cm,
        'y_true': y_true,
        'y_pred': y_pred,
        'y_pred_probs': y_pred_probs,
        'classification_report': report
    }

    return metrics

def plot_sample_predictions(test_ds, model, model_name='cnn', num_samples=16):
    import matplotlib.pyplot as plt
    images, labels = next(iter(test_ds))
    preds = model.predict(images, verbose=0)
    pred_classes = np.argmax(preds, axis=1)
    true_classes = np.argmax(labels.numpy(), axis=1)

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.flatten()
    for i in range(min(num_samples, len(images))):
        axes[i].imshow(images[i].numpy().astype('uint8'))
        color = 'green' if pred_classes[i] == true_classes[i] else 'red'
        axes[i].set_title(f"True: {CLASS_NAMES[true_classes[i]]}\nPred: {CLASS_NAMES[pred_classes[i]]}",
                          color=color, fontsize=9)
        axes[i].axis('off')
    plt.tight_layout()
    save_figure(fig, f'{model_name}_sample_predictions.png')

def plot_misclassified(test_ds, model, model_name='cnn', num_samples=16):
    import matplotlib.pyplot as plt
    misclassified = []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        pred_classes = np.argmax(preds, axis=1)
        true_classes = np.argmax(labels.numpy(), axis=1)
        for j in range(len(images)):
            if pred_classes[j] != true_classes[j]:
                misclassified.append((images[j], true_classes[j], pred_classes[j],
                                      np.max(preds[j])))
        if len(misclassified) >= num_samples:
            break

    n = min(num_samples, len(misclassified))
    if n == 0:
        return
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.flatten()
    for i in range(n):
        img, true_cls, pred_cls, conf = misclassified[i]
        axes[i].imshow(img.numpy().astype('uint8'))
        axes[i].set_title(f"True: {CLASS_NAMES[true_cls]}\nPred: {CLASS_NAMES[pred_cls]} ({conf:.2f})",
                          color='red', fontsize=9)
        axes[i].axis('off')
    for i in range(n, len(axes)):
        axes[i].axis('off')
    plt.tight_layout()
    save_figure(fig, f'{model_name}_misclassified.png')
