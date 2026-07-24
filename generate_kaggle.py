import json, os

OUT = r"D:\ai research\RiceDiseaseResearch\notebooks"
os.makedirs(OUT, exist_ok=True)

def md(s):
    return {"cell_type":"markdown","metadata":{"id":"auto"},
            "source":[l+'\n' if not l.endswith('\n') else l for l in s.split('\n')],
            "execution_count":None,"outputs":[]}

def code(s):
    return {"cell_type":"code","metadata":{"id":"auto"},
            "source":[l+'\n' if not l.endswith('\n') else l for l in s.split('\n')],
            "execution_count":None,"outputs":[]}

SETUP = """import os, sys, warnings, time, random, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import cv2
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_curve, auc, precision_recall_curve,
                             average_precision_score)

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# --- Kaggle path auto-detect ---
from pathlib import Path
ROOT = '/kaggle/input/datasets/montaherulislam/ricediseaseresearch'
candidates = []
for p in Path(ROOT).rglob('*'):
    if p.name in ('train','val','test') and p.is_dir():
        candidates.append(str(p.parent))
from collections import Counter
if candidates:
    DATASET_DIR = Counter(candidates).most_common(1)[0][0]
else:
    DATASET_DIR = ROOT
print(f'DATASET_DIR = {DATASET_DIR}')
print('Root contents:', [str(p.name) for p in Path(ROOT).iterdir()])

for d in ['/kaggle/working/figures','/kaggle/working/models',
          '/kaggle/working/results','/kaggle/working/paper']:
    os.makedirs(d, exist_ok=True)

IMG_SIZE, BATCH_SIZE, EPOCHS = 224, 32, 25
CLASS_NAMES = sorted(os.listdir(os.path.join(DATASET_DIR, 'train')))
NUM_CLASSES = len(CLASS_NAMES)
print(f'Classes ({NUM_CLASSES}): {CLASS_NAMES}')
print(f'TensorFlow: {tf.__version__}')
print(f'GPU: {"Available" if tf.config.list_physical_devices("GPU") else "NOT Available"}')"""

LOAD_DS = """
def load_ds(split, shuffle=False):
    paths, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(DATASET_DIR, split, cls)
        for f in os.listdir(cls_dir):
            if f.lower().endswith(('.png','.jpg','.jpeg')):
                paths.append(os.path.join(cls_dir, f))
                labels.append(idx)
    def gen():
        for p, l in zip(paths, labels):
            img = cv2.imread(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            yield img.astype(np.float32)/255.0, l
    ds = tf.data.Dataset.from_generator(gen, output_types=(tf.float32, tf.int32),
                                         output_shapes=([IMG_SIZE,IMG_SIZE,3], []))
    if shuffle: ds = ds.shuffle(len(paths), seed=42)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
"""

cells = [
md("# Rice Leaf Disease Classification - Full Pipeline\n\nKaggle version. Runs all steps 1-71."),
md("## Setup"),
code(SETUP),

md("## 1. Dataset Inspection"),
code(LOAD_DS + """
train_ds = load_ds('train', True); val_ds = load_ds('val'); test_ds = load_ds('test')
"""),
code("""
# Dataset statistics
rows = []
for cls in CLASS_NAMES:
    row = {'Class': cls}
    for split in ['train','val','test']:
        row[split] = len(os.listdir(os.path.join(DATASET_DIR, split, cls)))
    row['Total'] = row['train']+row['val']+row['test']
    rows.append(row)
stats_df = pd.DataFrame(rows)
stats_df.to_csv('/kaggle/working/results/dataset_statistics.csv', index=False)
print(stats_df)
print(f'Total: {stats_df["Total"].sum()}')
"""),
code("""
# Figure 1: Sample images
plt.figure(figsize=(16, 10))
for i, cls in enumerate(CLASS_NAMES):
    f = random.choice(os.listdir(os.path.join(DATASET_DIR, 'train', cls)))
    img = plt.imread(os.path.join(DATASET_DIR, 'train', cls, f))
    plt.subplot(2,4,i+1); plt.imshow(img); plt.title(cls,fontsize=12,fontweight='bold'); plt.axis('off')
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_1_Dataset_Samples.png', dpi=300, bbox_inches='tight')
plt.show()
"""),
code("""
# Figure 2: Class distribution
plt.figure(figsize=(12,6))
plt.bar(stats_df['Class'], stats_df['Total'], color=plt.cm.viridis(np.linspace(0.2,0.8,NUM_CLASSES)))
plt.xticks(rotation=45,ha='right'); plt.ylabel('Images'); plt.title('Class Distribution')
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_2_Class_Distribution.png', dpi=300, bbox_inches='tight')
plt.show()
"""),
code("""
# Image resolution check
rec = []
for cls in CLASS_NAMES:
    for f in os.listdir(os.path.join(DATASET_DIR, 'train', cls))[:30]:
        img = cv2.imread(os.path.join(DATASET_DIR, 'train', cls, f))
        if img is not None:
            h,w = img.shape[:2]; rec.append({'class':cls,'file':f,'width':w,'height':h})
res_df = pd.DataFrame(rec)
if not res_df.empty:
    res_df.to_csv('/kaggle/working/results/image_resolution.csv', index=False)
    print(res_df.describe())
"""),

code("""
# Figure 3: Class distribution pie chart
plt.figure(figsize=(10,8))
colors = plt.cm.viridis(np.linspace(0.2, 0.8, NUM_CLASSES))
plt.pie(stats_df['Total'], labels=stats_df['Class'], autopct='%1.1f%%', colors=colors,
        startangle=140, textprops={'fontsize':10})
plt.title('Dataset Class Distribution')
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_3_Class_Distribution_Pie.png', dpi=300, bbox_inches='tight')
plt.show()
"""),
md("## 2. CNN Training"),
code("""
import numpy as np
cnt = np.array([len(os.listdir(os.path.join(DATASET_DIR, 'train', cls))) for cls in CLASS_NAMES])
w = compute_class_weight('balanced', classes=np.arange(NUM_CLASSES), y=np.repeat(np.arange(NUM_CLASSES), cnt))
class_weights = dict(enumerate(w))
pd.DataFrame({'class':CLASS_NAMES,'weight':w}).to_csv('/kaggle/working/results/class_weights.csv', index=False)
"""),
code("""
# Augmentation
def augment_image(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.1)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    return img, label
train_ds_aug = train_ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
"""),
code("""
# Build or load CNN with resume support
import numpy as np
csv_path = '/kaggle/working/results/cnn_training_log.csv'
model_path = '/kaggle/working/models/cnn_best.keras'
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

def build_cnn():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(IMG_SIZE,IMG_SIZE,3)),
        tf.keras.layers.Conv2D(32,3,activation='relu',padding='same'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2), tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Conv2D(64,3,activation='relu',padding='same'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2), tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Conv2D(128,3,activation='relu',padding='same'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2), tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Conv2D(256,3,activation='relu',padding='same'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2), tf.keras.layers.Dropout(0.25),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(512,'relu'), tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5), tf.keras.layers.Dense(NUM_CLASSES,'softmax')])

if initial_epoch == 0:
    model_cnn = build_cnn()
    model_cnn.summary()
elif os.path.exists(model_path):
    model_cnn = tf.keras.models.load_model(model_path)
    print(f'Loaded saved model from {model_path} for resuming at epoch {initial_epoch}')
else:
    model_cnn = build_cnn()
    print('No saved model file found, building fresh')
    model_cnn.summary()
"""),
code("""
model_cnn.compile(tf.keras.optimizers.Adam(0.001), 'sparse_categorical_crossentropy', metrics=['accuracy'])
cb_cnn = [
    tf.keras.callbacks.ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, mode='max'),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7),
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True, mode='max'),
    tf.keras.callbacks.CSVLogger(csv_path, append=True)]
"""),
code("""
t_cnn = 0
if initial_epoch >= EPOCHS:
    print(f'Training already complete ({initial_epoch}/{EPOCHS} epochs). Skipping fit.')
    hist_df = pd.read_csv(csv_path)
    hist_dict = hist_df.to_dict(orient='list')
    for k in ['accuracy', 'val_accuracy']:
        if k not in hist_dict:
            hist_dict[k] = [0.0] * len(hist_df)
    hist_cnn = type('', (), {'history': hist_dict})()
else:
    start = time.time()
    hist_cnn = model_cnn.fit(train_ds_aug, epochs=EPOCHS, initial_epoch=initial_epoch, callbacks=cb_cnn, verbose=1, validation_data=val_ds)
    t_cnn = time.time() - start
    print(f'CNN done in {t_cnn:.1f}s ({t_cnn/60:.1f} min)')
pd.DataFrame(hist_cnn.history).to_csv('/kaggle/working/results/cnn_history.csv', index=False)
"""),
code("""
pd.DataFrame([{'model':'CNN','epochs':len(hist_cnn.history['loss']),
    'best_val_acc':max(hist_cnn.history['val_accuracy']),
    'training_time_sec':round(t_cnn,1)}]).to_csv('/kaggle/working/results/cnn_experiment_log.csv', index=False)

# Figures 4 & 5
fig,(a1,a2)=plt.subplots(1,2,figsize=(14,5))
a1.plot(hist_cnn.history['accuracy'],label='Train',marker='o')
a1.plot(hist_cnn.history['val_accuracy'],label='Val',marker='o')
a1.set_title('CNN Accuracy'); a1.legend(); a1.grid(True)
a2.plot(hist_cnn.history['loss'],label='Train',marker='o')
a2.plot(hist_cnn.history['val_loss'],label='Val',marker='o')
a2.set_title('CNN Loss'); a2.legend(); a2.grid(True)
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_4_CNN_Accuracy.png',dpi=300,bbox_inches='tight')
plt.savefig('/kaggle/working/figures/Figure_5_CNN_Loss.png',dpi=300,bbox_inches='tight')
plt.show()
"""),

md("## 3. CNN Evaluation"),
code("""
# Load best CNN
cnn = tf.keras.models.load_model('/kaggle/working/models/cnn_best.keras')
yt_list,yp_list=[],[]
for imgs,lbls in test_ds:
    yp_list.append(cnn.predict(imgs,verbose=0))
    yt_list.append(lbls.numpy())
yt=np.concatenate(yt_list); yp=np.concatenate(yp_list)
ypi=yp.argmax(1); acc_cnn=np.mean(yt==ypi)
print(f'CNN Test Accuracy: {acc_cnn:.4f}')

pd.DataFrame({'true':[CLASS_NAMES[i] for i in yt],
              'pred':[CLASS_NAMES[i] for i in ypi],
              'correct':(yt==ypi).astype(int)}).to_csv('/kaggle/working/results/cnn_predictions.csv',index=False)
"""),
code("""
# Figure 6: Confusion Matrix
cm=confusion_matrix(yt,ypi)
plt.figure(figsize=(10,8))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES)
plt.title('CNN Confusion Matrix')
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_6_CNN_Confusion_Matrix.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
rpt=classification_report(yt,ypi,target_names=CLASS_NAMES,output_dict=True)
pd.DataFrame(rpt).transpose().to_csv('/kaggle/working/results/cnn_classification_report.csv')
pd.DataFrame([{'model':'CNN','accuracy':round(acc_cnn,4),
    'precision_macro':round(rpt['macro avg']['precision'],4),
    'recall_macro':round(rpt['macro avg']['recall'],4),
    'f1_macro':round(rpt['macro avg']['f1-score'],4)}]).to_csv('/kaggle/working/results/cnn_metrics.csv',index=False)
print('CNN Metrics:'); print(pd.DataFrame(rpt).transpose().round(4))
"""),
code("""
# Figure 7: ROC
yb=tf.keras.utils.to_categorical(yt,NUM_CLASSES)
plt.figure(figsize=(10,8))
for i in range(NUM_CLASSES):
    fpr,tpr,_=roc_curve(yb[:,i],yp[:,i])
    plt.plot(fpr,tpr,lw=2,label=f'{CLASS_NAMES[i]} (AUC={auc(fpr,tpr):.3f})')
plt.plot([0,1],[0,1],'k--'); plt.legend(); plt.grid(True)
plt.savefig('/kaggle/working/figures/Figure_7_CNN_ROC_Curve.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
# Figure 8: PR Curve
plt.figure(figsize=(10,8))
for i in range(NUM_CLASSES):
    p,r,_=precision_recall_curve(yb[:,i],yp[:,i])
    plt.plot(r,p,lw=2,label=f'{CLASS_NAMES[i]} (AP={average_precision_score(yb[:,i],yp[:,i]):.3f})')
plt.legend(); plt.grid(True)
plt.savefig('/kaggle/working/figures/Figure_8_CNN_PR_Curve.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
# Figure 9: Sample predictions
fig,ax=plt.subplots(4,4,figsize=(12,12))
for imgs,lbls in test_ds.take(1):
    p=cnn.predict(imgs,verbose=0).argmax(1); t=lbls.numpy()
    for j in range(min(16,len(imgs))):
        ax.flat[j].imshow(imgs[j]); c='green' if p[j]==t[j] else 'red'
        ax.flat[j].set_title(f'True:{CLASS_NAMES[t[j]]}\\nPred:{CLASS_NAMES[p[j]]}',color=c,fontsize=9); ax.flat[j].axis('off')
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_9_CNN_Sample_Predictions.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
# Figure 10: Misclassified
mis=[]
for imgs,lbls in test_ds:
    p=cnn.predict(imgs,verbose=0).argmax(1); t=lbls.numpy()
    for j in range(len(imgs)):
        if p[j]!=t[j]: mis.append((imgs[j],t[j],p[j]))
    if len(mis)>=16: break
fig,ax=plt.subplots(4,4,figsize=(12,12))
for i in range(min(16,len(mis))):
    ax.flat[i].imshow(mis[i][0])
    ax.flat[i].set_title(f'True:{CLASS_NAMES[mis[i][1]]}\\nPred:{CLASS_NAMES[mis[i][2]]}',color='red',fontsize=9); ax.flat[i].axis('off')
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_10_CNN_Misclassified.png',dpi=300,bbox_inches='tight')
plt.show()
"""),

md("## 4. MobileNetV2 Training & Evaluation"),
code("""
# Build MobileNetV2
try:
    base=tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE,IMG_SIZE,3),include_top=False,weights='imagenet')
    print('MobileNetV2 loaded with ImageNet weights')
except Exception as e:
    print(f'Could not download ImageNet weights ({e}), training from scratch')
    base=tf.keras.applications.MobileNetV2(input_shape=(IMG_SIZE,IMG_SIZE,3),include_top=False,weights=None)
base.trainable=False
inp=tf.keras.Input(shape=(IMG_SIZE,IMG_SIZE,3))
x=tf.keras.applications.mobilenet_v2.preprocess_input(inp)
x=base(x,training=False)
x=tf.keras.layers.GlobalAveragePooling2D()(x)
x=tf.keras.layers.Dense(256,'relu')(x); x=tf.keras.layers.BatchNormalization()(x); x=tf.keras.layers.Dropout(0.5)(x)
out=tf.keras.layers.Dense(NUM_CLASSES,'softmax')(x)
model_mob=tf.keras.Model(inputs=inp,outputs=out)
model_mob.summary()
"""),
code("""
model_mob.compile(tf.keras.optimizers.Adam(0.001), 'sparse_categorical_crossentropy', metrics=['accuracy'])
cb_mob=[
    tf.keras.callbacks.ModelCheckpoint('/kaggle/working/models/mobilenet_best.keras',monitor='val_accuracy',save_best_only=True,mode='max'),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.5,patience=3,min_lr=1e-7),
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy',patience=7,restore_best_weights=True),
    tf.keras.callbacks.CSVLogger('/kaggle/working/results/mobilenet_training_log.csv', append=True)]
"""),
code("""
start=time.time()
hist_mob=model_mob.fit(train_ds,epochs=EPOCHS,callbacks=cb_mob,verbose=1,validation_data=val_ds)
t_mob=time.time()-start
print(f'MobileNetV2 done in {t_mob:.1f}s ({t_mob/60:.1f} min)')
pd.DataFrame(hist_mob.history).to_csv('/kaggle/working/results/mobilenet_history.csv',index=False)
"""),
code("""
# Figures 11 & 12
fig,(a1,a2)=plt.subplots(1,2,figsize=(14,5))
a1.plot(hist_mob.history['accuracy'],label='Train',marker='o')
a1.plot(hist_mob.history['val_accuracy'],label='Val',marker='o')
a1.set_title('MobileNetV2 Accuracy'); a1.legend(); a1.grid(True)
a2.plot(hist_mob.history['loss'],label='Train',marker='o')
a2.plot(hist_mob.history['val_loss'],label='Val',marker='o')
a2.set_title('MobileNetV2 Loss'); a2.legend(); a2.grid(True)
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_11_MobileNetV2_Accuracy.png',dpi=300,bbox_inches='tight')
plt.savefig('/kaggle/working/figures/Figure_12_MobileNetV2_Loss.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
# Evaluate MobileNetV2
yt_list,yp_list=[],[]
for imgs,lbls in test_ds:
    yp_list.append(model_mob.predict(imgs,verbose=0))
    yt_list.append(lbls.numpy())
yt2=np.concatenate(yt_list); yp2=np.concatenate(yp_list)
ypi2=yp2.argmax(1); acc_mob=np.mean(yt2==ypi2)
print(f'MobileNetV2 Test Accuracy: {acc_mob:.4f}')
"""),
code("""
# Figure 13: CM
cm2=confusion_matrix(yt2,ypi2)
plt.figure(figsize=(10,8))
sns.heatmap(cm2,annot=True,fmt='d',cmap='Blues',xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES)
plt.title('MobileNetV2 Confusion Matrix')
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_13_MobileNetV2_Confusion_Matrix.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
# Figure 14: ROC
yb2=tf.keras.utils.to_categorical(yt2,NUM_CLASSES)
plt.figure(figsize=(10,8))
for i in range(NUM_CLASSES):
    fpr,tpr,_=roc_curve(yb2[:,i],yp2[:,i])
    plt.plot(fpr,tpr,lw=2,label=f'{CLASS_NAMES[i]} (AUC={auc(fpr,tpr):.3f})')
plt.plot([0,1],[0,1],'k--'); plt.legend(); plt.grid(True)
plt.savefig('/kaggle/working/figures/Figure_14_MobileNetV2_ROC_Curve.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
# Figure 15: Sample predictions
fig,ax=plt.subplots(4,4,figsize=(12,12))
for imgs,lbls in test_ds.take(1):
    p=model_mob.predict(imgs,verbose=0).argmax(1); t=lbls.numpy()
    for j in range(min(16,len(imgs))):
        ax.flat[j].imshow(imgs[j]); c='green' if p[j]==t[j] else 'red'
        ax.flat[j].set_title(f'True:{CLASS_NAMES[t[j]]}\\nPred:{CLASS_NAMES[p[j]]}',color=c,fontsize=9); ax.flat[j].axis('off')
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_15_MobileNetV2_Sample_Predictions.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
# Save metrics
rpt2=classification_report(yt2,ypi2,target_names=CLASS_NAMES,output_dict=True)
pd.DataFrame(rpt2).transpose().to_csv('/kaggle/working/results/mobilenet_classification_report.csv')
pd.DataFrame([{'model':'MobileNetV2','accuracy':round(acc_mob,4),
    'precision_macro':round(rpt2['macro avg']['precision'],4),
    'recall_macro':round(rpt2['macro avg']['recall'],4),
    'f1_macro':round(rpt2['macro avg']['f1-score'],4)}]).to_csv('/kaggle/working/results/mobilenet_metrics.csv',index=False)
pd.DataFrame({'true':[CLASS_NAMES[i] for i in yt2],
              'pred':[CLASS_NAMES[i] for i in ypi2],
              'correct':(yt2==ypi2).astype(int)}).to_csv('/kaggle/working/results/mobilenet_predictions.csv',index=False)
print('MobileNetV2 metrics saved')
"""),

md("## 5. Model Comparison & Paper Assets"),
code("""
cnn_m=pd.read_csv('/kaggle/working/results/cnn_metrics.csv')
mob_m=pd.read_csv('/kaggle/working/results/mobilenet_metrics.csv')
print('CNN:'); print(cnn_m); print('\\nMobileNetV2:'); print(mob_m)
"""),
code("""
comp=pd.DataFrame({
    'Metric':['Accuracy','Precision','Recall','F1-Score'],
    'CNN':[cnn_m['accuracy'].iloc[0],cnn_m['precision_macro'].iloc[0],cnn_m['recall_macro'].iloc[0],cnn_m['f1_macro'].iloc[0]],
    'MobileNetV2':[mob_m['accuracy'].iloc[0],mob_m['precision_macro'].iloc[0],mob_m['recall_macro'].iloc[0],mob_m['f1_macro'].iloc[0]]})
comp.to_csv('/kaggle/working/results/model_comparison.csv',index=False)
print(comp.round(4))
"""),
code("""
x=np.arange(4); w=0.35
fig,ax=plt.subplots(figsize=(10,6))
b1=ax.bar(x-w/2,comp['CNN'],w,label='CNN',color='steelblue')
b2=ax.bar(x+w/2,comp['MobileNetV2'],w,label='MobileNetV2',color='coral')
ax.set_xticks(x); ax.set_xticklabels(comp['Metric']); ax.set_ylabel('Score')
ax.set_title('Model Comparison'); ax.legend(); ax.grid(axis='y')
for b in b1: ax.text(b.get_x()+b.get_width()/2,b.get_height(),f'{b.get_height():.3f}',ha='center',va='bottom',fontsize=9)
for b in b2: ax.text(b.get_x()+b.get_width()/2,b.get_height(),f'{b.get_height():.3f}',ha='center',va='bottom',fontsize=9)
plt.tight_layout()
plt.savefig('/kaggle/working/figures/Figure_Model_Comparison.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
# Methodology flowchart
fig,ax=plt.subplots(figsize=(12,6)); ax.axis('off')
steps=[('Dataset','RiceGuard 19K\\n7 Classes'),('Preprocess','Resize 224\\nNormalize'),
       ('Augment','Flip/Rotate\\nZoom'),('CNN','4 Conv Blocks'),
       ('MobileNetV2','Transfer\\nLearning'),('Evaluate','CM, ROC\\nPR, Report'),
       ('Compare','Accuracy\\nF1-Score')]
pos=[(0.05,0.5),(0.2,0.5),(0.35,0.5),(0.5,0.7),(0.5,0.3),(0.75,0.5),(0.9,0.5)]
for (t,d),(x,y) in zip(steps,pos):
    ax.text(x,y,t,fontsize=10,fontweight='bold',ha='center',
            bbox=dict(boxstyle='round',facecolor='lightblue',edgecolor='navy',pad=0.4))
    ax.text(x,y-0.08,d,fontsize=8,ha='center',
            bbox=dict(boxstyle='round',facecolor='white',edgecolor='gray',pad=0.2,alpha=0.8))
ax.set_title('Methodology Flowchart',fontsize=13,fontweight='bold')
plt.savefig('/kaggle/working/figures/Figure_Methodology_Flowchart.png',dpi=300,bbox_inches='tight')
plt.show()
"""),
code("""
# Paper draft
better='MobileNetV2' if mob_m['accuracy'].iloc[0]>cnn_m['accuracy'].iloc[0] else 'CNN'
paper=f'''Rice Leaf Disease Classification: CNN vs MobileNetV2

Results:
- CNN: Acc={cnn_m['accuracy'].iloc[0]:.3f}, F1={cnn_m['f1_macro'].iloc[0]:.3f}
- MobileNetV2: Acc={mob_m['accuracy'].iloc[0]:.3f}, F1={mob_m['f1_macro'].iloc[0]:.3f}
- {better} achieved higher accuracy.
'''
with open('/kaggle/working/paper/paper_draft.txt','w') as f: f.write(paper)

# BibTeX
bib='''@article{sandler2018mobilenetv2,
  title={MobileNetV2: Inverted Residuals and Linear Bottlenecks},
  author={Sandler, M. and Howard, A. and others},
  booktitle={CVPR}, year={2018}
}'''
with open('/kaggle/working/paper/references.bib','w') as f: f.write(bib)
print('Paper assets saved')
"""),
md("## All Complete! Download outputs from Kaggle"),
code("""
import os
print('\\n=== OUTPUTS ===')
for folder in ['figures','models','results','paper']:
    p=f'/kaggle/working/{folder}'
    print(f'\\n{folder}/')
    for f in sorted(os.listdir(p)):
        sz=os.path.getsize(os.path.join(p,f))
        print(f'  {f} ({sz/1024:.1f} KB)')
""")
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name":"Python 3","name":"python3"},
                   "language_info":{"name":"python","version":"3.10.0"}},
      "nbformat":4,"nbformat_minor":5}

with open(os.path.join(OUT,"notebookkaggle.ipynb"),'w',encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Written {os.path.join(OUT, 'notebookkaggle.ipynb')}")
print(f"Cells: {len(cells)}")
