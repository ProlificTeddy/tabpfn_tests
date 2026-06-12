# ── OPTION B: TabPFN Client (cloud API) ──────────────────────────────────────
!pip uninstall tabpfn -y -q 2>/dev/null
!pip install tabpfn-client scikit-learn pandas numpy matplotlib seaborn --force-reinstall -q

with open('/tmp/tabpfn_option.txt', 'w') as f:
    f.write('v2_client')

print("✅ TabPFN Client installed.")
print("   You will be asked to register/login with your email when the model is first used.")
print("\n⚠️  Now go to Runtime → Restart session, then run from Step 2.")

import os, io
import pandas as pd
from google.colab import files

# Read which option was chosen before restart
try:
    with open('/tmp/tabpfn_option.txt') as f:
        TABPFN_OPTION = f.read().strip()
except FileNotFoundError:
    raise RuntimeError("❌ Option file not found. Please run Step 1A or 1B and restart the runtime.")

print(f"📦 Using TabPFN option: {TABPFN_OPTION}")

print("\n📁 Upload your CSV file (16 columns: 15 features + 1 label)...")
uploaded = files.upload()
filename = list(uploaded.keys())[0]
df       = pd.read_csv(io.BytesIO(uploaded[filename]))

print(f"\n✅ {filename} loaded — {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Columns: {list(df.columns)}")
df.head()

# ============================================================
# ✏️  Change LABEL_COLUMN to your actual label column name
# ============================================================
LABEL_COLUMN = df.columns[-1]   # defaults to last column
TEST_SIZE    = 0.2
RANDOM_STATE = 42
# ============================================================

print(f"🏷️  Label   : '{LABEL_COLUMN}'")
print(f"🔢  Features: {[c for c in df.columns if c != LABEL_COLUMN]}")
print(f"📊  Class distribution:\n{df[LABEL_COLUMN].value_counts()}")

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

X = df.drop(columns=[LABEL_COLUMN]).copy()
y = df[LABEL_COLUMN].copy()

if y.dtype == object or y.dtype.name == 'category':
    le = LabelEncoder()
    y  = le.fit_transform(y)
    print(f"🔄 Label encoded: {le.classes_} → {list(range(len(le.classes_)))}")
else:
    y = y.values

missing = X.isnull().sum().sum()
X = X.fillna(X.median(numeric_only=True))
print(f"🧹 Missing values filled: {missing}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"✅ {len(X_train)} train / {len(X_test)} test / {X_train.shape[1]} features")

import time, warnings
warnings.filterwarnings('ignore')

if TABPFN_OPTION == 'v2_local':
    # ── Local TabPFN v2 ───────────────────────────────────────────────────────
    import torch
    from tabpfn import TabPFNClassifier
    _device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"⚡ Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    classifier = TabPFNClassifier(device=_device, n_estimators=8)

else:
    # ── TabPFN Client (cloud) ─────────────────────────────────────────────────
    # You will be prompted to enter your email and register/login on first use
    from tabpfn_client import TabPFNClassifier
    classifier = TabPFNClassifier() # Removed 'task' argument

print("🔄 Fitting model (if using client, follow the login prompt)...")
start = time.time()
classifier.fit(X_train.values, y_train)
print(f"✅ Done in {time.time() - start:.2f}s")

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

y_pred      = classifier.predict(X_test.values)
y_pred_prob = classifier.predict_proba(X_test.values)
n_cls       = len(np.unique(y))

acc = accuracy_score(y_test, y_pred)
roc = roc_auc_score(
    y_test,
    y_pred_prob if n_cls > 2 else y_pred_prob[:, 1],
    multi_class='ovr' if n_cls > 2 else 'raise'
)

print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
print(f"  ROC-AUC  : {roc:.4f}")
print(classification_report(y_test, y_pred))

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Confusion Matrix — TabPFN', fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

import numpy as np

# ── STEP: Define your new data as a NumPy array ─────────────────────────────
# The array must have 17 columns (Direction, EntryPrice, and 15 Close prices)
# Format: [[feature1, feature2, ..., feature17]]

new_data_point = np.array([
    [-1,1.1913,1.19163,1.19163,1.1916,1.19149,1.19146,1.19147,1.19145,1.19147,1.19148,1.19144,1.19134,1.19136,1.19133,1.19135,1.19126]
])

# ── STEP: Run Inference ──────────────────────────────────────────────────────
try:
    # Use the 'classifier' trained in previous steps
    prediction = classifier.predict(new_data_point)
    probabilities = classifier.predict_proba(new_data_point)

    print(f"🔮 Predicted Class: {prediction[0]}")
    print(f"📊 Probabilities: {probabilities[0]}")

    # Display clear interpretation
    if len(probabilities[0]) == 2:
        conf = probabilities[0][int(prediction[0])] * 100
        print(f"\n✅ Result: The model is {conf:.2f}% confident that the label is {prediction[0]}.")

except NameError:
    print("❌ Error: 'classifier' is not defined. Please ensure you have run the 'Fitting model' cell first.")
except Exception as e:
    print(f"❌ An error occurred: {e}")

better tabpfn


# ── OPTION A: TabPFN v2 with HuggingFace ─────────────────────────────────────
!pip uninstall tabpfn tabpfn-client -y -q 2>/dev/null
!pip install tabpfn huggingface_hub scikit-learn pandas numpy matplotlib seaborn --force-reinstall -q

from huggingface_hub import login
from getpass import getpass
login(token=getpass("🔑 Paste your HuggingFace READ token: "), add_to_git_credential=False)

with open('/tmp/tabpfn_option.txt', 'w') as f:
    f.write('v2_local')

print("\n✅ TabPFN v2 ready. Now go to Runtime → Restart session, then run from Step 2.")

import os, io
import pandas as pd
from google.colab import files

# Read which option was chosen before restart
try:
    with open('/tmp/tabpfn_option.txt') as f:
        TABPFN_OPTION = f.read().strip()
except FileNotFoundError:
    raise RuntimeError("❌ Option file not found. Please run Step 1A or 1B and restart the runtime.")

print(f"📦 Using TabPFN option: {TABPFN_OPTION}")

print("\n📁 Upload your CSV file (16 columns: 15 features + 1 label)...")
uploaded = files.upload()
filename = list(uploaded.keys())[0]
df       = pd.read_csv(io.BytesIO(uploaded[filename]))

print(f"\n✅ {filename} loaded — {df.shape[0]} rows × {df.shape[1]} columns")
print(f"   Columns: {list(df.columns)}")
df.head()

# ============================================================
# ✏️  Change LABEL_COLUMN to your actual label column name
# ============================================================
LABEL_COLUMN = df.columns[-1]   # defaults to last column
TEST_SIZE    = 0.2
RANDOM_STATE = 42
# ============================================================

print(f"🏷️  Label   : '{LABEL_COLUMN}'")
print(f"🔢  Features: {[c for c in df.columns if c != LABEL_COLUMN]}")
print(f"📊  Class distribution:\n{df[LABEL_COLUMN].value_counts()}")

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

X = df.drop(columns=[LABEL_COLUMN]).copy()
y = df[LABEL_COLUMN].copy()

if y.dtype == object or y.dtype.name == 'category':
    le = LabelEncoder()
    y  = le.fit_transform(y)
    print(f"🔄 Label encoded: {le.classes_} → {list(range(len(le.classes_)))}")
else:
    y = y.values

missing = X.isnull().sum().sum()
X = X.fillna(X.median(numeric_only=True))
print(f"🧹 Missing values filled: {missing}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"✅ {len(X_train)} train / {len(X_test)} test / {X_train.shape[1]} features")

import time, warnings
warnings.filterwarnings('ignore')

if TABPFN_OPTION == 'v2_local':
    # ── Local TabPFN v2 ───────────────────────────────────────────────────────
    import torch
    from tabpfn import TabPFNClassifier
    _device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"⚡ Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    classifier = TabPFNClassifier(device=_device, n_estimators=8)

else:
    # ── TabPFN Client (cloud) ─────────────────────────────────────────────────
    # You will be prompted to enter your email and register/login on first use
    from tabpfn_client import TabPFNClassifier
    classifier = TabPFNClassifier(task='classification')

print("🔄 Fitting model (if using client, follow the login prompt)...")
start = time.time()
classifier.fit(X_train.values, y_train)
print(f"✅ Done in {time.time() - start:.2f}s")

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

y_pred      = classifier.predict(X_test.values)
y_pred_prob = classifier.predict_proba(X_test.values)
n_cls       = len(np.unique(y))

acc = accuracy_score(y_test, y_pred)
roc = roc_auc_score(
    y_test,
    y_pred_prob if n_cls > 2 else y_pred_prob[:, 1],
    multi_class='ovr' if n_cls > 2 else 'raise'
)

print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
print(f"  ROC-AUC  : {roc:.4f}")
print(classification_report(y_test, y_pred))

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Confusion Matrix — TabPFN', fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

import seaborn as sns

prob_col = 1 if n_cls == 2 else 0
fig, ax  = plt.subplots(figsize=(8, 4))

for cls in np.unique(y_test):
    mask = y_test == cls
    sns.kdeplot(y_pred_prob[mask, prob_col], ax=ax, label=f'True class {cls}', fill=True, alpha=0.4)

ax.set_title('TabPFN Predicted Probability Distribution', fontweight='bold')
ax.set_xlabel(f'Predicted Probability (class {prob_col})')
ax.legend()
plt.tight_layout()
plt.savefig('probability_distribution.png', dpi=150)
plt.show()

from sklearn.model_selection import StratifiedKFold, cross_val_score

print("🔄 Running 5-fold cross-validation...")

if TABPFN_OPTION == 'v2_local':
    cv_clf = TabPFNClassifier(device=_device, n_estimators=4)
else:
    cv_clf = TabPFNClassifier(task='classification')

skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_acc = cross_val_score(cv_clf, X.values, y, cv=skf, scoring='accuracy')
cv_roc = cross_val_score(cv_clf, X.values, y, cv=skf, scoring='roc_auc')

print(f"Mean Accuracy : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
print(f"Mean ROC-AUC  : {cv_roc.mean():.4f} ± {cv_roc.std():.4f}")



raw data

import os, io
import pandas as pd
import numpy as np
from google.colab import files as colab_files

# ── columns to drop (case-insensitive) ────────────────────────────────────────
# Adjusted to match the exact lowercase column names derived from ds2_df.columns
DS2_DROP_COLS = ['tradeid', 'entrytime']   # add/remove names here as needed

print('📁 Upload your second CSV file...')
ds2_up   = colab_files.upload()
ds2_name = list(ds2_up.keys())[0]
ds2_df   = pd.read_csv(io.BytesIO(ds2_up[ds2_name]))

# drop unwanted columns
cols_lower = {c.lower(): c for c in ds2_df.columns}
to_drop    = [cols_lower[d] for d in DS2_DROP_COLS if d in cols_lower]
if to_drop:
    ds2_df.drop(columns=to_drop, inplace=True)
    print(f'🗑️  Dropped columns: {to_drop}')
else:
    print('ℹ️  No matching columns to drop.')

print(f'\n✅ {ds2_name} loaded — {ds2_df.shape[0]} rows × {ds2_df.shape[1]} columns')
print(f'   Columns: {list(ds2_df.columns)}')
ds2_df.head()

# ============================================================
# ✏️  Change DS2_LABEL to your actual label column name
# ============================================================
DS2_LABEL        = 'Label'  # defaults to last column
DS2_TEST_SIZE    = 0.2
DS2_RANDOM_STATE = 42
# ============================================================

print(f"🏷️  Label   : '{DS2_LABEL}'")
print(f"🔢  Features: {[c for c in ds2_df.columns if c != DS2_LABEL]}")
print(f"📊  Class distribution:\n{ds2_df[DS2_LABEL].value_counts()}")

import pandas as pd
import numpy as np

print('='*60)
print(f'Label column : "{DS2_LABEL}"  (last column — change DS2_LABEL if wrong)')
print(f'Total rows   : {len(ds2_df)}')
print()

# Label distribution
vc = ds2_df[DS2_LABEL].value_counts(dropna=False)
print('Label value counts (including NaN):')
print(vc.to_string())
print()
nan_count = ds2_df[DS2_LABEL].isna().sum()
print(f'NaN labels   : {nan_count}')

# Show unique non-NaN label values
unique_vals = ds2_df[DS2_LABEL].dropna().unique()
print(f'Unique values: {unique_vals}')
print()

# Feature overview
print('Feature columns:')
feat_cols = [c for c in ds2_df.columns if c != DS2_LABEL]
print(feat_cols)
print()

# Correlation of numeric features with label
tmp = ds2_df.copy().dropna(subset=[DS2_LABEL])
numeric_feats = tmp[feat_cols].select_dtypes(include='number')
lbl = tmp[DS2_LABEL]
if lbl.dtype == object:
    from sklearn.preprocessing import LabelEncoder
    lbl = pd.Series(LabelEncoder().fit_transform(lbl), index=lbl.index)
corr = numeric_feats.corrwith(lbl).abs().sort_values(ascending=False)
print('Top-10 feature correlations with label (absolute):')
print(corr.head(10).to_string())
print()
print('==> If all correlations are near 0, the label may be wrong or the')
print('    features are not predictive for this target.')
print('==> To change label: set DS2_LABEL = "your_column_name" and re-run Step 2.')


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ds2_X = ds2_df.drop(columns=[DS2_LABEL]).copy()
ds2_y = ds2_df[DS2_LABEL].copy()

# drop rows where the label is NaN
label_nan_mask = ds2_y.isna()
if label_nan_mask.any():
    print(f'Dropping {label_nan_mask.sum()} rows with NaN labels')
    ds2_X = ds2_X[~label_nan_mask].reset_index(drop=True)
    ds2_y = ds2_y[~label_nan_mask].reset_index(drop=True)

if ds2_y.dtype == object or ds2_y.dtype.name == 'category':
    ds2_le = LabelEncoder()
    ds2_y  = ds2_le.fit_transform(ds2_y)
    print(f'Label encoded: {ds2_le.classes_} -> {list(range(len(ds2_le.classes_)))}')
else:
    ds2_y = ds2_y.values

missing = ds2_X.isnull().sum().sum()
ds2_X   = ds2_X.fillna(ds2_X.median(numeric_only=True))
print(f'Missing feature values filled: {missing}')

# class distribution before
import numpy as np
unique, counts = np.unique(ds2_y, return_counts=True)
print(f'Class distribution before SMOTE: {dict(zip(unique, counts))}')

ds2_X_train, ds2_X_test, ds2_y_train, ds2_y_test = train_test_split(
    ds2_X, ds2_y,
    test_size=DS2_TEST_SIZE,
    random_state=DS2_RANDOM_STATE,
    stratify=ds2_y
)

# ── SMOTE: oversample minority class on TRAIN set only ────────────────────────
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'imbalanced-learn', '-q'])
    from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=DS2_RANDOM_STATE)
ds2_X_train_res, ds2_y_train_res = smote.fit_resample(ds2_X_train, ds2_y_train)

unique_r, counts_r = np.unique(ds2_y_train_res, return_counts=True)
print(f'Train class distribution after SMOTE: {dict(zip(unique_r, counts_r))}')
print(f'{len(ds2_X_train_res)} train (resampled) / {len(ds2_X_test)} test / {ds2_X_train.shape[1]} features')

# expose as the variables used by later cells
ds2_X_train, ds2_y_train = ds2_X_train_res, ds2_y_train_res


import time, warnings
warnings.filterwarnings('ignore')

if TABPFN_OPTION == 'v2_local':
    import torch
    from tabpfn import TabPFNClassifier
    _ds2_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"⚡ Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    ds2_clf = TabPFNClassifier(device=_ds2_device, n_estimators=8)
else:
    from tabpfn_client import TabPFNClassifier
    ds2_clf = TabPFNClassifier(task='classification')

print('🔄 Fitting model...')
t0 = time.time()
ds2_clf.fit(ds2_X_train.values, ds2_y_train)
print(f'✅ Done in {time.time() - t0:.2f}s')

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

ds2_y_pred      = ds2_clf.predict(ds2_X_test.values)
ds2_y_pred_prob = ds2_clf.predict_proba(ds2_X_test.values)
ds2_n_cls       = len(np.unique(ds2_y))

ds2_acc = accuracy_score(ds2_y_test, ds2_y_pred)
ds2_roc = roc_auc_score(
    ds2_y_test,
    ds2_y_pred_prob if ds2_n_cls > 2 else ds2_y_pred_prob[:, 1],
    multi_class='ovr' if ds2_n_cls > 2 else 'raise'
)

print(f'  Accuracy : {ds2_acc:.4f} ({ds2_acc*100:.2f}%)')
print(f'  ROC-AUC  : {ds2_roc:.4f}')
print(classification_report(ds2_y_test, ds2_y_pred))

fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(ds2_y_test, ds2_y_pred)).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Confusion Matrix — DS2 TabPFN', fontweight='bold')
plt.tight_layout()
plt.savefig('ds2_confusion_matrix.png', dpi=150)
plt.show()
