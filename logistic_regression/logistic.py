# incremental_logistic_cycles.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# Load & light cleaning
# -----------------------
df = pd.read_csv("dataset_cleaned.csv", sep=None, engine="python")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Optional: map obvious categories (if they exist)
maps = {
    'warehouse_block': {'A':1,'B':2,'C':3,'D':4,'E':5,'F':6},
    'mode_of_shipment': {'Flight':1,'Ship':2,'Road':3},
    'product_importance': {'low':1,'medium':2,'high':3}
}
for col, mapping in maps.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)

# Drop unwanted columns if present
for c in [  'prior_purchases','discount_offered']:
    if c in df.columns:
        df.drop(columns=c, inplace=True)

# Simple missing value handling
df = df.fillna(0)

# Features & target
target_col = "on_time_delivery"
if target_col not in df.columns:
    raise KeyError(f"Target column '{target_col}' not found. Columns: {df.columns.tolist()}")

X = df.drop(columns=[target_col]).values
y = df[target_col].values.astype(int)

# -----------------------
# Fit scaler once on full data (important!)
# -----------------------
scaler = StandardScaler()
X_scaled_all = scaler.fit_transform(X)   # scale using entire dataset once

# -----------------------
# Initialize incremental logistic model
# -----------------------
model = SGDClassifier(
    loss='log_loss',       # logistic regression
    learning_rate='optimal',
    eta0=0.01,
    max_iter=1,            # we use partial_fit; max_iter not used
    tol=None,
    warm_start=True,
    random_state=42
)

classes = np.unique(y)

# -----------------------
# Run N cycles (shuffle + 80/20 split) and partial_fit each cycle
# -----------------------
N_CYCLES = 5
last_test_idx = None
last_X_test = None
last_y_test = None

for cycle in range(1, N_CYCLES + 1):
    # shuffle indices
    idx = np.random.permutation(len(X_scaled_all))
    X_shuffled = X_scaled_all[idx]
    y_shuffled = y[idx]

    # 80/20 split
    split_at = int(0.8 * len(X_shuffled))
    X_train = X_shuffled[:split_at]
    y_train = y_shuffled[:split_at]
    X_test = X_shuffled[split_at:]
    y_test = y_shuffled[split_at:]

    # partial_fit: for the first call pass classes
    if cycle == 1:
        model.partial_fit(X_train, y_train, classes=classes)
    else:
        model.partial_fit(X_train, y_train)

    print(f"Cycle {cycle} done. Trained on {len(X_train)} samples, validated on {len(X_test)} samples.")

    # Save last test set to evaluate final model after all cycles
    if cycle == N_CYCLES:
        last_X_test = X_test
        last_y_test = y_test

# -----------------------
# Final evaluation on last cycle's test set
# -----------------------
y_pred = model.predict(last_X_test)
# Some sklearn versions of SGDClassifier support predict_proba only if 'loss' supports probabilities.
# If predict_proba is available, compute roc_auc; otherwise skip ROC-AUC.
y_proba = None
if hasattr(model, "predict_proba"):
    y_proba = model.predict_proba(last_X_test)[:, 1]

acc = accuracy_score(last_y_test, y_pred)
prec = precision_score(last_y_test, y_pred, zero_division=0)
rec = recall_score(last_y_test, y_pred, zero_division=0)
f1 = f1_score(last_y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(last_y_test, y_proba) if y_proba is not None else None

print("\n==== FINAL EVALUATION (after last cycle) ====")
print(f"Accuracy:  {acc*100:.2f}%")
print(f"Precision: {prec*100:.2f}%")
print(f"Recall:    {rec*100:.2f}%")
print(f"F1 Score:  {f1*100:.2f}%")
if roc_auc is not None:
    print(f"ROC-AUC:   {roc_auc*100:.2f}%")

print("\nClassification Report:\n", classification_report(last_y_test, y_pred))

# Confusion matrix plot
cm = confusion_matrix(last_y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix (Final Model - Last Cycle Test Set)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Optional: save model and scaler (requires joblib)
try:
    import joblib
    joblib.dump(model, "incremental_logistic_sgd_model.joblib")
    joblib.dump(scaler, "incremental_scaler.joblib")
    print("Saved model -> incremental_logistic_sgd_model.joblib and scaler -> incremental_scaler.joblib")
except Exception as e:
    print("Could not save model/scaler:", e)

# Optional: save last test set for future evaluation
