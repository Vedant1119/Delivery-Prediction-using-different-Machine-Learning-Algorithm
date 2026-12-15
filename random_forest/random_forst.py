# random_forest_incremental_like_training.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)
import seaborn as sns
import matplotlib.pyplot as plt

# --------------------------------------------
# Load and preprocess data
# --------------------------------------------
df = pd.read_csv("dataset_cleaned.csv", sep=None, engine="python")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Map categories
maps = {
    'warehouse_block': {'A':1,'B':2,'C':3,'D':4,'E':5,'F':6},
    'mode_of_shipment': {'Flight':1,'Ship':2,'Road':3},
    'product_importance': {'low':1,'medium':2,'high':3}
}
for c, m in maps.items():
    if c in df.columns:
        df[c] = df[c].map(m)

drop_cols = ['customer_care_calls', 'customer_rating', 'prior_purchases']
for c in drop_cols:
    if c in df.columns:
        df.drop(columns=c, inplace=True)

df = df.fillna(0)

X = df.drop("on_time_delivery", axis=1).values
y = df["on_time_delivery"].values

# --------------------------------------------
# Fit scaler ONCE
# --------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------------------------------
# Incremental-like Random Forest training (5 cycles)
# --------------------------------------------
n_estimators_start = 100
increment = 100

for cycle in range(1, 30):
    print(f"\n============= CYCLE {cycle} =============")
    
    # Reshuffle
    idx = np.random.permutation(len(X_scaled))
    X_shuf = X_scaled[idx]
    y_shuf = y[idx]

    # 80-20 split
    split_idx = int(0.8 * len(X_shuf))
    X_train = X_shuf[:split_idx]
    y_train = y_shuf[:split_idx]
    X_test = X_shuf[split_idx:]
    y_test = y_shuf[split_idx:]

    # Number of trees increases each cycle
    n_trees = n_estimators_start + (cycle - 1) * increment

    model = RandomForestClassifier(
        n_estimators=n_trees,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    print(f"Trained Random Forest with {n_trees} trees.")

# Evaluate LAST cycle model
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n===== FINAL RESULTS (Cycle 5) =====")
print(f"Accuracy:  {accuracy_score(y_test, y_pred)*100:.2f}%")
print(f"Precision: {precision_score(y_test, y_pred)*100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred)*100:.2f}%")
print(f"F1 Score:  {f1_score(y_test, y_pred)*100:.2f}%")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba)*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix (Cycle 5 Random Forest)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
