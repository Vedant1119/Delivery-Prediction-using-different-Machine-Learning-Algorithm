# --------------------------------------------------------
# DELIVERY PREDICTION USING FULLY TUNED DECISION TREE
# --------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# 1️⃣ Load dataset
df = pd.read_csv("dataset_cleaned.csv", sep=None, engine="python")

# 2️⃣ Clean column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# 3️⃣ Map categorical values manually
warehouse_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6}
shipment_map = {'Flight': 1, 'Ship': 2, 'Road': 3}
importance_map = {'low': 1, 'medium': 2, 'high': 3}

df['warehouse_block'] = df['warehouse_block'].map(warehouse_map)
df['mode_of_shipment'] = df['mode_of_shipment'].map(shipment_map)
df['product_importance'] = df['product_importance'].map(importance_map)

# 4️⃣ Drop less useful columns
df = df.drop(['customer_care_calls', 'customer_rating', 'prior_purchases'], axis=1)

# 5️⃣ Handle missing values
df = df.fillna(0)

# 6️⃣ Split features & target
X = df.drop('on_time_delivery', axis=1)
y = df['on_time_delivery']

# 7️⃣ Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 8️⃣ Split train-test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 9️⃣ Set up Decision Tree and hyperparameter grid
dt = DecisionTreeClassifier(random_state=42,class_weight='balanced')

param_grid = {
    'criterion': ['gini', 'entropy', 'log_loss'],
    'splitter': ['best', 'random'],
    'max_depth': [5, 10, 15, 20, 25, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 4, 8],
    'max_features': [None, 'sqrt', 'log2']
}

# 🔟 Grid search for best parameters
grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1,
    verbose=2
)

print("🔍 Tuning Decision Tree hyperparameters... (please wait)")
grid_search.fit(X_train, y_train)

# 11️⃣ Get best model
best_dt = grid_search.best_estimator_
print(f"\n✅ Best Parameters: {grid_search.best_params_}")

# 12️⃣ Evaluate on test data
y_pred = best_dt.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"📊 Tuned Decision Tree Accuracy: {accuracy * 100:.2f}%\n")
print(classification_report(y_test, y_pred))

# 13️⃣ Save the model and scaler
joblib.dump(best_dt, "best_decision_tree_model.joblib")
joblib.dump(scaler, "dt_scaler.joblib")
print("💾 Model and scaler saved successfully!")

# 14️⃣ Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Tuned Decision Tree")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("tuned_dt_confusion_matrix.png", dpi=300)
plt.show()

# 15️⃣ Plot feature importance
importances = pd.Series(best_dt.feature_importances_, index=X.columns).sort_values(ascending=True)
plt.figure(figsize=(8,6))
importances.plot(kind="barh")
plt.title("Feature Importance - Tuned Decision Tree")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("tuned_dt_feature_importance.png", dpi=300)
plt.show()

# 16️⃣ Plot the optimized tree
plt.figure(figsize=(18,10))
plot_tree(best_dt,
          feature_names=X.columns,
          filled=True,
          rounded=True,
          fontsize=9)
plt.title("Optimized Decision Tree Visualization")
plt.savefig("optimized_decision_tree.png", dpi=300)
plt.show()

print("📈 Plots saved: tuned_dt_confusion_matrix.png, tuned_dt_feature_importance.png, optimized_decision_tree.png")
