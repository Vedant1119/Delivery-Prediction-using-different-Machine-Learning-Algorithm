import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("dataset_cleaned.csv", sep=None, engine="python")

# Normalize column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# --- Manual categorical mappings ---
warehouse_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6}
shipment_map = {'Flight': 1, 'Ship': 2, 'Road': 3}
importance_map = {'low': 1, 'medium': 2, 'high': 3}

# Apply the mappings
df['warehouse_block'] = df['warehouse_block'].map(warehouse_map)
df['mode_of_shipment'] = df['mode_of_shipment'].map(shipment_map)
df['product_importance'] = df['product_importance'].map(importance_map)

# Fill any missing mapped values (if unmapped values exist)
df = df.fillna(0)

# Separate features and target
X = df.drop('on_time_delivery', axis=1)
y = df['on_time_delivery']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the Decision Tree model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Decision Tree Model Trained Successfully!")
print(f"📊 Accuracy: {accuracy * 100:.2f}%")
