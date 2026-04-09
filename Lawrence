# Customer Repeat Purchase Prediction

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("customer_data.csv")

# Remove data leakage column
df = df.drop(columns=["discount_used_on_repeat_order"])

# Features and target
X = df.drop(columns=["repeat_purchase_flag", "customer_id"])
y = df["repeat_purchase_flag"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model training
model = GradientBoostingClassifier()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
