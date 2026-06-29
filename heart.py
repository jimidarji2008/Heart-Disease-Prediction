# ==========================================
# Heart Disease Prediction Model
# ==========================================

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("heart.csv")

print("Dataset Loaded Successfully!\n")

print(df.head())

print("\nDataset Info:\n")
df.info()

print("\nMissing Values:\n")
print(df.isnull().sum())

# ==========================================
# Select Important Features
# ==========================================

X = df[[
    "age",
    "cp",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]]

y = df["target"]

# ==========================================
# Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data :", X_train.shape)
print("Testing Data  :", X_test.shape)

# ==========================================
# Train Model
# ==========================================

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ==========================================
# Test Model
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy : {accuracy*100:.2f}%")

# ==========================================
# Sample Prediction
# ==========================================

new_data = pd.DataFrame([{
    "age": 58,
    "cp": 2,
    "trestbps": 140,
    "chol": 289,
    "thalach": 130,
    "oldpeak": 2.0
}])

prediction = model.predict(new_data)

if prediction[0] == 1:
    print("\nPrediction : Heart Disease Detected")
else:
    print("\nPrediction : No Heart Disease")

# ==========================================
# Save Model
# ==========================================

os.makedirs("backend", exist_ok=True)

joblib.dump(model, "backend/model.pkl")

print("\nModel Saved Successfully!")
print("Location : backend/model.pkl")