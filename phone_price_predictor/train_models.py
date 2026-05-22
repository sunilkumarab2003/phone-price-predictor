"""
train_models.py — Train all 6 ML models and save to ml_models/
Run this script once before starting the Django app:
    python train_models.py
"""
import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# ── Config ──────────────────────────────────────────────────────────────────
DATASET_PATH = 'Mobile_Phone_Pricing.csv'   # update path if needed
MODELS_DIR   = 'ml_models'
TARGET_COL   = 'price_range'
TEST_SIZE    = 0.2
RANDOM_STATE = 42

# ── Load Data ────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv("C:\\Users\\beema\\Downloads\\Mobile_Phone_Price_Classification.py")
print(f"  Shape: {df.shape}  |  Target classes: {sorted(df[TARGET_COL].unique())}")

X = df.drop(TARGET_COL, axis=1)
y = df[TARGET_COL]

# ── Split & Scale ────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Define Models ────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'Decision Tree':       DecisionTreeClassifier(random_state=RANDOM_STATE),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    'SVM':                 SVC(probability=True, random_state=RANDOM_STATE),
    'KNN':                 KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes':         GaussianNB(),
}

# ── Train & Evaluate ─────────────────────────────────────────────────────────
print("\nTraining models...")
accuracies = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred)
    accuracies[name] = round(acc * 100, 2)
    print(f"  {name:25s}: {acc*100:.2f}%")

best = max(accuracies, key=accuracies.get)
print(f"\n  Best Model: {best} ({accuracies[best]}%)")

# ── Save ─────────────────────────────────────────────────────────────────────
os.makedirs(MODELS_DIR, exist_ok=True)

with open(f'{MODELS_DIR}/models.pkl',        'wb') as f: pickle.dump(models,       f)
with open(f'{MODELS_DIR}/scaler.pkl',        'wb') as f: pickle.dump(scaler,       f)
with open(f'{MODELS_DIR}/accuracies.pkl',    'wb') as f: pickle.dump(accuracies,   f)
with open(f'{MODELS_DIR}/feature_names.pkl', 'wb') as f: pickle.dump(X.columns.tolist(), f)

print(f"\nAll models saved to '{MODELS_DIR}/'")
print("You can now run the Django app.")
