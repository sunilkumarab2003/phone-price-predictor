# 📱 PhonePrice AI — Django + ML Web Application

A full-stack Django web app that predicts mobile phone price range using **6 ML classification algorithms**.

---

## 🗂️ Project Structure

```
phone_price_predictor/
├── manage.py
├── requirements.txt
├── run.sh                          ← Quick start script
├── train_models.py                 ← Retrain ML models
├── Mobile_Phone_Pricing.csv        ← Dataset (copy here)
├── ml_models/                      ← Trained model pickle files
│   ├── models.pkl
│   ├── scaler.pkl
│   ├── accuracies.pkl
│   └── feature_names.pkl
├── phone_price_predictor/          ← Django project config
│   ├── settings.py
│   └── urls.py
├── accounts/                       ← Login / Register / Logout
│   ├── views.py
│   ├── urls.py
│   └── templates/accounts/
│       ├── login.html
│       └── register.html
└── predictor/                      ← ML Prediction app
    ├── views.py
    ├── urls.py
    └── templates/predictor/
        └── predict.html
```

---

## 🚀 Quick Setup

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train ML models (only once)
```bash
# Copy your CSV dataset to project root first
cp /path/to/Mobile_Phone_Pricing.csv .
python train_models.py
```

### Step 3 — Run database migrations
```bash
python manage.py migrate
```

### Step 4 — Create a user
```bash
python manage.py createsuperuser
# OR use the Register page in the web UI
```

### Step 5 — Start the server
```bash
python manage.py runserver
```

Visit → **http://127.0.0.1:8000**

---

## 🤖 ML Algorithms Implemented

| Algorithm | Test Accuracy |
|---|---|
| Logistic Regression | 97.50% |
| Random Forest | 89.25% |
| SVM | 89.25% |
| Decision Tree | 83.50% |
| Naive Bayes | 79.75% |
| KNN | 53.00% |

---

## 📊 Dataset

- **Source:** Mobile Phone Pricing dataset
- **Rows:** 2,000 samples
- **Features:** 20 (battery, RAM, camera, display, connectivity, etc.)
- **Target:** `price_range` — 4 classes (0=Budget → 3=High-End)
- **Preprocessing:** StandardScaler normalization

---

## ✅ Features Implemented

- [x] User Registration & Login (session-based auth)
- [x] Logout with session clearing
- [x] Input form for all 20 phone features
- [x] Predict button — runs all 6 models simultaneously
- [x] Shows best model prediction with price category
- [x] Per-model prediction table
- [x] Accuracy ranking with progress bars
- [x] Responsive UI with Bootstrap 5 + dark theme
