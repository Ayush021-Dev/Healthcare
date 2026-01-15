import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

from xgboost import XGBClassifier


# ============================================================
# PATH SETUP
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "heart", "HeartFailureDataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model")

os.makedirs(MODEL_PATH, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================
df = pd.read_csv(DATA_PATH)


# ============================================================
# PREPROCESSING
# ============================================================
# Drop ID (not useful)
df.drop(columns=["id"], inplace=True)

# Convert age from days → years
df["age"] = df["age"] / 365
df.rename(columns={"age": "age_years"}, inplace=True)

# Split features and target
X = df.drop(columns=["cardio"])
y = df["cardio"]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# FEATURE SCALING
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ============================================================
# XGBOOST GPU MODEL (CUDA)
# ============================================================
xgb = XGBClassifier(
    tree_method="hist",   # required in XGBoost 3.x
    device="cuda",        # 🔥 enables GPU
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

print("\nTraining XGBoost model on GPU...")
xgb.fit(X_train_scaled, y_train)


# ============================================================
# EVALUATION
# ============================================================
y_pred = xgb.predict(X_test_scaled)
y_prob = xgb.predict_proba(X_test_scaled)[:, 1]

print("\nXGBOOST (GPU) RESULTS")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))
print(classification_report(y_test, y_pred))


# ============================================================
# SAVE MODEL & SCALER
# ============================================================
joblib.dump(xgb, os.path.join(MODEL_PATH, "heart_model_gpu.pkl"))
joblib.dump(scaler, os.path.join(MODEL_PATH, "heart_scaler.pkl"))

print("\nModel saved:")
print(" - model/heart_model_gpu.pkl")
print(" - model/heart_scaler.pkl")


# ============================================================
# SINGLE SAMPLE TEST
# ============================================================
sample = X_test_scaled[0].reshape(1, -1)
risk = xgb.predict_proba(sample)[0][1]

print(f"\nSample heart disease risk: {risk * 100:.2f}%")
