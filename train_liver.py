import os
import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

from xgboost import XGBClassifier


# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "liver/Liver Patient Dataset (LPD)_train.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_PATH, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================
df = pd.read_csv(DATA_PATH, encoding="latin1")


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================
df.columns = (
    df.columns
      .str.strip()
      .str.replace(" ", "_")
      .str.replace(r"[^a-zA-Z0-9_]", "", regex=True)
)


# ============================================================
# TARGET
# Result: 1 = disease, 2 = no disease
# ============================================================
df = df.rename(columns={"Result": "liver_disease"})
df["liver_disease"] = df["liver_disease"].map({1: 1, 2: 0})


# ============================================================
# GENDER ENCODING (SAFE)
# ============================================================
df["Gender_of_the_patient"] = df["Gender_of_the_patient"].fillna(
    df["Gender_of_the_patient"].mode()[0]
)

df["Gender_of_the_patient"] = df["Gender_of_the_patient"].map({
    "Male": 1,
    "Female": 0
})


# ============================================================
# NUMERIC COLUMNS & IMPUTATION
# ============================================================
NUMERIC_COLS = [
    "Age_of_the_patient",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkphos_Alkaline_Phosphotase",
    "Sgpt_Alamine_Aminotransferase",
    "Sgot_Aspartate_Aminotransferase",
    "Total_Protiens",
    "ALB_Albumin",
    "AG_Ratio_Albumin_and_Globulin_Ratio"
]

for col in NUMERIC_COLS:
    df[col] = df[col].fillna(df[col].median())


# ============================================================
# FEATURES / TARGET
# ============================================================
X = df.drop(columns=["liver_disease"])
y = df["liver_disease"]


# ============================================================
# CLASS IMBALANCE HANDLING
# ============================================================
scale_pos_weight = (y == 0).sum() / (y == 1).sum()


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
# XGBOOST MODEL (BALANCED & REGULARIZED)
# ============================================================
xgb = XGBClassifier(
    tree_method="hist",
    device="cuda",               # GPU
    n_estimators=200,
    max_depth=4,
    learning_rate=0.07,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    min_child_weight=10,
    gamma=0.5,
    eval_metric="logloss",
    random_state=42
)

print("\nTraining Liver XGBoost model...")
xgb.fit(X_train, y_train)


# ============================================================
# EVALUATION
# ============================================================
y_pred = xgb.predict(X_test)
y_prob = xgb.predict_proba(X_test)[:, 1]

print("\nLIVER MODEL RESULTS")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("ROC AUC  :", roc_auc_score(y_test, y_prob))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# ============================================================
# SAVE MODEL
# ============================================================
joblib.dump(xgb, os.path.join(MODEL_PATH, "liver_model_gpu.pkl"))
print("\nModel saved: model/liver_model_gpu.pkl")


# ============================================================
# SAMPLE RISK
# ============================================================
risk = y_prob[0] * 100
print(f"\nSample liver disease risk: {risk:.2f}%")
