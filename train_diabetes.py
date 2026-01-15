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
DATA_PATH = os.path.join(
    BASE_DIR,
    "Diabetes",
    "diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
)
MODEL_PATH = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_PATH, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================
df = pd.read_csv(DATA_PATH)


# ============================================================
# TARGET
# ============================================================
y = df["Diabetes_binary"]


# ============================================================
# FINAL CLEAN FEATURE SET (NO SOCIOECONOMIC / NO DIET NOISE)
# ============================================================
FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "HvyAlcoholConsump",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age"
]

X = df[FEATURES]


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
# XGBOOST GPU MODEL
# ============================================================
xgb = XGBClassifier(
    tree_method="hist",
    device="cuda",              # 🔥 GPU
    n_estimators=350,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

print("\nTraining CLEAN Diabetes XGBoost model on GPU...")
xgb.fit(X_train_scaled, y_train)


# ============================================================
# EVALUATION
# ============================================================
y_pred = xgb.predict(X_test_scaled)
y_prob = xgb.predict_proba(X_test_scaled)[:, 1]

print("\nDIABETES MODEL RESULTS (FINAL)")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("ROC AUC  :", roc_auc_score(y_test, y_prob))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# ============================================================
# SAVE MODEL & SCALER
# ============================================================
joblib.dump(xgb, os.path.join(MODEL_PATH, "diabetes_model_gpu.pkl"))
joblib.dump(scaler, os.path.join(MODEL_PATH, "diabetes_scaler.pkl"))

print("\nModel saved:")
print(" - model/diabetes_model_gpu.pkl")
print(" - model/diabetes_scaler.pkl")


# ============================================================
# SINGLE SAMPLE TEST
# ============================================================
sample = X_test_scaled[0].reshape(1, -1)
risk = xgb.predict_proba(sample)[0][1]
print(f"\nSample diabetes risk: {risk * 100:.2f}%")
