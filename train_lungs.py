import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

from xgboost import XGBClassifier

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("Lungs/Lung Cancer Dataset.csv")

# -----------------------------
# 2. Encode target
# -----------------------------
df["PULMONARY_DISEASE"] = df["PULMONARY_DISEASE"].map({
    "YES": 1,
    "NO": 0
})

# -----------------------------
# 3. Feature selection
# (Diagnostic model)
# -----------------------------
FEATURES = [
    "AGE",
    "GENDER",
    "SMOKING",
    "FINGER_DISCOLORATION",
    "MENTAL_STRESS",
    "EXPOSURE_TO_POLLUTION",
    "LONG_TERM_ILLNESS",
    "ENERGY_LEVEL",
    "IMMUNE_WEAKNESS",
    "BREATHING_ISSUE",
    "ALCOHOL_CONSUMPTION",
    "SMOKING_FAMILY_HISTORY",
    "STRESS_IMMUNE"
]

TARGET = "PULMONARY_DISEASE"

X = df[FEATURES]
y = df[TARGET]

# -----------------------------
# 4. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# -----------------------------
# 5. GPU XGBoost model
# -----------------------------
model = XGBClassifier(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="binary:logistic",
    eval_metric="auc",
    tree_method="hist",   # ✅ correct for XGBoost 2.x
    device="cuda",        # ✅ GPU
    random_state=42
)

# -----------------------------
# 6. Train
# -----------------------------
model.fit(X_train, y_train)

# -----------------------------
# 7. Evaluation
# -----------------------------
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

print("\nLUNG DISEASE MODEL (GPU)")
print("ROC AUC:", roc_auc_score(y_test, y_prob))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# 8. Save model
# -----------------------------
joblib.dump(model, "lung_model_gpu.pkl")

print("\nModel saved as lung_model_gpu.pkl")

# -----------------------------
# 9. Sample prediction
# -----------------------------
sample = pd.DataFrame([{
    "AGE": 45,
    "GENDER": 1,
    "SMOKING": 1,
    "FINGER_DISCOLORATION": 1,
    "MENTAL_STRESS": 1,
    "EXPOSURE_TO_POLLUTION": 1,
    "LONG_TERM_ILLNESS": 0,
    "ENERGY_LEVEL": 72.5,
    "IMMUNE_WEAKNESS": 1,
    "BREATHING_ISSUE": 1,
    "ALCOHOL_CONSUMPTION": 0,
    "SMOKING_FAMILY_HISTORY": 1,
    "STRESS_IMMUNE": 1
}])

risk = model.predict_proba(sample)[0][1] * 100
print(f"\nSample Pulmonary Disease Risk: {risk:.2f}%")
