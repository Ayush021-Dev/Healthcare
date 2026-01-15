import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV


# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "liver/Liver Patient Dataset (LPD)_train.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model")


# ============================================================
# LOAD DATA
# ============================================================
df = pd.read_csv(DATA_PATH, encoding="latin1")

# Clean column names
df.columns = (
    df.columns
      .str.strip()
      .str.replace(" ", "_")
      .str.replace(r"[^a-zA-Z0-9_]", "", regex=True)
)

# Target
df = df.rename(columns={"Result": "liver_disease"})
df["liver_disease"] = df["liver_disease"].map({1: 1, 2: 0})


# ============================================================
# SAME PREPROCESSING AS TRAINING (CRITICAL)
# ============================================================

# Gender
df["Gender_of_the_patient"] = df["Gender_of_the_patient"].fillna(
    df["Gender_of_the_patient"].mode()[0]
)
df["Gender_of_the_patient"] = df["Gender_of_the_patient"].map({
    "Male": 1,
    "Female": 0
})

# Numeric imputation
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
# SPLIT CALIBRATION SET
# ============================================================
X_train, X_cal, y_train, y_cal = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================
base_model = joblib.load(
    os.path.join(MODEL_PATH, "liver_model_gpu.pkl")
)


# ============================================================
# CALIBRATION
# ============================================================
calibrated_model = CalibratedClassifierCV(
    base_model,
    method="isotonic",   # best for strong models
    cv="prefit"
)

print("\nCalibrating liver model...")
calibrated_model.fit(X_cal, y_cal)


# ============================================================
# SAVE CALIBRATED MODEL
# ============================================================
joblib.dump(
    calibrated_model,
    os.path.join(MODEL_PATH, "liver_model_gpu_calibrated.pkl")
)

print("\nCalibrated model saved:")
print(" - model/liver_model_gpu_calibrated.pkl")
