import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

# Load dataset again
df = pd.read_csv("Lungs/Lung Cancer Dataset.csv")
df["PULMONARY_DISEASE"] = df["PULMONARY_DISEASE"].map({"YES": 1, "NO": 0})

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

X = df[FEATURES]
y = df["PULMONARY_DISEASE"]

X_train, X_cal, y_train, y_cal = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Load trained model
base_model = joblib.load("lung_model_gpu.pkl")

# Calibrate
calibrated_model = CalibratedClassifierCV(
    base_model,
    method="isotonic",
    cv="prefit"
)

calibrated_model.fit(X_cal, y_cal)

# Save
joblib.dump(calibrated_model, "lung_model_gpu_calibrated.pkl")

print("Calibrated model saved")
