import joblib
import numpy as np
import pandas as pd

print("=" * 60)
print("MULTI-ORGAN DISEASE PREDICTOR - MODEL TESTING")
print("=" * 60)

# Sample test data
test_patient = {
    'age': 45,
    'gender': 1,  # Male
    'height': 175,
    'weight': 80,
    'bmi': 26.1,
    'systolic_bp': 130,
    'diastolic_bp': 85,
    'cholesterol': 2,
    'glucose': 1,
    'smoker': 1,
    'alcohol': 0,
    'physical_activity': 1,
    'heavy_alcohol': 0,
    'high_bp': 1,
    'high_chol': 1,
    'stroke': 0,
    'heart_disease': 0,
    'chol_check': 1,
    'diff_walk': 0,
    'gen_health': 3,
    'mental_health': 5,
    'physical_health': 3,
    'energy_level': 6,
    'serum_creatinine': 1.2,
    'bun_levels': 18.0,
    'gfr': 85.0,
    'protein_in_urine': 0,
    'acr': 20.0,
    'family_history_kidney': 0,
    'edema': 0,
    'total_bilirubin': 0.9,
    'direct_bilirubin': 0.4,
    'alkaline_phosphotase': 210,
    'sgpt': 28,
    'sgot': 32,
    'total_proteins': 6.8,
    'albumin': 3.9,
    'ag_ratio': 1.3,
    'breathing_issue': 0,
    'finger_discoloration': 0,
    'exposure_to_pollution': 1,
    'long_term_illness': 0,
    'smoking_family_history': 1,
    'mental_stress': 1,
    'immune_weakness': 0,
    'sodium': 138.0,
    'potassium': 4.2,
    'calcium': 9.3,
    'phosphorus': 3.7,
    'hemoglobin': 13.5
}

print("\nTest Patient Profile:")
print(f"  Age: {test_patient['age']} years")
print(f"  Gender: {'Male' if test_patient['gender'] == 1 else 'Female'}")
print(f"  BMI: {test_patient['bmi']}")
print(f"  Smoker: {'Yes' if test_patient['smoker'] == 1 else 'No'}")
print(f"  High BP: {'Yes' if test_patient['high_bp'] == 1 else 'No'}")
print(f"  High Cholesterol: {'Yes' if test_patient['high_chol'] == 1 else 'No'}")
print("\n" + "=" * 60)

# Load models
print("\nLoading models...")
models = {}
scalers = {}

try:
    models['diabetes'] = joblib.load('model/diabetes_model_gpu.pkl')
    scalers['diabetes'] = joblib.load('model/diabetes_scaler.pkl')
    print("✓ Diabetes model loaded")
except Exception as e:
    print(f"✗ Diabetes model failed: {e}")

try:
    models['heart'] = joblib.load('model/heart_model_gpu.pkl')
    scalers['heart'] = joblib.load('model/heart_scaler.pkl')
    print("✓ Heart model loaded")
except Exception as e:
    print(f"✗ Heart model failed: {e}")

try:
    models['kidney'] = joblib.load('model/kidney_model_gpu.pkl')
    scalers['kidney'] = joblib.load('model/kidney_scaler.pkl')
    print("✓ Kidney model loaded")
except Exception as e:
    print(f"✗ Kidney model failed: {e}")

try:
    models['liver'] = joblib.load('model/liver_model_gpu_calibrated.pkl')
    print("✓ Liver model loaded")
except Exception as e:
    print(f"✗ Liver model failed: {e}")

try:
    models['lung'] = joblib.load('model/lung_model_gpu_calibrated.pkl')
    print("✓ Lung model loaded")
except Exception as e:
    print(f"✗ Lung model failed: {e}")

print("\n" + "=" * 60)
print("TESTING PREDICTIONS")
print("=" * 60)

# Test Diabetes
if 'diabetes' in models:
    try:
        print("\n[1] DIABETES MODEL")
        X_diabetes = np.array([
            test_patient['high_bp'],
            test_patient['high_chol'],
            test_patient['chol_check'],
            test_patient['bmi'],
            test_patient['smoker'],
            test_patient['stroke'],
            test_patient['heart_disease'],
            test_patient['physical_activity'],
            test_patient['heavy_alcohol'],
            test_patient['gen_health'],
            test_patient['mental_health'],
            test_patient['physical_health'],
            test_patient['diff_walk'],
            test_patient['gender'],
            5  # Age category (simplified)
        ]).reshape(1, -1)
        
        X_scaled = scalers['diabetes'].transform(X_diabetes)
        pred_proba = models['diabetes'].predict_proba(X_scaled)[0][1]
        pred_class = models['diabetes'].predict(X_scaled)[0]
        
        print(f"   Risk Probability: {pred_proba*100:.2f}%")
        print(f"   Classification: {'HIGH RISK' if pred_class == 1 else 'LOW RISK'}")
        print(f"   Input shape: {X_diabetes.shape}")
        print(f"   ✓ SUCCESS")
    except Exception as e:
        print(f"   ✗ FAILED: {e}")

# Test Heart
if 'heart' in models:
    try:
        print("\n[2] HEART MODEL")
        X_heart = np.array([
            test_patient['age'],  # Age in years (already converted during training)
            2 if test_patient['gender'] == 1 else 1,  # 1=Female, 2=Male
            test_patient['height'],
            test_patient['weight'],
            test_patient['systolic_bp'],
            test_patient['diastolic_bp'],
            test_patient['cholesterol'],
            test_patient['glucose'],
            test_patient['smoker'],
            test_patient['alcohol'],
            test_patient['physical_activity']
        ]).reshape(1, -1)
        
        X_scaled = scalers['heart'].transform(X_heart)
        pred_proba = models['heart'].predict_proba(X_scaled)[0][1]
        pred_class = models['heart'].predict(X_scaled)[0]
        
        print(f"   Risk Probability: {pred_proba*100:.2f}%")
        print(f"   Classification: {'HIGH RISK' if pred_class == 1 else 'LOW RISK'}")
        print(f"   Input shape: {X_heart.shape}")
        print(f"   ✓ SUCCESS")
    except Exception as e:
        print(f"   ✗ FAILED: {e}")

# Test Kidney
if 'kidney' in models:
    try:
        print("\n[3] KIDNEY MODEL")
        X_kidney = np.array([
            test_patient['age'],
            test_patient['bmi'],
            test_patient['smoker'],
            test_patient['physical_activity'],
            test_patient['family_history_kidney'],
            test_patient['serum_creatinine'],
            test_patient['bun_levels'],
            test_patient['gfr'],
            test_patient['protein_in_urine'],
            test_patient['acr'],
            test_patient['sodium'],
            test_patient['potassium'],
            test_patient['calcium'],
            test_patient['phosphorus'],
            test_patient['hemoglobin'],
            test_patient['systolic_bp'],
            test_patient['diastolic_bp'],
            test_patient['edema']
        ]).reshape(1, -1)
        
        X_scaled = scalers['kidney'].transform(X_kidney)
        pred_proba = models['kidney'].predict_proba(X_scaled)[0][1]
        pred_class = models['kidney'].predict(X_scaled)[0]
        
        print(f"   Risk Probability: {pred_proba*100:.2f}%")
        print(f"   Classification: {'HIGH RISK' if pred_class == 1 else 'LOW RISK'}")
        print(f"   Input shape: {X_kidney.shape}")
        print(f"   ✓ SUCCESS")
    except Exception as e:
        print(f"   ✗ FAILED: {e}")

# Test Liver
if 'liver' in models:
    try:
        print("\n[4] LIVER MODEL")
        X_liver = pd.DataFrame([{
            'Age_of_the_patient': test_patient['age'],
            'Gender_of_the_patient': test_patient['gender'],
            'Total_Bilirubin': test_patient['total_bilirubin'],
            'Direct_Bilirubin': test_patient['direct_bilirubin'],
            'Alkphos_Alkaline_Phosphotase': test_patient['alkaline_phosphotase'],
            'Sgpt_Alamine_Aminotransferase': test_patient['sgpt'],
            'Sgot_Aspartate_Aminotransferase': test_patient['sgot'],
            'Total_Protiens': test_patient['total_proteins'],
            'ALB_Albumin': test_patient['albumin'],
            'AG_Ratio_Albumin_and_Globulin_Ratio': test_patient['ag_ratio']
        }])
        
        pred_proba = models['liver'].predict_proba(X_liver)[0][1]
        pred_class = models['liver'].predict(X_liver)[0]
        
        print(f"   Risk Probability: {pred_proba*100:.2f}%")
        print(f"   Classification: {'HIGH RISK' if pred_class == 1 else 'LOW RISK'}")
        print(f"   Input shape: {X_liver.shape}")
        print(f"   ✓ SUCCESS")
    except Exception as e:
        print(f"   ✗ FAILED: {e}")

# Test Lung
if 'lung' in models:
    try:
        print("\n[5] LUNG MODEL")
        mental_stress = test_patient['mental_stress']
        immune_weakness = test_patient['immune_weakness']
        stress_immune = mental_stress * immune_weakness
        
        X_lung = np.array([
            test_patient['age'],
            test_patient['gender'],
            test_patient['smoker'],
            test_patient['finger_discoloration'],
            mental_stress,
            test_patient['exposure_to_pollution'],
            test_patient['long_term_illness'],
            test_patient['energy_level'],
            immune_weakness,
            test_patient['breathing_issue'],
            test_patient['alcohol'],
            test_patient['smoking_family_history'],
            stress_immune
        ]).reshape(1, -1)
        
        pred_proba = models['lung'].predict_proba(X_lung)[0][1]
        pred_class = models['lung'].predict(X_lung)[0]
        
        print(f"   Risk Probability: {pred_proba*100:.2f}%")
        print(f"   Classification: {'HIGH RISK' if pred_class == 1 else 'LOW RISK'}")
        print(f"   Input shape: {X_lung.shape}")
        print(f"   ✓ SUCCESS")
    except Exception as e:
        print(f"   ✗ FAILED: {e}")

print("\n" + "=" * 60)
print("TESTING COMPLETE")
print("=" * 60)
print("\nNOTE: If all models show ✓ SUCCESS, they are working correctly!")
print("You can now proceed with the Flask web interface.")