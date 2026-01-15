from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load all models and scalers
models = {
    'diabetes': joblib.load('model/diabetes_model_gpu.pkl'),
    'heart': joblib.load('model/heart_model_gpu.pkl'),
    'kidney': joblib.load('model/kidney_model_gpu.pkl'),
    'liver': joblib.load('model/liver_model_gpu_calibrated.pkl'),
    'lung': joblib.load('model/lung_model_gpu_calibrated.pkl')
}

scalers = {
    'diabetes': joblib.load('model/diabetes_scaler.pkl'),
    'heart': joblib.load('model/heart_scaler.pkl'),
    'kidney': joblib.load('model/kidney_scaler.pkl')
}


def prepare_diabetes_input(data):
    """Prepare input for diabetes model"""
    features = [
        data.get('high_bp', 0),
        data.get('high_chol', 0),
        data.get('chol_check', 1),
        data.get('bmi', 25.0),
        data.get('smoker', 0),
        data.get('stroke', 0),
        data.get('heart_disease', 0),
        data.get('physical_activity', 1),
        data.get('heavy_alcohol', 0),
        data.get('gen_health', 3),
        data.get('mental_health', 0),
        data.get('physical_health', 0),
        data.get('diff_walk', 0),
        data.get('gender', 1),  # 1=Male, 0=Female
        data.get('age', 5)  # Age category
    ]
    X = np.array(features).reshape(1, -1)
    X_scaled = scalers['diabetes'].transform(X)
    return X_scaled


def prepare_heart_input(data):
    """Prepare input for heart model"""
    # age, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active
    features = [
        data.get('age', 50),  # Age in years (already converted during training)
        data.get('gender', 2),  # 1=Female, 2=Male
        data.get('height', 170),
        data.get('weight', 70),
        data.get('systolic_bp', 120),
        data.get('diastolic_bp', 80),
        data.get('cholesterol', 1),  # 1=normal, 2=above, 3=well above
        data.get('glucose', 1),  # 1=normal, 2=above, 3=well above
        data.get('smoker', 0),
        data.get('alcohol', 0),
        data.get('active', 1)
    ]
    X = np.array(features).reshape(1, -1)
    X_scaled = scalers['heart'].transform(X)
    return X_scaled


def prepare_kidney_input(data):
    """Prepare input for kidney model"""
    features = [
        data.get('age', 50),
        data.get('bmi', 25.0),
        data.get('smoker', 0),
        data.get('physical_activity', 1),
        data.get('family_history_kidney', 0),
        data.get('serum_creatinine', 1.0),
        data.get('bun_levels', 15.0),
        data.get('gfr', 90.0),
        data.get('protein_in_urine', 0),
        data.get('acr', 15.0),
        data.get('sodium', 140.0),
        data.get('potassium', 4.0),
        data.get('calcium', 9.5),
        data.get('phosphorus', 3.5),
        data.get('hemoglobin', 14.0),
        data.get('systolic_bp', 120),
        data.get('diastolic_bp', 80),
        data.get('edema', 0)
    ]
    X = np.array(features).reshape(1, -1)
    X_scaled = scalers['kidney'].transform(X)
    return X_scaled


def prepare_liver_input(data):
    """Prepare input for liver model"""
    df_dict = {
        'Age_of_the_patient': data.get('age', 50),
        'Gender_of_the_patient': data.get('gender', 1),  # 1=Male, 0=Female
        'Total_Bilirubin': data.get('total_bilirubin', 0.8),
        'Direct_Bilirubin': data.get('direct_bilirubin', 0.3),
        'Alkphos_Alkaline_Phosphotase': data.get('alkaline_phosphotase', 200),
        'Sgpt_Alamine_Aminotransferase': data.get('sgpt', 25),
        'Sgot_Aspartate_Aminotransferase': data.get('sgot', 30),
        'Total_Protiens': data.get('total_proteins', 7.0),
        'ALB_Albumin': data.get('albumin', 4.0),
        'AG_Ratio_Albumin_and_Globulin_Ratio': data.get('ag_ratio', 1.2)
    }
    X = pd.DataFrame([df_dict])
    return X


def prepare_lung_input(data):
    """Prepare input for lung model"""
    # Calculate stress_immune interaction
    mental_stress = data.get('mental_stress', 0)
    immune_weakness = data.get('immune_weakness', 0)
    stress_immune = mental_stress * immune_weakness
    
    features = [
        data.get('age', 50),
        data.get('gender', 1),  # 1=Male, 0=Female
        data.get('smoker', 0),
        data.get('finger_discoloration', 0),
        mental_stress,
        data.get('exposure_to_pollution', 0),
        data.get('long_term_illness', 0),
        data.get('energy_level', 5),
        immune_weakness,
        data.get('breathing_issue', 0),
        data.get('alcohol', 0),
        data.get('smoking_family_history', 0),
        stress_immune
    ]
    X = np.array(features).reshape(1, -1)
    return X


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        results = {}
        
        # Diabetes prediction
        try:
            X_diabetes = prepare_diabetes_input(data)
            diabetes_pred = models['diabetes'].predict_proba(X_diabetes)[0][1]
            results['diabetes'] = {
                'risk_percentage': round(diabetes_pred * 100, 2),
                'risk_level': get_risk_level(diabetes_pred)
            }
        except Exception as e:
            results['diabetes'] = {'error': str(e)}
        
        # Heart prediction
        try:
            X_heart = prepare_heart_input(data)
            heart_pred = models['heart'].predict_proba(X_heart)[0][1]
            results['heart'] = {
                'risk_percentage': round(heart_pred * 100, 2),
                'risk_level': get_risk_level(heart_pred)
            }
        except Exception as e:
            results['heart'] = {'error': str(e)}
        
        # Kidney prediction
        try:
            X_kidney = prepare_kidney_input(data)
            kidney_pred = models['kidney'].predict_proba(X_kidney)[0][1]
            results['kidney'] = {
                'risk_percentage': round(kidney_pred * 100, 2),
                'risk_level': get_risk_level(kidney_pred)
            }
        except Exception as e:
            results['kidney'] = {'error': str(e)}
        
        # Liver prediction
        try:
            X_liver = prepare_liver_input(data)
            liver_pred = models['liver'].predict_proba(X_liver)[0][1]
            results['liver'] = {
                'risk_percentage': round(liver_pred * 100, 2),
                'risk_level': get_risk_level(liver_pred)
            }
        except Exception as e:
            results['liver'] = {'error': str(e)}
        
        # Lung prediction
        try:
            X_lung = prepare_lung_input(data)
            lung_pred = models['lung'].predict_proba(X_lung)[0][1]
            results['lung'] = {
                'risk_percentage': round(lung_pred * 100, 2),
                'risk_level': get_risk_level(lung_pred)
            }
        except Exception as e:
            results['lung'] = {'error': str(e)}
        
        return jsonify(results)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


def get_risk_level(probability):
    """Convert probability to risk level"""
    if probability < 0.3:
        return 'Low'
    elif probability < 0.6:
        return 'Moderate'
    else:
        return 'High'


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)