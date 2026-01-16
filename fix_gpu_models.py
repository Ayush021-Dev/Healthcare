"""
Fix GPU Models - Convert to CPU-compatible versions
This script loads GPU-trained models and saves them in CPU-compatible format
"""

import joblib
import os

MODEL_DIR = 'model'

print("=" * 60)
print("CONVERTING GPU MODELS TO CPU-COMPATIBLE FORMAT")
print("=" * 60)

models_to_fix = [
    ('diabetes_model_gpu.pkl', 'Diabetes'),
    ('heart_model_gpu.pkl', 'Heart'),
    ('kidney_model_gpu.pkl', 'Kidney'),
    ('liver_model_gpu_calibrated.pkl', 'Liver'),
    ('lung_model_gpu_calibrated.pkl', 'Lung')
]

for model_file, model_name in models_to_fix:
    model_path = os.path.join(MODEL_DIR, model_file)
    
    try:
        print(f"\n[{model_name}] Loading from {model_file}...")
        model = joblib.load(model_path)
        
        # Try to set device to CPU
        if hasattr(model, 'set_params'):
            try:
                model.set_params(device='cpu')
                print(f"  ✓ Set main model to CPU")
            except:
                print(f"  ⚠ Could not set main model device")
        
        # For calibrated models
        if hasattr(model, 'calibrated_classifiers_'):
            print(f"  Found calibrated model, fixing base estimators...")
            for i, calibrated_clf in enumerate(model.calibrated_classifiers_):
                if hasattr(calibrated_clf.estimator, 'set_params'):
                    try:
                        calibrated_clf.estimator.set_params(device='cpu')
                        print(f"    ✓ Calibrated classifier {i+1} set to CPU")
                    except:
                        print(f"    ⚠ Could not set calibrated classifier {i+1}")
        
        # Save the fixed model
        backup_path = model_path.replace('.pkl', '_backup.pkl')
        print(f"  Creating backup at {backup_path}...")
        os.rename(model_path, backup_path)
        
        print(f"  Saving CPU-compatible model to {model_path}...")
        joblib.dump(model, model_path)
        
        print(f"  ✓ {model_name} model successfully converted!")
        
    except Exception as e:
        print(f"  ✗ Error processing {model_name}: {e}")

print("\n" + "=" * 60)
print("CONVERSION COMPLETE!")
print("=" * 60)
print("\nBackup files created with '_backup.pkl' suffix")
print("Original GPU models backed up in case you need them.")
print("\nYou can now run: python app.py")
print("The XGBoost GPU warning should be gone.")