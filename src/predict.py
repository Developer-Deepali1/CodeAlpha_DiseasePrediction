import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer

# Load model + scaler
model = joblib.load("models/breast_cancer_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Get feature names (optional but useful)
data = load_breast_cancer()
feature_names = data.feature_names

def predict_cancer(features_list):
    """
    features_list must contain 30 medical feature values.
    """
    arr = np.array(features_list).reshape(1, -1)
    arr = scaler.transform(arr)
    pred = model.predict(arr)

    if pred == 0:
        print("🚨 The tumor is MALIGNANT (Cancer Detected).")
    else:
        print("✅ The tumor is BENIGN (Non-cancer).")

# Example input (replace with actual values)
sample = data.data[0]
predict_cancer(sample)
