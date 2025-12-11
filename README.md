# Disease Prediction from Medical Data

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.2-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Project Overview

This project implements a **disease prediction system** using machine learning techniques on medical datasets. The system can predict the presence of a disease based on patient features, leveraging classical ML algorithms and feature analysis.

The repository includes:
- **Exploratory Data Analysis (EDA)**: Visualizations, distributions, correlations
- **Feature importance analysis** using Random Forest
- **Model training**: Logistic Regression, Random Forest, and optionally XGBoost
- **Model evaluation**: Accuracy, classification report, confusion matrix, ROC curves
- **Hyperparameter tuning** for Random Forest
- **Saving trained models** for future predictions
- Example scripts to predict new patient data

---

## Dataset

By default, the notebook uses the **Breast Cancer Wisconsin dataset** from `sklearn`. You can also provide your own dataset in one of the following ways:

1. **CSV file**: Place it in the repository folder and update the path in the notebook (`DATA_PATH`).
2. **NumPy arrays**: Place `data.npy` and `labels.npy` in the repository folder. The notebook can automatically load them.

**Dataset Features (Breast Cancer Wisconsin):**

- `mean radius`, `mean texture`, `mean perimeter`, `mean area`, `mean smoothness`, etc.
- **Target**: 0 = malignant, 1 = benign

---
disease-prediction/
├── notebooks/
│ └── disease_prediction_notebook.ipynb # Full workflow with EDA, training, evaluation
├── models/
│ ├── best_random_forest.pkl
│ ├── logistic_regression.pkl
│ └── xgboost_model.pkl (optional)
├── data/
│ └── disease_data.csv (optional CSV dataset)
├── requirements.txt
└── README.md


---

## Installation

1. **Clone the repository**

```bash
git clone https://github.com/Developer-Deepali1/CodeAlpha_DiseasePrediction.git
cd CodeAlpha_DiseasePrediction


Install dependencies

pip install -r requirements.txt


Key libraries used:

numpy, pandas, matplotlib, seaborn

scikit-learn

Optional: xgboost, scikit-plot, joblib

Usage
Run the Notebook

Open the Jupyter notebook:

jupyter notebook notebooks/disease_prediction_notebook.ipynb


Run cells sequentially:

Load dataset (or use sklearn Breast Cancer dataset)

Perform EDA & visualizations

Train models (Logistic Regression, Random Forest, XGBoost)

Evaluate models with classification reports, confusion matrices, ROC curves

Save best models for future predictions

Load a Saved Model
import joblib
model = joblib.load('models/best_random_forest.pkl')
scaler = joblib.load('scaler.pkl')

# Example prediction
import numpy as np
sample_input = np.array([[14.2, 20.1, 92.5, 500.3, 0.1, 0.2, 0.3, 0.05, 0.2, 0.06, ...]])  # Fill with 30 features
sample_scaled = scaler.transform(sample_input)
prediction = model.predict(sample_scaled)
print("Predicted class:", prediction)

Features

Complete ML pipeline from data preprocessing to model evaluation

Automated handling of missing values and categorical variables

Visualization of feature distributions and pairwise relationships

Feature importance ranking using Random Forest

Stratified train/test split and standard scaling

Hyperparameter tuning for Random Forest

Easy-to-use saved models for predictions

Results (Example)

Random Forest achieved high accuracy on the Breast Cancer dataset

Confusion matrices and ROC curves allow visual inspection of model performance

Top features influencing predictions include mean radius, mean texture, and mean perimeter

Next Steps / Improvements

Support for imbalanced datasets using SMOTE or class-weight adjustments

More robust hyperparameter tuning with Bayesian optimization

Deployment as a Flask/Django API for real-time disease prediction

Integration with IoT devices or healthcare applications for automated alerts

License

This project is licensed under the MIT License.

Author

A.S. Deepali

B.Tech Student, Computer Science & Engineering

GitHub: Developer-Deepali1

Email: your.email@example.com
## Project Structure

