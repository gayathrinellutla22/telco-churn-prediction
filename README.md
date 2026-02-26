# Telco Customer Churn Prediction (End-to-End ML Pipeline)

## Project Overview
Built an end-to-end machine learning pipeline to predict telecom customer churn using the IBM Telco dataset. The model helps identify customers likely to leave, enabling data-driven retention strategies.

## Pipeline
- Data cleaning and preprocessing
- Feature engineering and encoding
- Stratified train-test split
- Model comparison (Logistic Regression vs XGBoost)
- Evaluation using ROC-AUC
- Saved deployable model artifact

## Results
- Logistic Regression ROC-AUC: 0.8365
- XGBoost ROC-AUC: 0.8333

## Tech Stack
Python, Pandas, Scikit-learn, XGBoost

## How to Run
pip install -r requirements.txt  
python src/data/make_dataset.py  
python src/features/build_features.py  
python src/models/train.py