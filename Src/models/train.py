import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import joblib

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")

def main():
    print("Loading training data...")

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

   
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
    print(f"Logistic Regression ROC-AUC: {lr_auc:.4f}")

    
    print("Training XGBoost...")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42
    )

    xgb.fit(X_train, y_train)
    xgb_auc = roc_auc_score(y_test, xgb.predict_proba(X_test)[:, 1])
    print(f"XGBoost ROC-AUC: {xgb_auc:.4f}")

   
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(xgb, MODEL_DIR / "churn_model.pkl")

    print("Model saved to models/churn_model.pkl")

if __name__ == "__main__":
    main()