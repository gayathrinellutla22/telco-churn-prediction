import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

CLEAN_PATH = Path("data/processed/clean.csv")
OUT_DIR = Path("data/processed")

def main():
    print(" Feature engineering started")

    df = pd.read_csv(CLEAN_PATH)
    print("Clean data shape:", df.shape)

    
    df["churn"] = df["churn"].map({"Yes": 1, "No": 0})

    
    if "customerid" in df.columns:
        df = df.drop(columns=["customerid"])

    
    X = df.drop(columns=["churn"])
    y = df["churn"]

    
    X = pd.get_dummies(X, drop_first=True)

   
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    
    X_train.to_csv(OUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUT_DIR / "y_test.csv", index=False)

    print(" Saved: X_train, X_test, y_train, y_test inside data/processed/")
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

if __name__ == "__main__":
    main()