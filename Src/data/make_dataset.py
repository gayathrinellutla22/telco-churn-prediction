import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/telco_churn.csv")
OUT_PATH = Path("data/processed/clean.csv")

def main():
    print("✅ Script started")
    print("Reading:", RAW_PATH)

    df = pd.read_csv(RAW_PATH)
    print("Original shape:", df.shape)

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    if "totalcharges" in df.columns:
        df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")

    df = df.dropna()
    print("Cleaned shape:", df.shape)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print("✅ Saved file to:", OUT_PATH)

if __name__ == "__main__":
    main()