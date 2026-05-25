from pathlib import Path
import pandas as pd

DATA_FILE = Path(__file__).resolve().parent / "data" / "amazon_delivery.csv"

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE)

print(df.head())
print(df.columns)
print(df.info())