from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "vgchartz_raw.csv"
OUTPUT = ROOT / "reports" / "final"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("VIDEO GAME SALES - DATA QUALITY REPORT")
print("=" * 55)

print("\nDataset Dimensions:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nColumn Information:")
print(df.dtypes)

print("\nMissing Values:")
missing = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

print(missing)

print("\nDuplicate Records:")
print("Exact duplicates:", df.duplicated().sum())

if "game_url" in df.columns:
    print(
        "Duplicate game URLs:",
        df["game_url"].dropna().duplicated().sum()
    )

print("\nSummary Statistics:")
print(df.describe(include="all").to_string())

missing.to_csv(
    OUTPUT / "missing_values_report.csv"
)

print("\nData quality report saved successfully.")
