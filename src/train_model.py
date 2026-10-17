from pathlib import Path
import json
import re

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = ROOT / "data" / "raw" / "vgchartz_raw.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "final"
MODELS = ROOT / "models"

for folder in [PROCESSED, RESULTS, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(RAW_DATA)

print("=" * 60)
print("VIDEO GAME SALES SUCCESS PREDICTION")
print("=" * 60)

print(f"\nOriginal records: {len(df):,}")


def convert_sales(value):
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()
    match = re.fullmatch(
        r"([\d,]+(?:\.\d+)?)\s*([kmb]?)",
        text
    )

    if not match:
        return np.nan

    number = float(match.group(1).replace(",", ""))
    unit = match.group(2)

    if unit == "k":
        return number / 1000
    if unit == "b":
        return number * 1000

    return number


df["sales_m"] = df["Total Sales"].apply(convert_sales)

df = df.dropna(subset=["sales_m"]).copy()

df = df.drop_duplicates(subset=["game_url"])

df = df[~df["Console"].isin(["All", "Series"])].copy()


df["hit"] = (df["sales_m"] >= 1.0).astype(int)

print(f"Usable labeled records: {len(df):,}")
print("\nSuccess distribution:")
print(df["hit"].value_counts())


df["release_year"] = pd.to_datetime(
    df["Release Date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
).dt.year

df = df.dropna(subset=["release_year"]).copy()
df["release_year"] = df["release_year"].astype(int)

df = df[
    df["release_year"].between(1970, 2026)
].copy()

features = [
    "Console",
    "Publisher",
    "Developer",
    "genre",
    "release_year"
]

for column in features[:-1]:
    df[column] = (
        df[column]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

df.to_csv(
    PROCESSED / "modeling_dataset.csv",
    index=False
)

df = df.sort_values(
    ["release_year", "Game"]
).reset_index(drop=True)

X = df[features]
y = df["hit"]

split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print(f"\nTraining records: {len(X_train):,}")
print(f"Testing records: {len(X_test):,}")

categorical = [
    "Console",
    "Publisher",
    "Developer",
    "genre"
]

numeric = ["release_year"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="Unknown"
                    )
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )
            ]),
            categorical
        ),
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric
        )
    ]
)

models = {
    "Dummy": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic_Regression": LogisticRegression(
    solver="saga",
    max_iter=5000,
    tol=1e-3,
    C=0.1,
    class_weight="balanced",
    random_state=42
),

    "Decision_Tree": DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    ),

    "Random_Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X_test)[:, 1]
    else:
        probabilities = predictions

    metrics = {
        "model": name,
        "accuracy": accuracy_score(
            y_test, predictions
        ),
        "precision_hit": precision_score(
            y_test, predictions,
            zero_division=0
        ),
        "recall_hit": recall_score(
            y_test, predictions,
            zero_division=0
        ),
        "f1_hit": f1_score(
            y_test, predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
        "average_precision": average_precision_score(
            y_test, probabilities
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions,
            labels=[0, 1]
        ).tolist()
    }

    results.append({
        k: v for k, v in metrics.items()
        if k != "confusion_matrix"
    })

    with open(
        RESULTS / f"{name}_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    joblib.dump(
        pipeline,
        MODELS / f"{name}.joblib"
    )

    print(
        f"Accuracy: {metrics['accuracy']:.4f}"
    )
    print(
        f"F1-Score: {metrics['f1_hit']:.4f}"
    )
    print(
        f"ROC-AUC: {metrics['roc_auc']:.4f}"
    )

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "f1_hit",
    ascending=False
)

comparison.to_csv(
    RESULTS / "model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

print("\nModel training completed successfully!")
print("Results saved to reports/final/")
print("Trained models saved to models/")