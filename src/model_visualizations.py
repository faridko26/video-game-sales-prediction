from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "final"
FIGURES = ROOT / "reports" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS / "model_comparison.csv")

sns.set_theme(style="whitegrid")

print("Generating model evaluation graphs...")

plt.figure(figsize=(10, 5))

sns.barplot(
    data=df,
    x="model",
    y="f1_hit"
)

plt.title("Machine Learning Model F1-Score Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("F1-Score")
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(FIGURES / "model_f1_comparison.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 5))

sns.barplot(
    data=df,
    x="model",
    y="roc_auc"
)

plt.title("Machine Learning Model ROC-AUC Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("ROC-AUC")
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(FIGURES / "model_roc_auc.png", dpi=300)
plt.close()

for model in df["model"]:

    metrics_path = RESULTS / f"{model}_metrics.json"

    with open(metrics_path, "r") as file:
        metrics = json.load(file)

    matrix = metrics["confusion_matrix"]

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Hit", "Hit"],
        yticklabels=["Not Hit", "Hit"]
    )

    plt.title(f"Confusion Matrix: {model}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{model}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

print("Model evaluation graphs saved successfully!")