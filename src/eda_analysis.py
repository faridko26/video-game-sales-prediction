from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "modeling_dataset.csv"
FIGURES = ROOT / "reports" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("Generating exploratory data analysis graphs...")

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="hit")
plt.title("Distribution of Video Game Sales Success")
plt.xlabel("Success (0 = Unsuccessful, 1 = Successful)")
plt.ylabel("Number of Games")
plt.tight_layout()
plt.savefig(FIGURES / "success_distribution.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
sns.histplot(df["sales_m"], bins=50)
plt.title("Distribution of Video Game Sales")
plt.xlabel("Sales (Millions of Units)")
plt.ylabel("Number of Games")
plt.tight_layout()
plt.savefig(FIGURES / "sales_distribution.png", dpi=300)
plt.close()

top_platforms = df["Console"].value_counts().head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x=top_platforms.values, y=top_platforms.index)
plt.title("Top 10 Platforms by Number of Games")
plt.xlabel("Number of Games")
plt.ylabel("Platform")
plt.tight_layout()
plt.savefig(FIGURES / "top_platforms.png", dpi=300)
plt.close()

platform_stats = df.groupby("Console")["hit"].agg(
    ["mean", "count"]
)

platform_stats = platform_stats[
    platform_stats["count"] >= 50
]

top_success = platform_stats.sort_values(
    "mean", ascending=False
).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x=top_success["mean"], y=top_success.index)
plt.title("Top 10 Platforms by Sales Success Rate")
plt.xlabel("Success Rate")
plt.ylabel("Platform")
plt.tight_layout()
plt.savefig(FIGURES / "platform_success_rates.png", dpi=300)
plt.close()

year_counts = df.groupby("release_year").size()

plt.figure(figsize=(11, 5))
plt.plot(
    year_counts.index,
    year_counts.values,
    marker="o",
    markersize=3
)
plt.title("Video Game Releases Over Time")
plt.xlabel("Release Year")
plt.ylabel("Number of Games")
plt.tight_layout()
plt.savefig(FIGURES / "release_trends.png", dpi=300)
plt.close()

print("EDA graphs saved successfully to reports/figures/")