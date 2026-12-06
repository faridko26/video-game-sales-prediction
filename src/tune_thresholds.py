"""Compare 0.5 with validation-selected thresholds without changing baseline files.

Run from the repository root: python3 src/tune_thresholds.py
Method: https://scikit-learn.org/stable/modules/classification_threshold.html
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL = ["Console", "Publisher", "Developer", "genre"]
FEATURES = CATEGORICAL + ["release_year"]


def load_data(data_path):
    """Validate the existing processed dataset, using only preselected features."""
    df = pd.read_csv(data_path)
    required = set(FEATURES + ["Game", "game_url", "hit", "sales_m"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty or df["game_url"].isna().any() or df["game_url"].duplicated().any():
        raise ValueError("Processed data must be nonempty with unique, nonmissing game URLs.")
    for name in ["hit", "sales_m", "release_year"]:
        df[name] = pd.to_numeric(df[name], errors="raise")
        if not np.isfinite(df[name].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite values in {name}")
    if not df["hit"].isin([0, 1]).all():
        raise ValueError("hit must contain only 0 and 1.")
    if (df["sales_m"] < 0).any():
        raise ValueError("Sales cannot be negative.")
    if not df["hit"].eq((df["sales_m"] >= 1.0).astype(int)).all():
        raise ValueError("The hit label does not match the one-million-unit rule.")
    if not df["release_year"].eq(df["release_year"].round()).all():
        raise ValueError("Release years must be whole numbers.")
    df["hit"] = df["hit"].astype(int)
    for name in CATEGORICAL:
        df[name] = df[name].fillna("Unknown").astype(str).str.strip()
    # Match train_model.py's ordering and outer 80/20 split.
    return df.sort_values(["release_year", "Game"], kind="mergesort").reset_index(drop=True)


def split_data(df):
    """Keep the last 20% for testing, and reserve 20% of the rest for validation."""
    test_start = int(len(df) * 0.8)
    validation_start = int(test_start * 0.8)
    parts = (df.iloc[:validation_start].copy(),
             df.iloc[validation_start:test_start].copy(),
             df.iloc[test_start:].copy())
    for name, part in zip(["train", "validation", "test"], parts):
        if set(part["hit"].unique()) != {0, 1}:
            raise ValueError(f"The {name} split needs both classes. Review the split design.")
    return parts


def make_preprocessor():
    # A NEW transformer per model avoids sharing/refitting another model's encoder.
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numeric", SimpleImputer(strategy="median"), ["release_year"]),
    ])


def make_models():
    # Preserve the existing hyperparameters. This experiment changes the cutoff,
    # not class weights, feature selection, or the model's hyperparameters.
    classifiers = {
        "Logistic_Regression": LogisticRegression(
            solver="saga", max_iter=5000, tol=1e-3, C=0.1,
            class_weight="balanced", random_state=42,
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=150, max_depth=18, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
    }
    return {name: Pipeline([("preprocessor", make_preprocessor()),
                            ("classifier", model)])
            for name, model in classifiers.items()}


def choose_threshold(y_validation, probabilities):
    """Choose max validation F1; break ties using the highest cutoff.

    Only validation labels may be passed here. Evaluate every distinct score
    rather than a coarse grid, which can miss tightly clustered LR scores.
    """
    y = np.asarray(y_validation)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("Labels and probabilities must be nonempty matching 1D arrays.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Threshold selection needs both validation classes.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    precision, recall, thresholds = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom,
                   out=np.zeros_like(denom), where=denom != 0)
    curve = pd.DataFrame({"threshold": thresholds, "precision_hit": precision,
                          "recall_hit": recall, "f1_hit": f1})
    best = curve.loc[curve["f1_hit"] == curve["f1_hit"].max()]
    return float(best["threshold"].max()), curve


def evaluate(y, probabilities, threshold):
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision_hit": float(precision_score(y, pred, zero_division=0)),
        "recall_hit": float(recall_score(y, pred, zero_division=0)),
        "f1_hit": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }


def save_plots(curves, decisions, comparison, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, curve) in zip(axes, curves.items()):
        for column, label in [("precision_hit", "Precision"),
                              ("recall_hit", "Recall"), ("f1_hit", "F1")]:
            ax.plot(curve["threshold"], curve[column], label=label)
        ax.axvline(0.5, color="gray", linestyle=":", label="Default: 0.5")
        ax.axvline(decisions[name], color="black", linestyle="--", label="Selected cutoff")
        ax.set(title=name.replace("_", " "), xlabel="Probability cutoff",
               ylabel="Validation score", ylim=(0, 1.02))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "validation_thresholds.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(decisions)
    x = np.arange(len(names))
    for offset, setting, color in [(-0.18, "default_0.5", "#8b98ab"),
                                    (0.18, "validation_tuned", "#2f8c83")]:
        values = [float(comparison.loc[(comparison.model == name) &
                   (comparison.setting == setting), "f1_hit"].iloc[0]) for name in names]
        ax.bar(x + offset, values, width=0.35, label=setting.replace("_", " "), color=color)
    ax.set(xticks=x, xticklabels=[n.replace("_", " ") for n in names],
           ylabel="Test F1 for hits", ylim=(0, 1), title="Default versus validation-selected cutoffs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "test_f1_comparison.png", dpi=180)
    plt.close(fig)


def run(data_path, output_root):
    df = load_data(data_path)
    train, validation, test = split_data(df)
    split_info = {}
    for name, part in zip(["train", "validation", "test"], [train, validation, test]):
        split_info[name] = {"rows": len(part), "hits": int(part.hit.sum()),
                            "hit_rate": float(part.hit.mean()),
                            "min_year": int(part.release_year.min()),
                            "max_year": int(part.release_year.max())}
    print("SPLITS (ordered by release year and game name)")
    print(pd.DataFrame(split_info).T.to_string())

    models, decisions, curves, validation_rows, training_warnings = make_models(), {}, {}, [], {}
    # Fit and lock BOTH cutoffs using training/validation data before scoring test data.
    for name, model in models.items():
        print(f"\nTraining {name}...", flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(train[FEATURES], train.hit)
        training_warnings[name] = sorted({str(w.message) for w in caught})
        for message in training_warnings[name]:
            print(f"WARNING: {message}")
        proba = model.predict_proba(validation[FEATURES])[:, 1]
        threshold, curve = choose_threshold(validation.hit, proba)
        decisions[name], curves[name] = threshold, curve
        for setting, cutoff in [("default_0.5", 0.5), ("validation_tuned", threshold)]:
            validation_rows.append({"model": name, "setting": setting,
                                    **evaluate(validation.hit, proba, cutoff)})
        print(f"Locked validation-selected cutoff: {threshold:.8f}")

    val_summary = pd.DataFrame(validation_rows)
    ranked = val_summary[val_summary.setting == "validation_tuned"].sort_values(
        ["f1_hit", "average_precision", "model"], ascending=[False, False, True])
    selected_model = str(ranked.iloc[0].model)
    print(f"\nModel selected on validation data: {selected_model}")
    test_rows = []
    predictions = test[["game_url", "Game", "Console", "release_year", "hit"]].copy()
    for name, model in models.items():
        proba = model.predict_proba(test[FEATURES])[:, 1]
        predictions[name + "_score"] = proba
        for setting, cutoff in [("default_0.5", 0.5), ("validation_tuned", decisions[name])]:
            test_rows.append({"model": name, "setting": setting,
                              **evaluate(test.hit, proba, cutoff)})
            predictions[name + "_" + setting] = (proba >= cutoff).astype(int)

    comparison = pd.DataFrame(test_rows)
    stamp = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f_UTC")
    output = output_root / stamp
    output.mkdir(parents=True, exist_ok=False)
    comparison.to_csv(output / "test_comparison.csv", index=False)
    val_summary.to_csv(output / "validation_summary.csv", index=False)
    pd.concat([curve.assign(model=name) for name, curve in curves.items()], ignore_index=True).to_csv(
        output / "validation_threshold_curves.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    membership = pd.concat([part[["game_url", "release_year", "hit"]].assign(split=name)
                             for name, part in zip(["train", "validation", "test"],
                                                   [train, validation, test])])
    membership.to_csv(output / "split_membership.csv", index=False)

    metadata = {"dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                "features": FEATURES, "success_rule": "sales_m >= 1.0",
                "split": split_info, "cutoffs": decisions,
                "model_selected_on_validation": selected_model,
                "selection_metric": "hit F1; ties use highest cutoff",
                "training_warnings": training_warnings,
                "platform": platform.platform(), "python": platform.python_version(),
                "versions": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "matplotlib"]},
                "model_parameters": {n: m.named_steps["classifier"].get_params()
                                     for n, m in models.items()},
                "refit_after_threshold_selection": False}
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    save_plots(curves, decisions, comparison, output)

    lines = ["# Threshold tuning results", "", "## Method", "",
             "The outer 80/20 split matches the baseline ordering. The last 20% of the earlier "
             "80% becomes validation data (approximately 64/16/20 overall). Preprocessing and "
             "model fitting use training records only. We maximize validation F1 and freeze the "
             "cutoffs before test scoring. No model is refitted after cutoff selection.", "",
             f"Model selected using validation data: **{selected_model}**.", "",
             "## Paired test comparison", "",
             "| Model | Setting | Cutoff | Precision | Recall | F1 | ROC-AUC |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in comparison.to_dict("records"):
        lines.append(f"| {row['model']} | {row['setting']} | {row['threshold']:.6f} | "
                     f"{row['precision_hit']:.3f} | {row['recall_hit']:.3f} | "
                     f"{row['f1_hit']:.3f} | {row['roc_auc']:.3f} |")
    lines += ["", "## Interpretation", ""]
    for name in models:
        rows = comparison[comparison.model == name].set_index("setting")
        delta = float(rows.loc["validation_tuned", "f1_hit"] - rows.loc["default_0.5", "f1_hit"])
        lines.append(f"- {name}: test F1 change = {delta:+.4f}. "
                     "A validation improvement does not guarantee a test improvement.")
    lines += ["", "ROC-AUC and average precision use the same scores at both cutoffs, "
              "so threshold tuning alone does not change them.", "", "## Limitations", "",
              "- Models here train on fewer rows than the original 80/20 baseline. Compare the "
              "paired default/tuned rows here, not just a new F1 against the old reported F1.",
              "- The test records were examined in earlier project work. They are excluded from "
              "cutoff selection in this script, but they are not a completely unseen final holdout.",
              "- Row boundaries can divide a release year. The same title on different platforms "
              "may occur across splits. This is not a full-year or unseen-title evaluation.",
              "- Missing sales, incomplete digital coverage, and different time available to "
              "accumulate sales can bias the findings. A million sales does not measure profit.",
              "- See run_metadata.json for exact package versions and any fitting warnings.",
              "- No raw data, baseline metrics, charts, README, dependencies, or saved models "
              "are overwritten by this script."]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nTEST COMPARISON")
    print(comparison[["model", "setting", "threshold", "precision_hit", "recall_hit",
                      "f1_hit", "roc_auc"]].to_string(index=False))
    print(f"\nResults saved to: {output}")
    print("Use the paired comparison, and report improvements OR declines honestly.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/modeling_dataset.csv")
    parser.add_argument("--output-root", type=Path, default=ROOT / "reports/threshold_tuning")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Processed dataset not found: {args.data}. Use the team's existing processed CSV.")
    run(args.data, args.output_root)


if __name__ == "__main__":
    main()
