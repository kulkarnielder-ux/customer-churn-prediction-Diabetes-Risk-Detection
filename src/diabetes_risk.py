"""Educational diabetes-risk classification on generated synthetic data only.

The data is not the Pima Indians Diabetes dataset or real patient data.
This code is not a medical device and must not be used for diagnosis or care.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, ConfusionMatrixDisplay, RocCurveDisplay,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


RANDOM_STATE = 2024
FEATURES = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin",
    "bmi", "diabetes_pedigree_function", "age",
]


def make_synthetic_diabetes_data(n_samples: int = 768, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a toy dataset with plausible-looking columns, not clinical observations."""
    rng = np.random.default_rng(random_state)
    bmi = rng.normal(32, 7, n_samples).clip(15, 67)
    age = rng.integers(21, 81, n_samples)
    glucose = rng.normal(120, 32, n_samples).clip(44, 199)
    insulin = np.exp(rng.normal(4.1, .9, n_samples)).clip(14, 846)
    blood_pressure = rng.normal(72, 12, n_samples).clip(24, 122)
    skin_thickness = rng.normal(29, 11, n_samples).clip(7, 99)
    pregnancies = rng.integers(0, 17, n_samples)
    pedigree = rng.exponential(.47, n_samples).clip(.08, 2.42)
    log_odds = (
        -6 + .035 * glucose + .075 * bmi + .018 * age + .05 * pregnancies
        + .6 * pedigree - .01 * blood_pressure + rng.normal(0, .4, n_samples)
    )
    probability = 1 / (1 + np.exp(-log_odds))
    target = (rng.random(n_samples) < probability).astype(int)
    frame = pd.DataFrame({
        "pregnancies": pregnancies,
        "glucose": glucose,
        "blood_pressure": blood_pressure,
        "skin_thickness": skin_thickness,
        "insulin": insulin,
        "bmi": bmi,
        "diabetes_pedigree_function": pedigree,
        "age": age,
        "outcome": target,
    })
    # Missing values are introduced for the preprocessing demonstration.
    for column, rate in {
        "glucose": .005, "blood_pressure": .014, "skin_thickness": .295,
        "insulin": .489, "bmi": .014,
    }.items():
        frame.loc[rng.random(n_samples) < rate, column] = np.nan
    return frame.round(3)


def train_and_evaluate(data: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    X, y = data[FEATURES], data["outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=RANDOM_STATE, stratify=y
    )
    # Imputation and scaling are fitted only on training folds, avoiding leakage.
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", RobustScaler()),
        ]), FEATURES),
    ])
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=7, min_samples_leaf=6,
                                                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=.07,
                                                        max_depth=2, random_state=RANDOM_STATE),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, estimator in candidates.items():
        model = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "test_roc_auc": roc_auc_score(y_test, probabilities),
            "cv_roc_auc_mean": cv_auc.mean(),
            "cv_roc_auc_std": cv_auc.std(),
        })
        RocCurveDisplay.from_predictions(y_test, probabilities, name=name, ax=ax)
        if name == "Random Forest":
            ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=["Lower score", "Higher score"])
            plt.title("Synthetic diabetes exercise — Random Forest")
            plt.tight_layout()
            plt.savefig(output_dir / "diabetes_confusion_matrix.png", dpi=160)
            plt.close()
            print("\nRandom Forest classification report:")
            print(classification_report(y_test, predictions, zero_division=0))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    ax.set(title="Synthetic diabetes exercise — ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "diabetes_roc_curves.png", dpi=160)
    plt.close(fig)

    results = pd.DataFrame(rows).sort_values("test_roc_auc", ascending=False)
    results.to_csv(output_dir / "diabetes_model_comparison.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=768, help="Number of synthetic rows to generate.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.samples < 100:
        parser.error("--samples must be at least 100.")
    data = make_synthetic_diabetes_data(args.samples)
    print(f"Generated {len(data):,} synthetic rows; positive-label prevalence: {data.outcome.mean():.1%}")
    print("WARNING: synthetic educational data only; not for medical use.")
    print(train_and_evaluate(data, args.output_dir).to_string(index=False))


if __python_placeholder__:
    pass


if __name__ == "__main__":
    main()
