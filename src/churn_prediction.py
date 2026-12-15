"""Customer churn classification using an explicitly synthetic telecom dataset.

This is a learning/demo workflow. It is not trained on a real telecom customer
population and its metrics should not be interpreted as production evidence.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


RANDOM_STATE = 42
NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "num_services", "senior_citizen"]
CATEGORICAL_FEATURES = [
    "contract_type", "payment_method", "tech_support", "online_security",
    "paperless_billing", "dependents", "internet_service",
]


def make_synthetic_telecom_data(n_samples: int = 5000, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Create deterministic synthetic telecom records for experimentation."""
    rng = np.random.default_rng(random_state)
    frame = pd.DataFrame({
        "tenure_months": rng.integers(1, 73, n_samples),
        "monthly_charges": rng.uniform(20, 120, n_samples).round(2),
        "num_services": rng.integers(1, 8, n_samples),
        "contract_type": rng.choice(["Month-to-month", "One year", "Two year"], n_samples, p=[.55, .25, .20]),
        "payment_method": rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n_samples),
        "tech_support": rng.choice(["Yes", "No"], n_samples, p=[.4, .6]),
        "online_security": rng.choice(["Yes", "No"], n_samples, p=[.35, .65]),
        "paperless_billing": rng.choice(["Yes", "No"], n_samples, p=[.6, .4]),
        "senior_citizen": rng.choice([0, 1], n_samples, p=[.84, .16]),
        "dependents": rng.choice(["Yes", "No"], n_samples, p=[.3, .7]),
        "internet_service": rng.choice(["DSL", "Fiber optic", "No"], n_samples, p=[.34, .44, .22]),
    })
    churn_score = (
        .30
        + .25 * (frame["contract_type"] == "Month-to-month")
        - .15 * (frame["contract_type"] == "Two year")
        + .15 * (frame["internet_service"] == "Fiber optic")
        - .10 * (frame["tech_support"] == "Yes")
        - .10 * (frame["online_security"] == "Yes")
        + .08 * (frame["monthly_charges"] > 80)
        - .08 * (frame["tenure_months"] > 36)
        + .05 * (frame["payment_method"] == "Electronic check")
        + rng.normal(0, .05, n_samples)
    ).clip(.02, .95)
    frame["churn"] = (rng.random(n_samples) < churn_score).astype(int)
    return frame


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def train_and_evaluate(data: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Train models with preprocessing inside each pipeline to prevent leakage."""
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=RANDOM_STATE, stratify=y
    )
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=8, min_samples_leaf=8,
                                                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=.08,
                                                        max_depth=3, random_state=RANDOM_STATE),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for name, estimator in candidates.items():
        model = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= .5).astype(int)
        auc = roc_auc_score(y_test, probabilities)
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "recall": __import__("sklearn.metrics").metrics.recall_score(y_test, predictions, zero_division=0),
            "test_roc_auc": auc,
            "cv_roc_auc_mean": cv_auc.mean(),
            "cv_roc_auc_std": cv_auc.std(),
        })
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        curves.append((name, fpr, tpr, auc))
        if name == "Random Forest":
            ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=["Retained", "Churned"])
            plt.title("Customer churn — Random Forest")
            plt.tight_layout()
            plt.savefig(output_dir / "churn_confusion_matrix.png", dpi=160)
            plt.close()
            print("\nRandom Forest classification report:")
            print(classification_report(y_test, predictions, target_names=["Retained", "Churned"], zero_division=0))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    for name, fpr, tpr, auc in curves:
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.set(title="Customer churn — ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output_dir / "churn_roc_curves.png", dpi=160)
    plt.close(fig)

    results = pd.DataFrame(rows).sort_values("test_roc_auc", ascending=False)
    results.to_csv(output_dir / "churn_model_comparison.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5000, help="Number of synthetic records to generate.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.samples < 100:
        parser.error("--samples must be at least 100.")
    data = make_synthetic_telecom_data(args.samples)
    print(f"Generated {len(data):,} synthetic records; churn prevalence: {data.churn.mean():.1%}")
    print(train_and_evaluate(data, args.output_dir).to_string(index=False))


if __name__ == "__main__":
    main()
