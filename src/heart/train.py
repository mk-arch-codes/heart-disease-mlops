"""Train and compare models, log everything to MLflow, save the best one.

Run: python -m heart.train
"""

import json
import os
from datetime import UTC, datetime

import joblib
import matplotlib

matplotlib.use("Agg")  # no screen needed (CI, servers)
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from heart.config import (  # noqa: E402
    ARTIFACTS_DIR,
    EXPERIMENT,
    FEATURES,
    MLFLOW_URI,
    MODEL_PATH,
    TARGET,
)
from heart.data import load_processed  # noqa: E402
from heart.pipeline import build_pipeline  # noqa: E402

SEED = 42
TARGET_RECALL = 0.90  # missing a sick patient costs more than a false alarm
REGISTERED_NAME = "heart-disease-classifier"
# We wrote these files ourselves, so these scikit-learn/numpy internals are safe to reload.
SKOPS_TRUSTED = ["numpy.dtype", "sklearn.tree._tree.Tree"]
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

CANDIDATES = {
    "logistic_regression": (
        LogisticRegression(max_iter=2000),
        {"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
    ),
    "random_forest": (
        RandomForestClassifier(random_state=SEED),
        {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 4, 8],
            "model__min_samples_leaf": [1, 3, 5],
        },
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(random_state=SEED),
        {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3],
        },
    ),
}


def pick_threshold(y_true: np.ndarray, proba: np.ndarray, target_recall: float) -> float:
    """Highest cut-off that still catches at least `target_recall` of sick patients."""
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    ok = thresholds[recall[:-1] >= target_recall]
    return float(ok.max()) if len(ok) else 0.5


def scores(y_true, y_pred, proba) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def plot_and_log(name: str, y_true, y_pred, proba) -> None:
    plot_dir = ARTIFACTS_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for kind, draw in {
        "confusion_matrix": lambda ax: ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, display_labels=["no disease", "disease"], ax=ax, colorbar=False
        ),
        "roc_curve": lambda ax: RocCurveDisplay.from_predictions(y_true, proba, ax=ax, name=name),
    }.items():
        fig, ax = plt.subplots(figsize=(5, 4))
        draw(ax)
        ax.set_title(f"{name} – {kind.replace('_', ' ')} (test set)")
        fig.tight_layout()
        fig.savefig(plot_dir / f"{name}_{kind}.png", dpi=120)
        mlflow.log_figure(fig, f"plots/{kind}.png")
        plt.close(fig)


def train_one(name, estimator, grid, X_train, y_train, X_test, y_test) -> dict:
    with mlflow.start_run(run_name=name) as run:
        search = GridSearchCV(
            build_pipeline(estimator), grid, cv=CV, scoring=SCORING, refit="roc_auc", n_jobs=-1
        )
        search.fit(X_train, y_train)
        res = search.cv_results_

        # One child run per grid setting, so every tried combination is visible in MLflow.
        for i, params in enumerate(res["params"]):
            with mlflow.start_run(run_name=f"{name}-{i:02d}", nested=True):
                mlflow.log_params(params)
                mlflow.log_metrics({f"cv_{s}": res[f"mean_test_{s}"][i] for s in SCORING})

        best = search.best_estimator_
        cv_best = {f"cv_{s}": float(res[f"mean_test_{s}"][search.best_index_]) for s in SCORING}

        # Cut-off chosen on out-of-fold training predictions, never on the test set.
        oof = cross_val_predict(best, X_train, y_train, cv=CV, method="predict_proba")[:, 1]
        threshold = pick_threshold(y_train.to_numpy(), oof, TARGET_RECALL)

        proba = best.predict_proba(X_test)[:, 1]
        pred = (proba >= threshold).astype(int)
        test = {f"test_{k}": float(v) for k, v in scores(y_test, pred, proba).items()}
        test_default = {
            f"test_{k}_at_0.5": float(v)
            for k, v in scores(y_test, (proba >= 0.5).astype(int), proba).items()
            if k != "roc_auc"  # ROC-AUC does not depend on the cut-off
        }

        mlflow.log_params({**search.best_params_, "model_type": name, "cv_folds": CV.n_splits})
        mlflow.log_metrics({**cv_best, **test, **test_default, "threshold": threshold})
        plot_and_log(name, y_test, pred, proba)
        info = mlflow.sklearn.log_model(
            best, name="model", input_example=X_train.head(3), skops_trusted_types=SKOPS_TRUSTED
        )

        return {
            "name": name,
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "best_params": search.best_params_,
            "threshold": threshold,
            "pipeline": best,
            **cv_best,
            **test,
            **test_default,
        }


def main() -> None:
    df = load_processed()
    X, y = df[FEATURES].astype(float), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, (ARTIFACTS_DIR / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)

    results = [
        train_one(name, est, grid, X_train, y_train, X_test, y_test)
        for name, (est, grid) in CANDIDATES.items()
    ]
    # Pick on cross-validation score, not the test set, so the test numbers stay honest.
    winner = max(results, key=lambda r: r["cv_roc_auc"])
    mlflow.register_model(winner["model_uri"], REGISTERED_NAME)

    version = f"{datetime.now(UTC):%Y%m%d-%H%M}-{os.getenv('GITHUB_SHA', 'local')[:7]}"
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": winner["pipeline"],
            "threshold": round(winner["threshold"], 4),
            "model_name": winner["name"],
            "version": version,
        },
        MODEL_PATH,
    )

    table = pd.DataFrame([{k: v for k, v in r.items() if k != "pipeline"} for r in results])
    summary = {"winner": winner["name"], "version": version, "models": table.to_dict("records")}
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))

    cols = ["name", "cv_roc_auc", "cv_recall", "threshold", "test_accuracy",
            "test_precision", "test_recall", "test_f1", "test_roc_auc"]  # fmt: skip
    print(table[cols].round(3).to_string(index=False))
    print(f"\nwinner: {winner['name']}  saved to {MODEL_PATH}  version {version}")


if __name__ == "__main__":
    main()
