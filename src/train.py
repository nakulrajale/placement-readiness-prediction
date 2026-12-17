"""Train a baseline, an ANN and a DNN, compare them, and save the best.

Run:  python -m src.train
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (CLASSES, FEATURE_NAMES, MODEL_PATH, RANDOM_STATE, REPORT_DIR, TARGET)
from .preprocessing import load_data, split_data


def make_pipeline(estimator) -> Pipeline:
    """Imputing and scaling live inside the pipeline, so they are fitted on
    training data only and reused unchanged at prediction time."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", estimator),
    ])


def mlp(layers, alpha) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=layers, activation="relu", solver="adam",
        alpha=alpha, batch_size=64, learning_rate_init=0.001, max_iter=500,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
        random_state=RANDOM_STATE,
    )


def candidate_models() -> dict:
    return {
        "Logistic Regression (baseline)": make_pipeline(LogisticRegression(max_iter=1000)),
        "ANN (1 hidden layer)": make_pipeline(mlp((32,), alpha=0.01)),
        "DNN (3 hidden layers)": make_pipeline(mlp((64, 32, 16), alpha=0.05)),
    }


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models, results = candidate_models(), {}
    for name, model in models.items():
        # Model selection uses cross-validation on TRAINING data only.
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results[name] = {
            "cv_f1_macro": round(float(scores.mean()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "test_f1_macro": round(float(f1_score(y_test, predictions, average="macro")), 4),
        }
        print(f"{name:32s} {results[name]}")

    # The app is an ANN/DNN project, so deploy the better neural network.
    neural = [n for n in models if n.startswith(("ANN", "DNN"))]
    best_name = max(neural, key=lambda n: results[n]["cv_f1_macro"])
    best = models[best_name]
    predictions = best.predict(X_test)
    report = classification_report(y_test, predictions, target_names=CLASSES)
    print(f"\nSelected model: {best_name}\n\n{report}")

    # Benchmarks: typical values of students labelled "Ready" (training set only).
    ready = X_train[y_train == CLASSES.index("Ready")]
    benchmarks = ready.median().to_dict()

    joblib.dump({"model": best, "name": best_name, "benchmarks": benchmarks}, MODEL_PATH)
    (REPORT_DIR / "metrics.json").write_text(
        json.dumps({"selected": best_name, "models": results}, indent=2))
    (REPORT_DIR / "classification_report.txt").write_text(report)

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=CLASSES, cmap="Blues")
    plt.title(best_name)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    importance = permutation_importance(
        best, X_test, y_test, scoring="f1_macro", n_repeats=10, random_state=RANDOM_STATE)
    order = importance.importances_mean.argsort()
    plt.figure(figsize=(8, 6))
    plt.barh([FEATURE_NAMES[i] for i in order], importance.importances_mean[order])
    plt.xlabel("Drop in macro F1 when shuffled")
    plt.title("Feature importance")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "feature_importance.png", dpi=150)
    plt.close()

    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
