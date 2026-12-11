"""Classical baselines: TF-IDF features + linear models, tuned with stratified 5-fold CV.

Model selection uses only the training split (macro-F1 across CV folds).
The held-out test split is touched once, by the selected model.
"""

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data import RAW_CSV, ROOT, SEED, load_splits

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
        max_df=0.9,
    )


CANDIDATES = {
    "most_frequent (baseline)": (
        Pipeline([("tfidf", tfidf()), ("clf", DummyClassifier(strategy="most_frequent"))]),
        {},
    ),
    "tfidf + complement_nb": (
        Pipeline([("tfidf", tfidf()), ("clf", ComplementNB())]),
        {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__alpha": [0.1, 0.3, 1.0]},
    ),
    "tfidf + logistic_regression": (
        Pipeline(
            [
                ("tfidf", tfidf()),
                ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
            ]
        ),
        {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__C": [1, 10, 30]},
    ),
    "tfidf + linear_svm": (
        Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(class_weight="balanced"))]),
        {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__C": [0.1, 0.5, 1.0]},
    ),
}


def score(y_true, y_pred) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted"), 4),
    }


def raw_labels_demo() -> dict:
    """Naive setup: raw rows, raw labels, random split. Duplicated texts carry conflicting labels."""
    raw = pd.read_csv(RAW_CSV, index_col=0).dropna(subset=["transcription"])
    raw["medical_specialty"] = raw["medical_specialty"].str.strip()
    top = raw["medical_specialty"].value_counts().index[:14]
    raw = raw[raw["medical_specialty"].isin(top)]
    X_tr, X_te, y_tr, y_te = train_test_split(
        raw["transcription"], raw["medical_specialty"], test_size=0.2,
        stratify=raw["medical_specialty"], random_state=SEED,
    )
    overlap = len(set(X_te) & set(X_tr)) / len(set(X_te))
    model = Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(class_weight="balanced"))])
    model.fit(X_tr, y_tr)
    return {"test_texts_also_in_train": round(overlap, 3), **score(y_te, model.predict(X_te))}


def main() -> None:
    train, test = load_splits()
    X_tr, y_tr = train["transcription"], train["label"]
    X_te, y_te = test["transcription"], test["label"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    summary = {}
    best_name, best_cv, best_model = None, -1.0, None
    for name, (pipe, grid) in CANDIDATES.items():
        t0 = time.time()
        search = GridSearchCV(pipe, grid or {}, scoring="f1_macro", cv=cv, n_jobs=-1)
        search.fit(X_tr, y_tr)
        cv_f1 = search.best_score_
        y_pred = search.predict(X_te)
        summary[name] = {
            "cv_macro_f1": round(cv_f1, 4),
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "test": score(y_te, y_pred),
            "fit_seconds": round(time.time() - t0, 1),
        }
        print(f"{name:32s} cv_macro_f1={cv_f1:.3f}  test={summary[name]['test']}")
        if cv_f1 > best_cv:
            best_name, best_cv, best_model = name, cv_f1, search.best_estimator_

    # Final model: chosen on CV, reported on test.
    y_pred = best_model.predict(X_te)
    print(f"\nSelected by CV: {best_name}")
    report = classification_report(y_te, y_pred, digits=3)
    print(report)
    (RESULTS / "sklearn_classification_report.txt").write_text(report)

    pd.DataFrame({"note_id": test["note_id"], "label": y_te, "pred": y_pred}).to_csv(
        RESULTS / "predictions_sklearn.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_te, y_pred, ax=ax, xticks_rotation=60, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Confusion matrix: {best_name} (test set, n={len(y_te)})")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix_sklearn.png", dpi=130)

    # Top weighted terms per class (interpretability check).
    clf, vec = best_model.named_steps["clf"], best_model.named_steps["tfidf"]
    if hasattr(clf, "coef_"):
        vocab = vec.get_feature_names_out()
        top_terms = {
            label: [vocab[i] for i in clf.coef_[k].argsort()[::-1][:8]]
            for k, label in enumerate(clf.classes_)
        }
        summary["_top_terms"] = top_terms

    print("\nRaw-labels demo (duplicated rows, conflicting labels, random split):")
    summary["_raw_labels_demo"] = raw_labels_demo()
    print(summary["_raw_labels_demo"])

    summary["_selected"] = best_name
    (RESULTS / "metrics_sklearn.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
