"""Head-to-head: the selected scikit-learn model vs. a zero-shot LLM on the SAME notes.

The local LLM run was stopped part-way (CPU inference is slow), so both models are
scored on exactly the notes the LLM completed. The SVM's score on the full test set is
reported alongside, to show how representative the subset is.

Usage:  uv run python src/compare.py qwen2.5:3b
"""

import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)

from data import ROOT, SPLIT_CSV

RESULTS = ROOT / "results"
model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:3b"
slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")

splits = pd.read_csv(SPLIT_CSV)
test = splits[splits["split"] == "test"]
labels = sorted(splits["label"].unique())

llm = pd.DataFrame(
    [json.loads(l) for l in (RESULTS / f"predictions_llm_{slug}.jsonl").read_text().splitlines()]
).drop_duplicates("note_id")
svm = pd.read_csv(RESULTS / "predictions_sklearn.csv")

df = svm.merge(llm[["note_id", "pred"]], on="note_id", suffixes=("_svm", "_llm"))
df["pred_llm"] = df["pred_llm"].fillna("INVALID")


def scores(y, p):
    return {
        "accuracy": round(accuracy_score(y, p), 4),
        "macro_f1": round(f1_score(y, p, average="macro", labels=labels, zero_division=0), 4),
        "weighted_f1": round(f1_score(y, p, average="weighted", labels=labels, zero_division=0), 4),
    }


out = {
    "llm_model": model,
    "n_subset": len(df),
    "n_full_test": len(test),
    "classes_in_subset": int(df["label"].nunique()),
    "svm_full_test": scores(svm["label"], svm["pred"]),
    "svm_subset": scores(df["label"], df["pred_svm"]),
    "llm_subset": scores(df["label"], df["pred_llm"]),
    "llm_invalid": int((df["pred_llm"] == "INVALID").sum()),
    "llm_mean_input_tokens": round(llm["input_tokens"].mean()),
    "llm_seconds_per_note_median": round(llm["seconds"].diff().median(), 1),
    "subset_class_counts": df["label"].value_counts().to_dict(),
    "full_test_class_counts": test["label"].value_counts().to_dict(),
}
print(json.dumps({k: v for k, v in out.items() if "counts" not in k}, indent=2))
print(pd.DataFrame({"subset": out["subset_class_counts"], "full_test": out["full_test_class_counts"]}).fillna(0).astype(int).to_string())

report = classification_report(df["label"], df["pred_llm"], labels=labels, digits=3, zero_division=0)
print(report)
(RESULTS / f"llm_{slug}_classification_report.txt").write_text(report)
(RESULTS / f"comparison_{slug}.json").write_text(json.dumps(out, indent=2))
df.to_csv(RESULTS / f"comparison_{slug}_predictions.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 10))
ConfusionMatrixDisplay.from_predictions(
    df["label"], df["pred_llm"], labels=labels, ax=ax, xticks_rotation=60, cmap="Oranges", colorbar=False
)
ax.set_title(f"Confusion matrix: {model} zero-shot (n={len(df)} test notes)")
fig.tight_layout()
fig.savefig(RESULTS / f"confusion_matrix_llm_{slug}.png", dpi=130)
