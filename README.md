# Clinical NLP: Predicting Medical Specialty from Transcription Notes

Classify a free-text medical transcription into the specialty it belongs to
(Cardiology, Orthopedics, Urology, ...). The project compares classical machine learning
(TF-IDF + linear models in scikit-learn) with a zero-shot large language model (Claude)
on the same held-out test set.

**Dataset:** [MTSamples](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions)
(4,999 de-identified sample transcriptions, CC0 public domain).

## Results (held-out test set, n = 347, 14 specialties)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Notes |
|---|---|---|---|---|
| Majority class (baseline) | 0.193 | 0.023 | 0.063 | always predicts "Cardiovascular / Pulmonary" |
| TF-IDF + Complement Naive Bayes | 0.804 | 0.781 | 0.808 | |
| TF-IDF + Logistic Regression | 0.844 | 0.839 | 0.849 | `class_weight="balanced"` |
| **TF-IDF + Linear SVM** (selected) | **0.859** | **0.857** | **0.861** | best 5-fold CV macro-F1 (0.854) |
| Claude Opus 5.5, zero-shot | _pending_ | _pending_ | _pending_ | no training data; run `src/llm_zero_shot.py` |

The final model was **chosen on 5-fold cross-validation macro-F1 using only the training
split**. The test set was scored once. All models in the table are shown for transparency.

![Confusion matrix](results/confusion_matrix_sklearn.png)

## The most important step: fixing the labels

The raw CSV looks like 5,000 labeled notes across 40 classes. It isn't:

- **Only 2,357 of the 4,966 non-empty notes are unique.** 2,148 texts appear under two or more
  labels. A typical note is listed once as "Surgery" and again as "Orthopedic".
- **Several "specialties" are document types**, not specialties: *Consult - History and Phy.*,
  *SOAP / Chart / Progress Notes*, *Discharge Summary*, *Letters*, *Office Notes*, and so on.

On the raw rows with a random split, 74% of test texts also appear in the training set,
often with a different label. A TF-IDF + SVM gets only **19% accuracy** there, because the
labels contradict each other. That ceiling is why many public notebooks on this dataset
report low scores.

`src/data.py` resolves each **unique** text to one label before splitting:

1. Drop document-type labels.
2. If exactly one specific specialty remains, use it.
3. Otherwise fall back to a broad label (Surgery, General Medicine, Radiology) only if it is the sole remaining label.
4. Drop notes that are still ambiguous (e.g. Neurology + Neurosurgery) and classes with fewer than 40 notes.

This leaves 1,734 unique notes in 14 specialties. A stratified 80/20 split is cached to
`data/splits.csv`, so every model sees exactly the same test notes.

## Why macro-F1

The classes are imbalanced (335 Cardiovascular notes vs. 40 Psychiatry notes). Accuracy and
weighted-F1 are dominated by the big classes. **Macro-F1 averages F1 equally across
specialties, so a model can't score well by ignoring the rare ones.** It is the metric used
for model selection. Class imbalance is also handled with `class_weight="balanced"` for
the linear models and a stratified split and CV.

## Error analysis

- **General Medicine is the weakest real class (F1 0.63).** It absorbs notes from
  Gastroenterology (9 of 37), OB/GYN, Nephrology and Cardiology. Its top TF-IDF terms are
  generic ("negative", "emergency", "nausea", "tenderness"). That makes sense clinically:
  a primary-care note about abdominal pain reads a lot like a GI consult.
- **Surgery (F1 0.50)** is defined as "general surgery with no more specific specialty", so it
  is a residual class by construction and gets confused with Orthopedic.
- **Highly distinctive vocabularies are near-perfect:** ENT (1.00), Ophthalmology (0.97),
  Neurology (0.96) and Orthopedic (0.96). Their top terms are exactly what a clinician would
  expect ("tonsil", "eardrum"; "intraocular", "cataract"; "fracture", "tendon").

The top weighted terms for every class are saved in `results/metrics_sklearn.json`.

## Classical ML vs. LLM

| | TF-IDF + Linear SVM | Claude zero-shot |
|---|---|---|
| Labeled training data needed | yes (1,387 notes) | none |
| Inference cost | ~free, milliseconds on a CPU | per-token API cost |
| Interpretability | per-term weights | free-text reasoning, not inspectable here |
| Data leaves your machine | no | yes. A real deployment with PHI would need a BAA-covered setup |
| Adapting to a new label set | retrain | edit the prompt |

The LLM script restricts output to the 14 allowed labels with a JSON-schema `enum`
(structured outputs), so every answer is a valid class. It gives the model the same
label definitions used to build the dataset (e.g. "Surgery means general surgery only"),
caches predictions to `results/predictions_llm.jsonl`, and reports token usage and
estimated cost.

## Project structure

```
src/data.py            load, de-duplicate, resolve labels, stratified split
src/train_sklearn.py   TF-IDF + NB / LogReg / SVM with GridSearchCV, evaluation, plots
src/llm_zero_shot.py   Claude zero-shot classifier on the same test split
results/               metrics JSON, classification reports, confusion matrix, predictions
```

## Reproduce

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python src/data.py            # downloads MTSamples, builds the split
uv run python src/train_sklearn.py   # classical models (~1 min on a laptop)

# LLM comparison: needs Anthropic API access
cp .env.example .env                 # then add your ANTHROPIC_API_KEY
uv run python src/llm_zero_shot.py --limit 20   # smoke test
uv run python src/llm_zero_shot.py              # full test set
```

## Limitations

- MTSamples are sample transcriptions written for training transcriptionists, not real
  EHR notes. Real clinical text is messier (abbreviations, templates, copy-forward).
- The test set is small (347 notes, as few as 8 per class), so per-class F1 for rare
  specialties has wide uncertainty.
- The label resolution rules are my own judgment calls. A different mapping would change
  the numbers. Notes with two legitimate specialties were dropped rather than modeled
  as multi-label.

## Tech

Python, pandas, scikit-learn (TfidfVectorizer, LinearSVC, LogisticRegression, ComplementNB,
GridSearchCV, StratifiedKFold), matplotlib, Anthropic Python SDK.
