# Clinical NLP: Predicting Medical Specialty from Transcription Notes

![Clinical Note → Medical Specialty](results/thumbnail.png)

Classify a free-text medical transcription into the specialty it belongs to
(Cardiology, Orthopedics, Urology, ...). The project compares classical machine learning
(TF-IDF + linear models in scikit-learn) with a zero-shot large language model
(Qwen2.5-3B running locally through Ollama) on the same held-out test notes.

**▶ Live demo: [kazim-clinical-nlp.streamlit.app](https://kazim-clinical-nlp.streamlit.app)**

**Dataset:** [MTSamples](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions)
(4,999 de-identified sample transcriptions, CC0 public domain).

## Demo

An interactive Streamlit app: pick a held-out test note or paste your own, and see the
predicted specialty, the SVM's top 5 scores, the words that drove the prediction
(highlighted in the note), and the zero-shot LLM's answer for comparison.

Try it online at **[kazim-clinical-nlp.streamlit.app](https://kazim-clinical-nlp.streamlit.app)**
(free hosting, so it may need a minute to wake up), or run it locally:

```bash
uv run streamlit run src/app.py
```

![Demo app](results/demo_screenshot.png)

## Results (held-out test set, n = 347, 14 specialties)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Notes |
|---|---|---|---|---|
| Majority class (baseline) | 0.193 | 0.023 | 0.063 | always predicts "Cardiovascular / Pulmonary" |
| TF-IDF + Complement Naive Bayes | 0.804 | 0.781 | 0.808 | |
| TF-IDF + Logistic Regression | 0.844 | 0.839 | 0.849 | `class_weight="balanced"` |
| **TF-IDF + Linear SVM** (selected) | **0.859** | **0.857** | **0.861** | best 5-fold CV macro-F1 (0.854) |

The final model was **chosen on 5-fold cross-validation macro-F1 using only the training
split**. The test set was scored once. All models in the table are shown for transparency.

![Confusion matrix](results/confusion_matrix_sklearn.png)

## Classical ML vs. a zero-shot LLM (same 179 test notes)

| Model | Training data | Accuracy | Macro-F1 | Weighted-F1 | Speed (laptop CPU) |
|---|---|---|---|---|---|
| **TF-IDF + Linear SVM** | 1,387 labeled notes | **0.849** | **0.839** | **0.850** | < 1 ms / note |
| Qwen2.5-3B, zero-shot (Ollama, local) | none | 0.637 | 0.561 | 0.643 | ~47 s / note (median) |

Running a 3B-parameter model on a laptop CPU (Intel i7-1355U, no GPU) took ~47 seconds per
note, so the run was stopped after **179 of the 347 test notes**. Both models are scored on
exactly those 179 notes. The subset covers all 14 specialties, and the SVM scores
0.839 macro-F1 on it versus 0.857 on the full test set, so the subset is similar in
difficulty (see `results/comparison_qwen2-5-3b.json` for class counts). The subset isn't a random
sample: notes were processed in the split file's order, which is alphabetical by note text.

**Takeaways**

- **The supervised SVM beats the zero-shot LLM by 28 macro-F1 points.** The SVM was right
  and the LLM wrong on 50 notes, the reverse on only 12. With ~1,400 labeled examples,
  a linear model trained on domain vocabulary beats a small general-purpose model that
  has never seen these labels.
- **Many of the LLM's errors are between neighboring specialties.** Its top confusions are
  OB/GYN → Gastroenterology (9, abdominal and pelvic procedures), ENT → Ophthalmology
  (6, head and face), and Cardiovascular → Pain Management (6). It gets 0 F1 on Surgery
  and Pain Management, two classes whose boundaries in this dataset are set by convention
  rather than anatomy. The SVM learns those conventions from labeled data. The LLM only
  sees the label names and a short definition for a couple of them.
- **Zero-shot still has a place.** 64% accuracy across 14 classes with no labeled data,
  and structured output (a JSON-schema `enum`) produced a valid label on 179/179 notes.
  That's a useful starting point for labeling a new dataset or bootstrapping a classifier.
- **Local inference keeps data on the machine**, which matters for clinical text (PHI),
  but it's slow on a CPU. A larger hosted model (the script also supports Claude via
  `--backend claude`) would likely close much of the gap at a per-token cost.

![LLM confusion matrix](results/confusion_matrix_llm_qwen2-5-3b.png)

## The most important step: fixing the labels

The raw CSV looks like 5,000 labeled notes across 40 classes. It isn't:

- **Only 2,357 of the 4,966 non-empty notes are unique.** 2,148 texts appear under two or more
  labels. A typical note is listed once as "Surgery" and again as "Orthopedic".
- **Several "specialties" are document types**, not specialties: *Consult - History and Phy.*,
  *SOAP / Chart / Progress Notes*, *Discharge Summary*, *Letters*, *Office Notes*, and so on.

On the raw rows with a random split, 74% of test texts also appear in the training set,
often with a different label. A TF-IDF + SVM gets only **19% accuracy** there, because the
labels contradict each other: no model can be right about a note that is labeled both
"Surgery" and "Orthopedic".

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

## Trade-offs beyond accuracy

| | TF-IDF + Linear SVM | Local LLM (Ollama) | Hosted LLM (Claude API) |
|---|---|---|---|
| Labeled training data needed | yes | none | none |
| Inference cost | ~free, milliseconds | free, but ~47 s/note on CPU | per-token API cost |
| Interpretability | per-term weights | none here | none here |
| Data leaves the machine | no | no | yes. PHI would need a BAA-covered setup |
| Adapting to a new label set | relabel and retrain | edit the prompt | edit the prompt |

`src/llm_zero_shot.py` restricts output to the 14 allowed labels with a JSON-schema `enum`
(structured outputs), so every answer is a valid class. It gives the model the same
label definitions used to build the dataset (e.g. "Surgery means general surgery only"),
sets Ollama's context window to 8,192 tokens so long notes aren't silently truncated,
and caches each prediction to JSONL so a long run can be stopped and resumed.

## Project structure

```
src/data.py            load, de-duplicate, resolve labels, stratified split
src/train_sklearn.py   TF-IDF + NB / LogReg / SVM with GridSearchCV, evaluation, plots
src/llm_zero_shot.py   zero-shot LLM classifier (local Ollama or Claude API), resumable
src/watch_llm.py       live view of a running LLM job: prediction vs. truth, running accuracy
src/compare.py         SVM vs. LLM on the same notes, LLM confusion matrix
src/app.py             Streamlit demo: prediction, word-level explanation, LLM comparison
results/               metrics JSON, classification reports, confusion matrices, predictions
```

## Reproduce

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python src/data.py            # downloads MTSamples, builds the split
uv run python src/train_sklearn.py   # classical models (a few minutes on a laptop)

# Local LLM comparison: needs Ollama (https://ollama.com)
ollama pull qwen2.5:3b
uv run python src/llm_zero_shot.py --model qwen2.5:3b --limit 20   # smoke test
uv run python src/llm_zero_shot.py --model qwen2.5:3b              # full test set (slow on CPU)
uv run python src/watch_llm.py qwen2.5:3b                          # watch it live, in another terminal
uv run python src/compare.py qwen2.5:3b                            # head-to-head on completed notes

# Optional: Claude instead (needs ANTHROPIC_API_KEY in .env, see .env.example)
uv run python src/llm_zero_shot.py --backend claude --model claude-opus-5-5
```

## Limitations

- MTSamples are sample transcriptions written for training transcriptionists, not real
  EHR notes. Real clinical text is messier (abbreviations, templates, copy-forward).
- The test set is small (347 notes, as few as 8 per class), so per-class F1 for rare
  specialties has wide uncertainty. The LLM comparison covers 179 of those notes, with
  only 2 Surgery notes, so its per-class numbers are rougher still.
- Only one small open model was tested, with one prompt. A larger model, a GPU, or a
  few-shot prompt with labeled examples would likely score higher.
- The label resolution rules are my own judgment calls. A different mapping would change
  the numbers. Notes with two legitimate specialties were dropped rather than modeled
  as multi-label.

## Tech

Python, pandas, scikit-learn (TfidfVectorizer, LinearSVC, LogisticRegression, ComplementNB,
GridSearchCV, StratifiedKFold), matplotlib, Streamlit, Altair, Ollama (Qwen2.5-3B,
structured outputs), Anthropic Python SDK.
