"""Interactive demo: paste or pick a clinical note, see the predicted specialty and why.

Run:  uv run streamlit run src/app.py
"""

import ast
import html
import json
import re
import urllib.request

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data import ROOT, load_splits
from train_sklearn import tfidf

RESULTS = ROOT / "results"
LLM_MODEL = "qwen2.5:3b"
LLM_SLUG = "qwen2-5-3b"

st.set_page_config(page_title="Clinical Specialty Classifier", page_icon="🩺", layout="wide")


# ---------- model & data (cached across reruns) ----------

@st.cache_resource(show_spinner="Training the SVM on the training split...")
def load_model():
    """Refit the CV-selected configuration on the training split only.

    Test notes in the dropdown are therefore unseen by the model, exactly as in the
    reported evaluation. Fitting takes a couple of seconds, so no pickled model is
    shipped in the repo.
    """
    metrics = json.loads((RESULTS / "metrics_sklearn.json").read_text())
    params = metrics["tfidf + linear_svm"]["best_params"]
    vec = tfidf().set_params(ngram_range=ast.literal_eval(params["tfidf__ngram_range"]))
    clf = LinearSVC(class_weight="balanced", C=float(params["clf__C"]))
    train, test = load_splits()
    pipe = Pipeline([("tfidf", vec), ("clf", clf)]).fit(train["transcription"], train["label"])
    return pipe, test.reset_index(drop=True)


@st.cache_data
def cached_llm_predictions() -> dict:
    path = RESULTS / f"predictions_llm_{LLM_SLUG}.jsonl"
    if not path.exists():
        return {}
    recs = [json.loads(l) for l in path.read_text().splitlines()]
    return {r["note_id"]: r["pred"] for r in recs}


def ollama_up() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/version", timeout=1)
        return True
    except OSError:
        return False


def explain(pipe: Pipeline, text: str):
    """Return per-class scores and the words that pushed toward the predicted class."""
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([text])
    scores = clf.decision_function(x)[0]
    order = np.argsort(scores)[::-1]
    k = order[0]
    vocab = vec.get_feature_names_out()
    idx = x.nonzero()[1]
    contrib = x[0, idx].toarray()[0] * clf.coef_[k, idx]
    words = (
        pd.DataFrame({"word": vocab[idx], "contribution": contrib})
        .query("contribution > 0")
        .sort_values("contribution", ascending=False)
        .head(10)
    )
    ranked = pd.DataFrame({"specialty": clf.classes_[order], "score": scores[order]})
    return ranked, words


def highlight(text: str, words: list[str]) -> str:
    # MTSamples encodes line breaks as "., " / ":, " -- restore them for readability.
    text = re.sub(r"([.:]),\s*", r"\1\n", text)
    safe = html.escape(text)
    if words:
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)
        safe = pattern.sub(
            r'<mark style="background:#ffe08a;padding:0 2px;border-radius:3px">\1</mark>', safe
        )
    return safe.replace("\n", "<br>")


# ---------- UI ----------

pipe, test = load_model()
labels = list(pipe.named_steps["clf"].classes_)
llm_cache = cached_llm_predictions()

st.title("🩺 Clinical Note → Medical Specialty")
st.caption(
    "TF-IDF + Linear SVM trained on 1,387 de-duplicated MTSamples notes (14 specialties). "
    "Test notes below were never seen during training. "
    "[Code & write-up on GitHub](https://github.com/kazimrizvi1999/clinical-nlp-specialty)"
)

tab_demo, tab_results = st.tabs(["Try it", "Results"])

with tab_demo:
    mode = st.radio("Input", ["Pick a held-out test note", "Paste your own note"], horizontal=True)

    true_label, note_id = None, None
    if mode == "Pick a held-out test note":
        # Default to a note where the SVM is right and the LLM is wrong, so the
        # comparison is visible on first load.
        options = test.index.tolist()
        svm_preds = dict(pd.read_csv(RESULTS / "predictions_sklearn.csv")[["note_id", "pred"]].values)
        default = next(
            (
                i
                for i in options
                if (n := test.at[i, "note_id"]) in llm_cache
                and svm_preds.get(n) == test.at[i, "label"] != llm_cache[n]
            ),
            0,
        )
        choice = st.selectbox(
            "Test note",
            options,
            index=default,
            format_func=lambda i: f"#{test.at[i, 'note_id']} · {test.at[i, 'label']} · "
            f"{str(test.at[i, 'description']).strip()[:70]}",
        )
        text = test.at[choice, "transcription"]
        true_label, note_id = test.at[choice, "label"], int(test.at[choice, "note_id"])
    else:
        text = st.text_area(
            "Clinical note",
            height=200,
            value=(
                "HISTORY OF PRESENT ILLNESS: The patient is a 54-year-old male who fell off a "
                "ladder and landed on his outstretched right hand. He has pain and swelling over "
                "the wrist. X-rays show a displaced distal radius fracture. PLAN: Closed reduction "
                "and splinting today, follow up in orthopedic clinic in one week for repeat films."
            ),
        )

    if not text.strip():
        st.info("Paste a note to classify it.")
        st.stop()

    ranked, words = explain(pipe, text)
    pred = ranked.iloc[0]["specialty"]

    left, right = st.columns([3, 2], gap="large")

    with right:
        st.subheader("SVM prediction")
        st.markdown(f"### {pred}")
        if true_label is not None:
            if pred == true_label:
                st.success(f"Correct ✓ (true label: {true_label})")
            else:
                st.error(f"Wrong ✗ (true label: {true_label})")

        st.markdown("**Top 5 specialties by SVM score** (higher = more likely)")
        top5 = ranked.head(5).assign(predicted=lambda d: d["specialty"] == pred)
        chart = (
            alt.Chart(top5)
            .mark_bar()
            .encode(
                x=alt.X("score:Q", title="SVM score"),
                y=alt.Y("specialty:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
                color=alt.condition("datum.predicted", alt.value("#2563eb"), alt.value("#cbd5e1")),
                tooltip=["specialty", alt.Tooltip("score:Q", format=".2f")],
            )
            .properties(height=200)
        )
        st.altair_chart(chart, width="stretch")

        st.markdown(f"**Words pushing toward _{pred}_**")
        if words.empty:
            st.write("No strong indicator words found.")
        else:
            st.dataframe(
                words.assign(contribution=words["contribution"].round(3)),
                hide_index=True,
                width="stretch",
            )

        st.divider()
        st.subheader(f"Zero-shot LLM ({LLM_MODEL})")
        if note_id is not None and note_id in llm_cache:
            llm_pred = llm_cache[note_id]
            mark = "✓" if llm_pred == true_label else "✗"
            st.markdown(f"**{llm_pred}** {mark}  \n_From the saved benchmark run (no training data, label names only)._")
        elif ollama_up():
            if st.button("Ask the local LLM (~30–60 s on CPU)"):
                from llm_zero_shot import classify_ollama

                with st.spinner(f"{LLM_MODEL} is reading the note..."):
                    out = classify_ollama(LLM_MODEL, labels, text)
                st.markdown(f"**{out['pred']}**")
        else:
            st.caption(
                "Live LLM answers need Ollama running on your own machine "
                "(see the README). For held-out test notes, the saved benchmark answer is shown."
            )

    with left:
        st.subheader("Note")
        st.caption("Highlighted words are the ones that pushed the SVM toward its prediction.")
        st.markdown(
            f'<div style="height:560px;overflow-y:auto;padding:12px 14px;border:1px solid #ddd;'
            f'border-radius:8px;line-height:1.55;font-size:0.92rem">'
            f"{highlight(text, words['word'].tolist())}</div>",
            unsafe_allow_html=True,
        )

with tab_results:
    m = json.loads((RESULTS / "metrics_sklearn.json").read_text())
    rows = [
        {"Model": name, "CV macro-F1": v["cv_macro_f1"], **{k.replace("_", " "): s for k, s in v["test"].items()}}
        for name, v in m.items()
        if not name.startswith("_")
    ]
    st.subheader("Held-out test set (n = 347)")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    cmp_path = RESULTS / f"comparison_{LLM_SLUG}.json"
    if cmp_path.exists():
        c = json.loads(cmp_path.read_text())
        st.subheader(f"SVM vs. zero-shot LLM on the same {c['n_subset']} test notes")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Model": "TF-IDF + Linear SVM", **c["svm_subset"]},
                    {"Model": f"{c['llm_model']} zero-shot", **c["llm_subset"]},
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    a, b = st.columns(2)
    a.image(str(RESULTS / "confusion_matrix_sklearn.png"), caption="SVM confusion matrix")
    llm_png = RESULTS / f"confusion_matrix_llm_{LLM_SLUG}.png"
    if llm_png.exists():
        b.image(str(llm_png), caption="LLM confusion matrix")
