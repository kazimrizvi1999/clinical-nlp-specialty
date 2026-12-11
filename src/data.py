"""Load MTSamples and turn it into a clean, leak-free specialty classification dataset.

The raw CSV has ~5,000 rows but only ~2,350 unique transcriptions: most notes are
listed twice, once under a catch-all label ("Surgery", "Consult - History and Phy.")
and once under a real specialty ("Orthopedic"). A random split on raw rows would put
the same text in train and test, inflating every metric. We resolve each unique text
to a single specialty label before splitting.
"""

import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "mtsamples.csv"
SPLIT_CSV = ROOT / "data" / "splits.csv"
RAW_URL = "https://raw.githubusercontent.com/salgadev/medical-nlp/HEAD/data/mtsamples.csv"

# Labels describing the note's format, not the clinical specialty. Dropped as targets.
DOC_TYPE_LABELS = {
    "Consult - History and Phy.",
    "SOAP / Chart / Progress Notes",
    "Discharge Summary",
    "Office Notes",
    "Letters",
    "Emergency Room Reports",
    "IME-QME-Work Comp etc.",
}
# Broad labels, used only when a note has no more specific specialty attached.
# Radiology is here because it is usually an imaging report stacked on an organ
# specialty (e.g. "Cardiovascular / Pulmonary" + "Radiology").
FALLBACK_LABELS = {"Surgery", "General Medicine", "Radiology"}

MIN_NOTES_PER_CLASS = 40
TEST_SIZE = 0.2
SEED = 42


def _resolve(labels: set[str]) -> str | None:
    specific = labels - DOC_TYPE_LABELS - FALLBACK_LABELS
    if len(specific) == 1:
        return specific.pop()
    if len(specific) > 1:
        return None  # genuinely ambiguous, drop
    fallback = labels & FALLBACK_LABELS
    if len(fallback) == 1:
        return fallback.pop()
    return None  # only doc-type labels, or both fallbacks


def download_raw() -> None:
    """Fetch mtsamples.csv (CC0) from a public GitHub mirror of the Kaggle dataset."""
    if RAW_CSV.exists():
        return
    RAW_CSV.parent.mkdir(exist_ok=True)
    print(f"Downloading MTSamples to {RAW_CSV} ...")
    urllib.request.urlretrieve(RAW_URL, RAW_CSV)


def load_clean() -> pd.DataFrame:
    download_raw()
    df = pd.read_csv(RAW_CSV, index_col=0)
    df = df.dropna(subset=["transcription"])
    df["transcription"] = df["transcription"].str.strip()
    df["medical_specialty"] = df["medical_specialty"].str.strip()
    df = df[df["transcription"].str.split().str.len() >= 20]

    grouped = (
        df.groupby("transcription")
        .agg(labels=("medical_specialty", set), description=("description", "first"))
        .reset_index()
    )
    grouped["label"] = grouped["labels"].apply(_resolve)
    grouped = grouped.dropna(subset=["label"])

    counts = grouped["label"].value_counts()
    keep = counts[counts >= MIN_NOTES_PER_CLASS].index
    out = grouped[grouped["label"].isin(keep)][["transcription", "description", "label"]]
    return out.reset_index(drop=True)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split, cached to disk so every model sees the same test set."""
    if SPLIT_CSV.exists():
        df = pd.read_csv(SPLIT_CSV)
    else:
        df = load_clean()
        train_idx, _ = train_test_split(
            df.index, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED
        )
        df["split"] = "test"
        df.loc[train_idx, "split"] = "train"
        df["note_id"] = range(len(df))
        df.to_csv(SPLIT_CSV, index=False)
    return df[df["split"] == "train"].copy(), df[df["split"] == "test"].copy()


if __name__ == "__main__":
    train, test = load_splits()
    print(f"train={len(train)}  test={len(test)}  classes={train['label'].nunique()}")
    print(pd.concat([train, test])["label"].value_counts().to_string())
