"""Zero-shot specialty classification with Claude on the same held-out test set.

No training examples are shown to the model: it gets the list of allowed specialties
and the full note, and must answer with exactly one label (enforced with a JSON schema
enum via structured outputs). Predictions are cached to JSONL so reruns are free and
interrupted runs resume where they stopped.

Usage:
    uv run python src/llm_zero_shot.py            # full test set
    uv run python src/llm_zero_shot.py --limit 20 # quick smoke test
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report, f1_score

from data import ROOT, load_splits

MODEL = "claude-opus-5-5"
RESULTS = ROOT / "results"
CACHE = RESULTS / "predictions_llm.jsonl"

SYSTEM = """You are a clinical documentation specialist. You will read one medical \
transcription and decide which medical specialty it belongs to.

Pick exactly one specialty from the allowed list. Guidance:
- Choose the specialty whose physicians would author or own this note.
- "Surgery" means general surgery: use it only when no more specific surgical \
specialty (orthopedic, urology, ENT, OB/GYN, ophthalmology, etc.) fits.
- "General Medicine" means primary-care or internal-medicine notes that are not \
centered on one organ system.
- Imaging reports belong to the organ-system specialty they concern."""


def build_request(labels: list[str], text: str) -> dict:
    return dict(
        model=MODEL,
        max_tokens=4096,
        system=SYSTEM,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={
            "effort": "low",
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"specialty": {"type": "string", "enum": labels}},
                    "required": ["specialty"],
                    "additionalProperties": False,
                },
            },
        },
        messages=[
            {
                "role": "user",
                "content": "Allowed specialties:\n- "
                + "\n- ".join(labels)
                + f"\n\nTranscription:\n<note>\n{text}\n</note>",
            }
        ],
    )


def classify(client: anthropic.Anthropic, labels: list[str], note_id: int, text: str) -> dict:
    resp = client.beta.messages.create(**build_request(labels, text))
    if resp.stop_reason == "refusal":
        pred = None
    else:
        body = next(b.text for b in resp.content if b.type == "text")
        pred = json.loads(body)["specialty"]
    return {
        "note_id": note_id,
        "pred": pred,
        "stop_reason": resp.stop_reason,
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    client = anthropic.Anthropic()

    train, test = load_splits()
    labels = sorted(train["label"].unique())
    if args.limit:
        test = test.head(args.limit)

    done = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            rec = json.loads(line)
            done[rec["note_id"]] = rec
    todo = test[~test["note_id"].isin(done)]
    print(f"{len(done)} cached, {len(todo)} to classify with {MODEL}")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, CACHE.open("a") as out:
        futures = {
            pool.submit(classify, client, labels, r.note_id, r.transcription): r.note_id
            for r in todo.itertuples()
        }
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                rec = fut.result()
            except anthropic.APIError as e:
                print(f"note {futures[fut]} failed: {e}")
                continue
            done[rec["note_id"]] = rec
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}")
    elapsed = time.time() - t0

    test = test[test["note_id"].isin(done)].copy()
    test["pred"] = test["note_id"].map(lambda n: done[n]["pred"] or "REFUSED")
    y, p = test["label"], test["pred"]

    in_tok = sum(done[n]["input_tokens"] for n in test["note_id"])
    out_tok = sum(done[n]["output_tokens"] for n in test["note_id"])
    cost = in_tok / 1e6 * 4.00 + out_tok / 1e6 * 20.00  # Opus 5.5 list price, $/MTok

    metrics = {
        "model": MODEL,
        "n": len(test),
        "accuracy": round(accuracy_score(y, p), 4),
        "macro_f1": round(f1_score(y, p, average="macro", labels=labels), 4),
        "weighted_f1": round(f1_score(y, p, average="weighted", labels=labels), 4),
        "refusals": int((p == "REFUSED").sum()),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "est_cost_usd": round(cost, 2),
        "wall_seconds_this_run": round(elapsed, 1),
    }
    print(json.dumps(metrics, indent=2))
    report = classification_report(y, p, labels=labels, digits=3, zero_division=0)
    print(report)

    if not args.limit:
        (RESULTS / "metrics_llm.json").write_text(json.dumps(metrics, indent=2))
        (RESULTS / "llm_classification_report.txt").write_text(report)
        test[["note_id", "label", "pred"]].to_csv(RESULTS / "predictions_llm.csv", index=False)


if __name__ == "__main__":
    main()
