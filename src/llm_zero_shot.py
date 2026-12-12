"""Zero-shot specialty classification with an LLM on the same held-out test set.

No training examples are shown to the model: it gets the list of allowed specialties
and the full note, and must answer with exactly one label. Output is constrained to
that label set with a JSON schema enum (structured outputs), so every answer is a
valid class. Predictions are cached to JSONL, so interrupted runs resume.

Two backends:
  ollama  a local open-weights model, free, runs on your own machine (default)
  claude  Anthropic API, needs ANTHROPIC_API_KEY in .env

Usage:
    uv run python src/llm_zero_shot.py --model qwen2.5:3b --limit 20   # smoke test
    uv run python src/llm_zero_shot.py --model qwen2.5:3b              # full test set
    uv run python src/llm_zero_shot.py --backend claude --model claude-opus-5-5
"""

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from sklearn.metrics import accuracy_score, classification_report, f1_score

from data import ROOT, load_splits

RESULTS = ROOT / "results"
OLLAMA_URL = "http://localhost:11434/api/chat"

SYSTEM = """You are a clinical documentation specialist. You will read one medical \
transcription and decide which medical specialty it belongs to.

Pick exactly one specialty from the allowed list. Guidance:
- Choose the specialty whose physicians would author or own this note.
- "Surgery" means general surgery: use it only when no more specific surgical \
specialty (orthopedic, urology, ENT, OB/GYN, ophthalmology, etc.) fits.
- "General Medicine" means primary-care or internal-medicine notes that are not \
centered on one organ system.
- Imaging reports belong to the organ-system specialty they concern."""


def schema(labels: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {"specialty": {"type": "string", "enum": labels}},
        "required": ["specialty"],
        "additionalProperties": False,
    }


def user_prompt(labels: list[str], text: str) -> str:
    return (
        "Allowed specialties:\n- "
        + "\n- ".join(labels)
        + f"\n\nTranscription:\n<note>\n{text}\n</note>\n\n"
        + 'Answer as JSON: {"specialty": "<one allowed specialty>"}'
    )


def classify_ollama(model: str, labels: list[str], text: str) -> dict:
    body = {
        "model": model,
        "stream": False,
        "format": schema(labels),
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt(labels, text)},
        ],
        # num_ctx: Ollama's default context is small and it silently truncates
        # long prompts. The longest note is ~4k tokens, so give it room.
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read())
    pred = json.loads(resp["message"]["content"]).get("specialty")
    return {
        "pred": pred if pred in labels else None,
        "input_tokens": resp.get("prompt_eval_count", 0),
        "output_tokens": resp.get("eval_count", 0),
    }


def classify_claude(client, model: str, labels: list[str], text: str) -> dict:
    resp = client.beta.messages.create(
        model=model,
        max_tokens=4096,
        system=SYSTEM,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={
            "effort": "low",
            "format": {"type": "json_schema", "schema": schema(labels)},
        },
        messages=[{"role": "user", "content": user_prompt(labels, text)}],
    )
    pred = None
    if resp.stop_reason != "refusal":
        body = next(b.text for b in resp.content if b.type == "text")
        pred = json.loads(body)["specialty"]
    return {
        "pred": pred,
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["ollama", "claude"], default="ollama")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    if args.backend == "claude":
        import anthropic
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        client = anthropic.Anthropic()
        classify = lambda text: classify_claude(client, args.model, labels, text)  # noqa: E731
        workers = args.workers or 8
    else:
        classify = lambda text: classify_ollama(args.model, labels, text)  # noqa: E731
        workers = args.workers or 1  # CPU inference: parallel requests just queue

    slug = re.sub(r"[^a-z0-9]+", "-", args.model.lower()).strip("-")
    cache = RESULTS / f"predictions_llm_{slug}.jsonl"

    train, test = load_splits()
    labels = sorted(train["label"].unique())
    if args.limit:
        test = test.head(args.limit)

    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            rec = json.loads(line)
            done[rec["note_id"]] = rec
    todo = test[~test["note_id"].isin(done)]
    print(f"{args.backend}:{args.model}  {len(done)} cached, {len(todo)} to classify")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool, cache.open("a") as out:
        futures = {pool.submit(classify, r.transcription): r.note_id for r in todo.itertuples()}
        for i, fut in enumerate(as_completed(futures), 1):
            note_id = futures[fut]
            try:
                rec = {"note_id": note_id, **fut.result()}
            except Exception as e:  # one bad note shouldn't kill a long run
                print(f"note {note_id} failed: {type(e).__name__}: {e}")
                continue
            rec["seconds"] = round(time.time() - t0, 1)
            done[note_id] = rec
            out.write(json.dumps(rec) + "\n")
            out.flush()
            if i % 10 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(f"  {i}/{len(todo)}  {rate:.1f}s/note  eta {rate * (len(todo) - i) / 60:.0f} min")
    elapsed = time.time() - t0

    test = test[test["note_id"].isin(done)].copy()
    test["pred"] = test["note_id"].map(lambda n: done[n]["pred"] or "INVALID")
    y, p = test["label"], test["pred"]

    metrics = {
        "backend": args.backend,
        "model": args.model,
        "n": len(test),
        "accuracy": round(accuracy_score(y, p), 4),
        "macro_f1": round(f1_score(y, p, average="macro", labels=labels, zero_division=0), 4),
        "weighted_f1": round(f1_score(y, p, average="weighted", labels=labels, zero_division=0), 4),
        "invalid_or_refused": int((p == "INVALID").sum()),
        "input_tokens": sum(done[n]["input_tokens"] for n in test["note_id"]),
        "output_tokens": sum(done[n]["output_tokens"] for n in test["note_id"]),
        "wall_seconds_this_run": round(elapsed, 1),
    }
    print(json.dumps(metrics, indent=2))
    report = classification_report(y, p, labels=labels, digits=3, zero_division=0)
    print(report)

    if not args.limit:
        (RESULTS / f"metrics_llm_{slug}.json").write_text(json.dumps(metrics, indent=2))
        (RESULTS / f"llm_{slug}_classification_report.txt").write_text(report)
        test[["note_id", "label", "pred"]].to_csv(RESULTS / f"predictions_llm_{slug}.csv", index=False)


if __name__ == "__main__":
    main()
