"""Live view of a running llm_zero_shot.py job: each prediction vs. the true label.

Usage:  uv run python src/watch_llm.py qwen2.5:3b     (Ctrl+C to stop watching)
"""

import json
import re
import sys
import time

import pandas as pd

from data import ROOT, SPLIT_CSV

model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:3b"
slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
path = ROOT / "results" / f"predictions_llm_{slug}.jsonl"

splits = pd.read_csv(SPLIT_CSV)
truth = dict(zip(splits["note_id"], splits["label"]))
total = int((splits["split"] == "test").sum())

seen, correct, last_t = 0, 0, None
print(f"Watching {path.name}  (Ctrl+C to stop)\n")
with path.open() as f:
    while True:
        line = f.readline()
        if not line:
            time.sleep(1)
            continue
        rec = json.loads(line)
        seen += 1
        ok = rec["pred"] == truth[rec["note_id"]]
        correct += ok
        pace = f"{rec['seconds'] - last_t:5.0f}s" if last_t is not None and rec["seconds"] > last_t else "     "
        last_t = rec["seconds"]
        mark = "OK  " if ok else "MISS"
        print(
            f"[{seen:3d}/{total}] {mark} {pace}  true: {truth[rec['note_id']]:<27} "
            f"pred: {str(rec['pred']):<27} running acc: {correct / seen:.1%}"
        )
