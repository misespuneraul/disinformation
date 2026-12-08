"""Shared paths and loaders for the research scripts.

Every claims/merge script used to start with the same three things: a
hard-coded FEP path to App/scripts so it could import analyze_claims, a
relative "colC_all.json", and the same deictic / invented-number filter over a
claims file. They live here now, so the scripts run from any directory, locally
or on FEP.

    import common                      # from research/<area>/<script>.py:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")   # transformers must not import TensorFlow

ROOT = Path(__file__).resolve().parents[1]
APP_SCRIPTS = ROOT / "App" / "scripts"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

TRANSCRIPTS = DATA / "benchmark_transcripts.json"           # the 94 Whisper transcripts
CLAIM_MATRIX = RESULTS / "claims" / "claim_matrix.jsonl"     # every model x prompt cell
MERGE_LABELS = RESULTS / "merge" / "merge_labels.csv"
MERGE_VERDICTS = RESULTS / "merge" / "merge_verdicts.json"
REAL_RUN = RESULTS / "runs" / "dronagalati200" / "claims.json"

# The cell every merge experiment on the benchmark corpus was run on.
DEFAULT_CELL = "gemma-4-12B-it:factual"

if str(APP_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(APP_SCRIPTS))


def load_transcripts(path=TRANSCRIPTS):
    return json.load(open(path, encoding="utf-8"))


def load_cell(spec, matrix=CLAIM_MATRIX):
    """Rows of one benchmark cell.

    `spec` is either "model:prompt" (model as the HF id's last part, e.g.
    "gemma-4-12B-it:factual"), read from claim_matrix.jsonl, or a path to a
    JSON list of rows in the same format (what the scripts took before the
    matrix was merged into one file).
    """
    if Path(spec).suffix == ".json" and Path(spec).exists():
        return json.load(open(spec, encoding="utf-8"))
    model, _, prompt = spec.rpartition(":")
    if not model:
        raise SystemExit(f"cell must be MODEL:PROMPT or a .json path, got {spec!r}")
    rows = []
    with open(matrix, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["model"].split("/")[-1] == model and r["prompt"] == prompt:
                rows.append(r)
    if not rows:
        raise SystemExit(f"no rows for {spec!r} in {matrix}")
    return rows


def list_cells(matrix=CLAIM_MATRIX):
    """All (model, prompt) pairs in the matrix, in file order."""
    seen = {}
    with open(matrix, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            seen.setdefault((r["model"].split("/")[-1], r["prompt"]), None)
    return list(seen)


def filtered_claims(rows, transcripts=None):
    """(row, claim) for every claim that survives the pipeline's deterministic
    filters: no deictic subject ("El ...") and no figure absent from the
    transcript. This is what analyze_claims does before merging."""
    from analyze_claims import DEIXIS_RE, has_invented_number
    tr = {t["video_id"]: t["transcript"] for t in (transcripts or load_transcripts())}
    out = []
    for r in rows:
        t = tr.get(r["video_id"], "")
        for c in r["claims"]:
            if not DEIXIS_RE.match(c) and not has_invented_number(c, t):
                out.append((r, c))
    return out


def judge_args(model="google/gemma-4-12B-it"):
    """The argparse.Namespace analyze_claims.load_llm expects for a GPU judge."""
    import argparse
    return argparse.Namespace(backend="gpu", model=model, judge_max_tokens=8,
                              max_new_tokens=600, n_ctx=8192, gguf_file=None,
                              n_threads=0, json_grammar=False, temperature=0.0,
                              repetition_penalty=1.1, no_repeat_ngram_size=0)
