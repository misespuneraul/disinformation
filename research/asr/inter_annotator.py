#!/usr/bin/env python3
"""Compare the two human transcriptions (columns E and F) against each other
for the FIRST 10 videos in Date_disinfo.xlsx (sheet "Foaie1", rows 2-11).

Sheet "Foaie1" layout:
    A Nr | B ID video | C Link Tiktok | D Length
    E Transcriere corectată (P)   <- hypothesis
    F Transcriere corectată (R)      <- reference
    G Transcriere corectată (DR) | H class

For each of the 10 videos, and averaged, we compute E vs F:
  - WER  (Word Error Rate)      via jiwer, on the raw text
  - CER  (Character Error Rate) via jiwer, on the raw text
  - Semantic similarity: cosine similarity of BGE-M3 (BAAI/bge-m3) dense
    embeddings of the raw column-E vs raw column-F text.

WER/CER are directional (edit distance from a reference), so we report them
with F (R) as the reference and E (P) as the hypothesis. Semantic
similarity is symmetric, so its direction doesn't matter.

Install first:
    pip install openpyxl jiwer sentence-transformers torch

Usage:
    python inter_annotator.py
    python inter_annotator.py --xlsx Date_disinfo.xlsx --sheet Foaie1 \
        --start_row 2 --end_row 11
"""

import argparse
import os
import statistics

# transformers (pulled in by sentence-transformers) eagerly imports TensorFlow
# if it's available; on this machine TF has a protobuf mismatch. We only need
# the PyTorch path, so tell transformers to ignore TF before it gets imported.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import openpyxl
import jiwer

# Foaie1 column map
NR_COLUMN = 1     # A - Nr
ID_COLUMN = 2     # B - ID video
LINK_COLUMN = 3   # C - Link Tiktok
LENGTH_COLUMN = 4 # D - Length
HYP_COLUMN = 5    # E - Transcriere corectată (P)
REF_COLUMN = 6    # F - Transcriere corectată (R)
CLASS_COLUMN = 8  # H - class

BGE_MODEL_NAME = "BAAI/bge-m3"


def is_invalid_row(reference):
    """Invalid / non-speech clips have a ground truth written fully uppercase."""
    letters = [c for c in str(reference) if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters)


def _clean_int(value):
    """Turn '1.0' / 84.0 into a plain int when it really is a whole number."""
    if value is None:
        return None
    try:
        f = float(value)
        return int(f) if f == int(f) else value
    except (TypeError, ValueError):
        return value


def load_rows(ws, start_row, end_row):
    """Return scored rows as dicts carrying Foaie1 metadata + E/F transcripts."""
    rows = []
    for r in range(start_row, end_row + 1):
        video_id = ws.cell(row=r, column=ID_COLUMN).value
        ref = ws.cell(row=r, column=REF_COLUMN).value
        hyp = ws.cell(row=r, column=HYP_COLUMN).value

        if not video_id:  # blank spacer row
            continue
        # need both transcriptions present to compare them
        if not ref or not str(ref).strip():
            continue
        if not hyp or not str(hyp).strip():
            continue
        if is_invalid_row(ref):  # uppercase marker -> invalid clip
            continue

        rows.append({
            "nr": _clean_int(ws.cell(row=r, column=NR_COLUMN).value),
            "video_id": str(video_id),
            "link": ws.cell(row=r, column=LINK_COLUMN).value,
            "length": _clean_int(ws.cell(row=r, column=LENGTH_COLUMN).value),
            "patrick": str(hyp),   # col E
            "raul": str(ref),      # col F
            "class": ws.cell(row=r, column=CLASS_COLUMN).value,
        })
    return rows


def load_user_lookup(path, id_col=1, user_col=8):
    """Map video id -> user from sample_videos.xlsx (Foaie1 has no user col)."""
    lookup = {}
    try:
        wb = openpyxl.load_workbook(path, data_only=True)
    except FileNotFoundError:
        return lookup
    ws = wb.active
    for r in range(2, ws.max_row + 1):
        vid = ws.cell(row=r, column=id_col).value
        if vid:
            lookup[str(vid)] = ws.cell(row=r, column=user_col).value
    return lookup


def load_bge_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(BGE_MODEL_NAME)


def cosine_similarities(model, references, hypotheses):
    """Return per-pair cosine similarity between hypothesis and reference.

    Embeddings are L2-normalized, so cosine similarity is a plain dot product.
    """
    from sentence_transformers import util

    ref_emb = model.encode(references, normalize_embeddings=True,
                           convert_to_tensor=True, show_progress_bar=False)
    hyp_emb = model.encode(hypotheses, normalize_embeddings=True,
                           convert_to_tensor=True, show_progress_bar=False)
    sims = util.pairwise_cos_sim(hyp_emb, ref_emb)
    return [float(s) for s in sims]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="Date_disinfo.xlsx")
    ap.add_argument("--sheet", default="Foaie1")
    ap.add_argument("--start_row", type=int, default=2)
    ap.add_argument("--end_row", type=int, default=11)  # first 10 videos
    ap.add_argument("--out", default="disinfo_EF_results.xlsx",
                    help="path to write the results workbook")
    ap.add_argument("--users_xlsx", default="sample_videos.xlsx",
                    help="workbook to pull the 'user' column from (by video id)")
    args = ap.parse_args()

    wb = openpyxl.load_workbook(args.xlsx, data_only=True)
    ws = wb[args.sheet]

    rows = load_rows(ws, args.start_row, args.end_row)
    print(f"Comparing columns E (P, hyp) vs F (R, ref) for "
          f"{len(rows)} videos (rows {args.start_row}-{args.end_row}).\n")

    if not rows:
        print("No scorable rows found.")
        return

    users = load_user_lookup(args.users_xlsx)

    print(f"Loading BGE-M3 embedding model ({BGE_MODEL_NAME})... "
          "(first run downloads weights, this can take a while)")
    bge = load_bge_model()

    refs = [row["raul"] for row in rows]     # col F = reference
    hyps = [row["patrick"] for row in rows]  # col E = hypothesis
    sims = cosine_similarities(bge, refs, hyps)

    for row, sim in zip(rows, sims):
        ref_raw = row["raul"].strip()          # col F, raw text
        hyp_raw = row["patrick"].strip() or " "  # col E; jiwer needs non-empty
        row["wer"] = jiwer.wer(ref_raw, hyp_raw)
        row["cer"] = jiwer.cer(ref_raw, hyp_raw)
        row["semantic_similarity"] = sim

    # ---- Per-video breakdown (console) ----
    print(f"\n=== E (P) vs F (R) — per video ===")
    print(f"{'video id':<22}{'WER':>9}{'CER':>9}{'sem sim':>10}")
    for row in rows:
        print(f"{row['video_id']:<22}{row['wer']*100:>8.2f}%"
              f"{row['cer']*100:>8.2f}%{row['semantic_similarity']:>10.4f}")

    # ---- Summary stats ----
    def stats(values):
        return {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }

    summary = {
        "WER": stats([r["wer"] for r in rows]),
        "CER": stats([r["cer"] for r in rows]),
        "semantic_similarity": stats([r["semantic_similarity"] for r in rows]),
    }
    print(f"\n=== Summary over {len(rows)} videos ===")
    print(f"{'metric':<22}{'mean':>9}{'median':>9}{'min':>9}{'max':>9}")
    for name, s in summary.items():
        print(f"{name:<22}{s['mean']:>9.4f}{s['median']:>9.4f}"
              f"{s['min']:>9.4f}{s['max']:>9.4f}")

    # ---- Write results workbook (same layout as transcription_evaluation_results,
    #      minus the empty 'Transcriere corectată (DR)' column) ----
    out_wb = openpyxl.Workbook()

    ws_res = out_wb.active
    ws_res.title = "per_audio_results"
    ws_res.append([
        "Nr", "ID video", "Link Tiktok", "Length",
        "Transcriere corectată (P)", "Transcriere corectată (R)",
        "class", "user", "WER", "CER", "semantic_similarity",
    ])
    for row in rows:
        ws_res.append([
            row["nr"], row["video_id"], row["link"], row["length"],
            row["patrick"], row["raul"], row["class"],
            users.get(row["video_id"]),
            row["wer"], row["cer"], row["semantic_similarity"],
        ])

    ws_sum = out_wb.create_sheet("summary")
    ws_sum.append(["metric", "mean", "median", "min", "max"])
    for name, s in summary.items():
        ws_sum.append([name, s["mean"], s["median"], s["min"], s["max"]])

    out_wb.save(args.out)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
