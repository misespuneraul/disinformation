#!/usr/bin/env python3
"""Performance analysis of the 3 ASR models (Whisper large-v3 / Parakeet /
ro-fast-conformer) against the corrected ground truth in sample_videos.xlsx.

Metrics (per video, then averaged over each group):
  - WER and CER, computed BOTH on normalized text (lowercased, punctuation
    stripped - like evaluate.py) AND on raw text (like the disinfo scripts).
  - Semantic similarity: cosine similarity of BGE-M3 (BAAI/bge-m3) embeddings
    of the raw hypothesis vs raw ground truth.

Breakdowns:
  - per total
  - per author:  common (rows 2-11), R (14-53), P (56-95),
                 DR (98-124, class "other")
  - per class:   drona / guvern / justitie / other
  - per length:  short (<60s) / medium (60-120s) / long (>120s)

Only rows with all 3 model transcriptions + a valid ground truth are scored;
rows whose ground truth is fully UPPERCASE (invalid/no-speech) are skipped.

Outputs:
  - model_analysis.xlsx  (by_total / by_author / by_class / by_length / per_video)
  - 4 PNG figures: WER, CER, semantic similarity (each across all breakdowns),
    and an overall model comparison.

Install: pip install openpyxl jiwer sentence-transformers torch matplotlib numpy
"""

import os
import re
import string
from collections import OrderedDict

# transformers (via sentence-transformers) eagerly imports TensorFlow if present;
# we only need the torch path.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import numpy as np
import openpyxl
import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

XLSX = "sample_videos.xlsx"
OUT_XLSX = "model_analysis.xlsx"
BGE_MODEL_NAME = "BAAI/bge-m3"

# model key -> (column, display label, colour)  -- fixed categorical order
MODELS = OrderedDict([
    ("whisper",  ("Whisper large-v3",   3, "#2a78d6")),
    ("parakeet", ("Parakeet",           4, "#008300")),
    ("ro",       ("ro-fast-conformer",  5, "#e87ba4")),
])
REF_COLUMN, ID_COLUMN, LEN_COLUMN, CLASS_COLUMN = 6, 1, 2, 7

CLASS_SHORT = {"dronagalati": "drona", "guvernbolojan": "guvern",
               "justitiecapturata": "justitie", "other": "other"}
# for display when a workbook still carries the full class names
LABEL_MAP = {"dronagalati": "drona", "guvernbolojan": "guvern",
             "justitiecapturata": "justitie"}
AUTHOR_ORDER = ["common", "R", "P", "DR"]   # annotator initials
CLASS_ORDER = ["drona", "guvern", "justitie", "other"]
LENGTH_ORDER = ["short", "medium", "long"]

PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}«»„”“’]")


def normalize(text):
    if text is None:
        return ""
    text = str(text).strip().lower().replace("-", " ")
    text = PUNCT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_invalid_row(ref):
    letters = [c for c in str(ref) if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters)


def author_for_row(r):
    if 2 <= r <= 11:
        return "common"
    if 14 <= r <= 53:
        return "R"
    if 56 <= r <= 95:
        return "P"
    if 98 <= r <= 124:
        return "DR"
    return None


def length_bin(sec):
    try:
        s = float(sec)
    except (TypeError, ValueError):
        return None
    if s < 60:
        return "short"
    if s <= 120:
        return "medium"
    return "long"


# ------------------------------------------------------------------ load rows
def load_records():
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Sample"]
    records = []
    for r in range(2, ws.max_row + 1):
        vid = ws.cell(row=r, column=ID_COLUMN).value
        author = author_for_row(r)
        if not vid or author is None:
            continue
        ref = ws.cell(row=r, column=REF_COLUMN).value
        if not ref or not str(ref).strip() or is_invalid_row(ref):
            continue
        hyps = {k: ws.cell(row=r, column=col).value for k, (_, col, _) in MODELS.items()}
        if any(not (h and str(h).strip()) for h in hyps.values()):
            continue  # need all 3 model transcriptions
        cls = CLASS_SHORT.get(ws.cell(row=r, column=CLASS_COLUMN).value,
                              str(ws.cell(row=r, column=CLASS_COLUMN).value))
        records.append({
            "id": str(vid), "author": author, "class": cls,
            "length_sec": ws.cell(row=r, column=LEN_COLUMN).value,
            "length_bin": length_bin(ws.cell(row=r, column=LEN_COLUMN).value),
            "ref": str(ref), "hyps": {k: str(v) for k, v in hyps.items()},
        })
    return records


# ------------------------------------------------------------------ metrics
def compute_metrics(records):
    from sentence_transformers import SentenceTransformer, util
    print(f"[bge] loading {BGE_MODEL_NAME} (first run downloads weights)...")
    bge = SentenceTransformer(BGE_MODEL_NAME)

    refs_raw = [rec["ref"].strip() for rec in records]
    ref_emb = bge.encode(refs_raw, normalize_embeddings=True,
                         convert_to_tensor=True, show_progress_bar=False)

    for mk in MODELS:
        hyps_raw = [rec["hyps"][mk].strip() for rec in records]
        hyp_emb = bge.encode(hyps_raw, normalize_embeddings=True,
                             convert_to_tensor=True, show_progress_bar=False)
        sims = util.pairwise_cos_sim(hyp_emb, ref_emb)
        for rec, sim in zip(records, sims):
            ref_n, hyp_n = normalize(rec["ref"]), normalize(rec["hyps"][mk]) or " "
            ref_r, hyp_r = rec["ref"].strip(), rec["hyps"][mk].strip() or " "
            rec.setdefault("m", {})[mk] = {
                "wer_norm": jiwer.wer(ref_n, hyp_n),
                "cer_norm": jiwer.cer(ref_n, hyp_n),
                "wer_raw": jiwer.wer(ref_r, hyp_r),
                "cer_raw": jiwer.cer(ref_r, hyp_r),
                "sem": float(sim),
            }
    return records


METRIC_KEYS = ["wer_norm", "cer_norm", "wer_raw", "cer_raw", "sem"]


def aggregate(records, key_fn, order=None):
    """Group records by key_fn(rec); return OrderedDict group -> {model -> means}."""
    groups = OrderedDict()
    for rec in records:
        groups.setdefault(key_fn(rec), []).append(rec)
    if order:
        groups = OrderedDict((g, groups[g]) for g in order if g in groups)
    out = OrderedDict()
    for g, recs in groups.items():
        out[g] = {"n": len(recs)}
        for mk in MODELS:
            out[g][mk] = {k: float(np.mean([r["m"][mk][k] for r in recs]))
                          for k in METRIC_KEYS}
    return out


# ------------------------------------------------------------------ excel
def write_excel(agg, records):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    header = ["group", "model", "n",
              "WER_norm (%)", "CER_norm (%)", "WER_raw (%)", "CER_raw (%)",
              "semantic_similarity"]
    for sheet_name, table in agg.items():
        ws = wb.create_sheet(sheet_name)
        ws.append(header)
        for g, data in table.items():
            for mk, (label, _, _) in MODELS.items():
                m = data[mk]
                ws.append([g, label, data["n"],
                           round(m["wer_norm"] * 100, 2), round(m["cer_norm"] * 100, 2),
                           round(m["wer_raw"] * 100, 2), round(m["cer_raw"] * 100, 2),
                           round(m["sem"], 4)])
        for col, w in zip("ABCDEFGH", (16, 20, 5, 13, 13, 12, 12, 20)):
            ws.column_dimensions[col].width = w

    # per-video detail
    ws = wb.create_sheet("per_video")
    ws.append(["id", "author", "class", "length_sec", "length_bin", "model",
               "WER_norm(%)", "CER_norm(%)", "WER_raw(%)", "CER_raw(%)", "sem_sim"])
    for rec in records:
        for mk, (label, _, _) in MODELS.items():
            m = rec["m"][mk]
            ws.append([rec["id"], rec["author"], rec["class"], rec["length_sec"],
                       rec["length_bin"], label,
                       round(m["wer_norm"] * 100, 2), round(m["cer_norm"] * 100, 2),
                       round(m["wer_raw"] * 100, 2), round(m["cer_raw"] * 100, 2),
                       round(m["sem"], 4)])
    wb.save(OUT_XLSX)
    print(f"[excel] wrote {OUT_XLSX}")


# ------------------------------------------------------------------ figures
# Each figure = one comparison, holding 3 metric barcharts (WER / CER / sem).
# y-axis is fixed to 0-1 on every subplot so small gaps (e.g. 0.005 in semantic
# similarity) read as small, not exaggerated.
METRIC_PANELS = [("WER (normalized) — lower is better", "wer_norm"),
                 ("CER (normalized) — lower is better", "cer_norm"),
                 ("Semantic similarity (BGE-M3) — higher is better", "sem")]


def _style_axis(ax, title):
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10, color="#0b0b0b", pad=6)
    ax.grid(axis="y", color="#e7e7e2", zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#52514e")


def fig_by_total(table, fname):
    """3 barcharts (one per metric); x = the 3 models."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    data = table["Total"]
    n = data.get("n", "")
    labels = [f"{MODELS[k][0]}\n(n={n})" for k in MODELS]
    colours = [MODELS[k][2] for k in MODELS]
    x = np.arange(len(MODELS))
    for ax, (title, key) in zip(axes, METRIC_PANELS):
        vals = [data[mk][key] for mk in MODELS]
        bars = ax.bar(x, vals, width=0.62, color=colours, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8, color="#52514e")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        _style_axis(ax, title)
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)
    print(f"[fig] wrote {fname}")


def fig_by_category(table, order, name, fname):
    """3 barcharts (one per metric); x = category groups, models as grouped bars."""
    groups = [g for g in order if g in table]
    if len(groups) != len(table):  # order didn't cover all groups (e.g. full class names)
        groups = list(table.keys())
    xlabels = [f"{LABEL_MAP.get(g, g)}\n(n={table[g].get('n', '')})" for g in groups]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    x = np.arange(len(groups))
    bw = 0.8 / len(MODELS)
    for ax, (title, key) in zip(axes, METRIC_PANELS):
        for i, (mk, (label, _, colour)) in enumerate(MODELS.items()):
            vals = [table[g][mk][key] for g in groups]
            bars = ax.bar(x + (i - (len(MODELS) - 1) / 2) * bw, vals, bw,
                          label=label, color=colour, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=6, color="#52514e")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8)
        _style_axis(ax, title)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)
    print(f"[fig] wrote {fname}")


def make_figures(agg):
    plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                         "savefig.facecolor": "#fcfcfb", "font.size": 9})
    fig_by_total(agg["by_total"], "fig1_by_total.png")
    fig_by_category(agg["by_author"], AUTHOR_ORDER, "author", "fig2_by_author.png")
    fig_by_category(agg["by_class"], CLASS_ORDER, "class", "fig3_by_class.png")
    fig_by_category(agg["by_length"], LENGTH_ORDER, "length", "fig4_by_length.png")


# ------------------------------------------------------------------ main
def main():
    records = compute_metrics(load_records())
    print(f"[data] scored {len(records)} videos")

    agg = OrderedDict([
        ("by_total", aggregate(records, lambda r: "Total")),
        ("by_author", aggregate(records, lambda r: r["author"], AUTHOR_ORDER)),
        ("by_class", aggregate(records, lambda r: r["class"], CLASS_ORDER)),
        ("by_length", aggregate(records, lambda r: r["length_bin"], LENGTH_ORDER)),
    ])
    write_excel(agg, records)
    make_figures(agg)
    print("Done.")


if __name__ == "__main__":
    main()
