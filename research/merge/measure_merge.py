"""Score the wired-in merge judge against hand labels (results/merge_labels.csv).

Runs the real _cluster() from analyze_claims, both ways, so what is measured is
the code the app ships and not a reimplementation of it. Result (job 259800 in
results/experiment_logs.md): judge-gated at a 0.60 recall floor reaches F1 0.80,
against 0.50 for the best cosine-only threshold.

Usage:
  python3 measure_merge.py                       # gemma-4-12B-it:factual, the labelled cell
"""
import argparse, csv, itertools, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import analyze_claims as AC

ap = argparse.ArgumentParser()
ap.add_argument("--cell", default=common.DEFAULT_CELL,
                help="MODEL:PROMPT from claim_matrix.jsonl, or a .json claims file "
                     "(the labels were made on gemma-4-12B-it:factual)")
ap.add_argument("--labels", default=str(common.MERGE_LABELS))
ap.add_argument("--judge_model", default="google/gemma-4-12B-it")
a = ap.parse_args()

items = [(r["user"], c) for r, c in common.filtered_claims(common.load_cell(a.cell))]
texts = [c for _, c in items]
U = [u for u, _ in items]

lab = list(csv.DictReader(open(a.labels, encoding="utf-8")))
key = lambda x, y: tuple(sorted((x, y)))
truth = {key(r["a"], r["b"]): int(r["label"]) for r in lab}
border = {key(r["a"], r["b"]) for r in lab if r["borderline"] == "1"}
gold = {k for k, v in truth.items() if v == 1}
print(f"{len(texts)} claims | gold positives: {len(gold)} | borderline: {len(border)}\n")

def score(pairs, name):
    got = {key(texts[i], texts[j]) for i, j in pairs}
    tp = len(got & gold)
    fp_all = got - gold
    fp = len(fp_all - border)           # borderline mistakes counted separately
    fn = len(gold - got)
    p = tp / (tp + fp + len(fp_all & border)) if got else float("nan")
    p_lenient = (tp + len(fp_all & border)) / len(got) if got else float("nan")
    r = tp / len(gold) if gold else float("nan")
    f = 2 * p * r / (p + r) if p and r and p + r else 0.0
    print(f"{name:<34}{len(got):>7}{tp:>5}{fp:>5}{len(fp_all & border):>6}{fn:>5}"
          f"{p:>8.2f}{r:>8.2f}{f:>7.2f}{p_lenient:>9.2f}")

hdr = f"{'rule':<34}{'pairs':>7}{'TP':>5}{'FP':>5}{'bord':>6}{'FN':>5}{'prec':>8}{'rec':>8}{'F1':>7}{'prec+b':>9}"
print(hdr); print("-" * len(hdr))

emb = AC._embed(texts, argparse.Namespace(embed_model="BAAI/bge-m3", backend="gpu"))
S = emb @ emb.T
for thr in (0.55, 0.60, 0.65, 0.75):
    score([(i, j) for i, j in itertools.combinations(range(len(texts)), 2)
           if U[i] != U[j] and S[i, j] >= thr], f"cosine >= {thr:.2f}")

# Sweep the recall floor. With ~2 true positives among 302 pairs the base rate
# is 0.7%, so even 95% specificity yields ~15 false positives and precision
# collapses regardless of how good the judge is. Raising the floor shrinks the
# candidate pool and lifts the base rate into a range a judge can survive.
print()
for floor in (0.50, 0.60, 0.65, 0.70):
    args = argparse.Namespace(
        embed_model="BAAI/bge-m3", backend="gpu", merge_judge=True,
        merge_recall=floor, sim_threshold=0.65, judge_model=a.judge_model,
        judge_backend="gpu", judge_max_tokens=8, model=a.judge_model,
        max_new_tokens=600, n_ctx=8192, gguf_file=None, n_threads=0,
        json_grammar=False, temperature=0.0, repetition_penalty=1.1,
        no_repeat_ngram_size=0)
    labels, _ = AC._cluster(texts, args)
    groups = {}
    for i, l in enumerate(labels):
        groups.setdefault(l, []).append(i)
    merged = [(i, j) for g in groups.values() for i, j in itertools.combinations(g, 2)
              if U[i] != U[j]]
    score(merged, f"judge, recall floor {floor:.2f}")
