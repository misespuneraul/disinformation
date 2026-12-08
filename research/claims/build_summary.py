"""Rebuild matrix_summary.csv with the metrics the report actually uses.

Grounding was dropped: it scores lexical overlap with the transcript, so it
rewards copying and penalises exactly the synthesis that makes a claim
standalone - gemma-4 and Qwen3.6 score worse on it precisely because they
rephrase rather than quote. These four replace it:

  deictic_pct  claims whose subject stayed in the transcript ("El ...",
               "Speakerul ..."). Lower is better - these are unusable alone.
  atoms        proxy for how many separate assertions a claim bundles. A
               claim is split on coordinators/subordinators and segments of
               >=3 tokens are counted. ~1.0 is an atomic claim; higher means
               the model is packing several checkable facts into one string,
               which a fact-checker then has to take apart.
  words        mean claim length in tokens.
  num_fidelity of the claims that cite a figure, the share whose figures all
               appear in the source transcript. 1.00 = never invents numbers.
"""
import argparse, csv, json, re, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common

DEIXIS = re.compile(r"^\s*(el|ea|ei|ele|dânsul|dânsa|dansul|dansa|acesta|aceasta|"
                    r"aceștia|acestea|acestia|ăsta|asta|ăștia|astia|"
                    r"speaker(?:ul|-ul)?|vorbitor(?:ul)?|autor(?:ul)?|"
                    r"narator(?:ul)?)\b", re.I)
NUM = re.compile(r"\d[\d.,]*")
SPLIT = re.compile(r"\s+(?:și|iar|dar|însă|care|că|deoarece|pentru că|în timp ce)\s+|[,;]")

def figures(t):
    return {re.sub(r"[.,]", "", n) for n in NUM.findall(t or "")
            if len(re.sub(r"[.,]", "", n)) >= 2}

def atoms(c):
    return max(1, sum(1 for s in SPLIT.split(c) if len(s.split()) >= 3))

ap = argparse.ArgumentParser(description="Rebuild matrix_summary.csv from claim_matrix.jsonl")
ap.add_argument("--matrix", default=str(common.CLAIM_MATRIX))
ap.add_argument("--out", default=str(common.CLAIM_MATRIX.with_name("matrix_summary.csv")))
a = ap.parse_args()

tr = {r["video_id"]: r["transcript"] for r in common.load_transcripts()}
rows = []
for model, prompt in sorted(common.list_cells(a.matrix)):
    data = common.load_cell(f"{model}:{prompt}", a.matrix)
    claims = [(r["video_id"], c) for r in data for c in r["claims"]]
    if not claims:
        continue
    n = len(claims)
    with_fig = [(v, c) for v, c in claims if figures(c)]
    ok_fig = [1 for v, c in with_fig if not (figures(c) - figures(tr.get(v, "")))]
    rows.append({
        "model": model, "prompt": prompt, "transcripts": len(data), "claims": n,
        "empty": sum(1 for r in data if not r["claims"]),
        "deictic_pct": round(100 * sum(1 for _, c in claims if DEIXIS.match(c)) / n, 1),
        "atoms": round(statistics.mean(atoms(c) for _, c in claims), 2),
        "words": round(statistics.mean(len(c.split()) for _, c in claims), 1),
        "num_fidelity": round(len(ok_fig) / len(with_fig), 3) if with_fig else "",
        "claims_with_figure": len(with_fig),
    })

with open(a.out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

hdr = f'{"model":<26}{"prompt":<12}{"claims":>7}{"empty":>6}{"deictic":>8}{"atoms":>7}{"words":>7}{"numfid":>8}'
print(hdr); print("-" * len(hdr))
for r in rows:
    print(f'{r["model"][:25]:<26}{r["prompt"]:<12}{r["claims"]:>7}{r["empty"]:>6}'
          f'{r["deictic_pct"]:>7}%{r["atoms"]:>7}{r["words"]:>7}'
          f'{(r["num_fidelity"] if r["num_fidelity"] != "" else "-"):>8}')
print(f"\n{len(rows)} cells -> {a.out}")
