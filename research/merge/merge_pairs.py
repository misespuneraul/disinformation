#!/usr/bin/env python3
"""Cross-account candidate pairs of the benchmark corpus.

Merged from dump_pairs.py and show_merges.py.

  dump  write every cross-account pair above a cosine recall floor, so the merge
        rules can be scored against hand labels instead of against each other.
        This produced results/merge/merge_pairs.json, which was hand-labelled
        into results/merge/merge_labels.csv.
  show  print, in full, the pairs a cosine threshold would actually merge.

Usage:
  python3 merge_pairs.py dump --recall 0.50 --out merge_pairs.json
  python3 merge_pairs.py show --thr 0.65
"""
import argparse, itertools, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common


def load(a):
    transcripts = common.load_transcripts()
    topic = {t["video_id"]: t["class"] for t in transcripts}
    items = [{"user": r["user"], "topic": topic.get(r["video_id"], "?"), "claim": c,
              "video_id": r["video_id"]}
             for r, c in common.filtered_claims(common.load_cell(a.cell), transcripts)]
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("BAAI/bge-m3", device=a.device)
    V = emb.encode([x["claim"] for x in items], normalize_embeddings=True,
                   show_progress_bar=False)
    return items, V @ V.T


def cross_pairs(items, S, floor):
    return sorted([(i, j) for i, j in itertools.combinations(range(len(items)), 2)
                   if items[i]["user"] != items[j]["user"] and S[i, j] >= floor],
                  key=lambda p: -S[p[0], p[1]])


def cmd_dump(a):
    items, S = load(a)
    out = [{"id": n, "cos": round(float(S[i, j]), 4), "i": i, "j": j,
            "topic_a": items[i]["topic"], "topic_b": items[j]["topic"],
            "user_a": items[i]["user"], "user_b": items[j]["user"],
            "a": items[i]["claim"], "b": items[j]["claim"]}
           for n, (i, j) in enumerate(cross_pairs(items, S, a.recall))]
    json.dump({"claims": items, "pairs": out}, open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"{len(items)} claims, {len(out)} candidate pairs >= {a.recall} -> {a.out}")


def cmd_show(a):
    items, S = load(a)
    hits = cross_pairs(items, S, a.thr)
    print(f"{len(items)} claims -> {len(hits)} cross-account pairs at cosine >= {a.thr}\n")
    for i, j in hits:
        print(f"cos = {S[i, j]:.3f}   [{items[i]['topic']}]")
        for k in (i, j):
            print(f"  @{items[k]['user']}  ({items[k]['video_id']})")
            print(f"     {items[k]['claim']}")
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("dump", "show"):
        p = sub.add_parser(name)
        p.add_argument("--cell", default=common.DEFAULT_CELL,
                       help="MODEL:PROMPT from claim_matrix.jsonl, or a .json claims file")
        p.add_argument("--device", default="cuda", help="cuda / cpu / mps")
    sub.choices["dump"].add_argument("--recall", type=float, default=0.50)
    sub.choices["dump"].add_argument("--out", default="merge_pairs.json")
    sub.choices["show"].add_argument("--thr", type=float, default=0.65)
    a = ap.parse_args()
    (cmd_dump if a.cmd == "dump" else cmd_show)(a)


if __name__ == "__main__":
    main()
