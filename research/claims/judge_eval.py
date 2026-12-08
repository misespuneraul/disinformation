#!/usr/bin/env python3
"""Is a separate "is this a verifiable factual claim?" judge worth running?

Merged from judge_need.py and judge_matrix.py (judge_test.py, the first draft of
judge_matrix, was dropped; its only run crashed).

  need    How much does the non-factual filter still remove, per cell? The judge
          was added because roughly a third of gemma-3's claims were not
          verifiable assertions. If newer models produce factual claims
          directly, the judge keeps almost everything and is dead weight.
          Result (results/experiment_logs.md, job 259802): gemma-4 + structured
          loses only 13.3 %, so the judge stage was dropped from the pipeline.

  matrix  Several LLMs judge the SAME claim set. One judge can be the model that
          produced the claims, to see whether a model waves its own output
          through. Writes one verdicts_<judge>.json per judge. Never completed
          on FEP (job 259687 was cancelled after loading), so there is no
          recorded result.

Usage:
  python3 judge_eval.py need --cells gemma-4-12B-it:structured gemma-4-12B-it:factual
  python3 judge_eval.py matrix --cell gemma-3-12b-it:extractive \\
      --judges google/gemma-3-12b-it,OpenLLM-Ro/RoLlama3.1-8b-Instruct
"""
import argparse, gc, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import analyze_claims as AC


def run_need(a):
    jargs = common.judge_args(a.judge_model)
    run_judge, name = AC.load_llm(jargs)
    print(f"judge: {name}\n")
    print(f"{'cell':<40}{'claims':>8}{'kept':>7}{'dropped':>9}{'drop %':>9}")
    print("-" * 73)
    transcripts = common.load_transcripts()
    for cell in a.cells:
        claims = [c for _, c in common.filtered_claims(common.load_cell(cell), transcripts)]
        kept = 0
        for c in claims:
            try:
                ok = AC.parse_verdict(run_judge(AC.JUDGE_PROMPT.format(claim=c),
                                                jargs.judge_max_tokens))
            except Exception:  # noqa: BLE001
                ok = None
            kept += ok is not False
        d = len(claims) - kept
        nm = cell.replace(":", "_")
        print(f"{nm:<40}{len(claims):>8}{kept:>7}{d:>9}{100*d/len(claims):>8.1f}%", flush=True)


def run_matrix(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(a.out_dir, exist_ok=True)
    rows = common.load_cell(a.cell)
    items = [{"video_id": r["video_id"], "user": r["user"], "claim": c, "grounded": g}
             for r in rows for c, g in zip(r["claims"], r["grounded"])]
    judges = [j.strip() for j in a.judges.split(",") if j.strip()]
    print(f"{len(items)} claims x {len(judges)} judges", flush=True)

    for judge in judges:
        path = f"{a.out_dir}/verdicts_{judge.split('/')[-1]}.json"
        if os.path.exists(path):
            print(f"===== {judge}: done already, skipping", flush=True)
            continue
        print(f"\n===== {judge} =====", flush=True)
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(judge)
        model = AutoModelForCausalLM.from_pretrained(
            judge, dtype=torch.bfloat16, device_map=a.device).eval()
        print(f"[load] {time.time()-t0:.0f}s", flush=True)

        out, t0 = [], time.time()
        for i, it in enumerate(items, 1):
            _enc = tok.apply_chat_template(
                [{"role": "user", "content": AC.JUDGE_PROMPT.format(claim=it["claim"])}],
                add_generation_prompt=True, return_tensors="pt")
            ids = (_enc if torch.is_tensor(_enc) else _enc["input_ids"]).to(model.device)
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=8, do_sample=False)
            raw = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
            out.append({**it, "judge": judge, "verdict": AC.parse_verdict(raw), "raw": raw[:30]})
            if i % 100 == 0:
                print(f"  {i}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
                json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
        json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
        y = sum(1 for o in out if o["verdict"] is True)
        n = sum(1 for o in out if o["verdict"] is False)
        u = sum(1 for o in out if o["verdict"] is None)
        print(f"  -> {path}   DA={y}  NU={n}  unparsed={u}  ({time.time()-t0:.0f}s)", flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    print("\nALL DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("need", help="share of each cell's claims the judge rejects")
    p.add_argument("--cells", nargs="+", required=True, help="MODEL:PROMPT cells")
    p.add_argument("--judge_model", default="google/gemma-4-12B-it")
    p = sub.add_parser("matrix", help="several judges on one claim set")
    p.add_argument("--cell", default="gemma-3-12b-it:extractive")
    p.add_argument("--judges", required=True, help="comma-separated HF ids")
    p.add_argument("--out_dir", default="judge_matrix")
    p.add_argument("--device", default="cuda")
    a = ap.parse_args()
    (run_need if a.cmd == "need" else run_matrix)(a)


if __name__ == "__main__":
    main()
