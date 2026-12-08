#!/usr/bin/env python3
"""Smoke test for nlp_pytok.sif: run it after every rebuild, before pointing the
app at the new image.

Merged from the checks run before the image moved to transformers 5.x
(_imgcheck.py, _compat.py, _tokcheck.py, _shape.py, _func.py). That move was
forced by gemma-4 ("'list' object has no attribute 'keys'" under 4.57) and
Qwen3.6 ("model type qwen3_5 not recognized"); NeMo pins an older range, so
these checks are what showed the override was safe.

  imports    every library the jobs import (faster-whisper, NeMo ASR,
             sentence-transformers, pytok, flask)
  tokenizers tokenizer + config load for every model the app or benchmark uses
  template   apply_chat_template's return type (a tensor under transformers 4,
             a BatchEncoding under 5 - the project's scripts accept both)
  functional real work, on CPU: a short generation, a BGE-M3 embedding, a
             Whisper model load, and the project's own claim parser.
             Downloads/loads models, so it takes a few minutes.

Usage, on FEP from the repository root (run_gpu.sh runs python3 inside the
shared image, without --nv, so a CPU partition is fine):
  sbatch -A student -p haswell --time=0-1 --cpus-per-task=8 --mem=32G \\
      App/scripts/run_gpu.sh fep_image/check_image.py
  ... run_gpu.sh fep_image/check_image.py --skip functional   # quick: no model loads
"""
import argparse, sys, time
from pathlib import Path

APP_SCRIPTS = Path(__file__).resolve().parents[1] / "App" / "scripts"
MODELS = ["google/gemma-4-12B-it", "Qwen/Qwen3.6-27B", "google/gemma-3-12b-it",
          "OpenLLM-Ro/RoLlama3.1-8b-Instruct"]
SMALL_MODEL = "OpenLLM-Ro/RoGemma3-4B-Instruct"   # for the template + generation checks

results = []


def check(name, fn):
    try:
        detail = fn() or ""
        results.append((name, "OK", detail))
    except Exception as e:  # noqa: BLE001
        results.append((name, "FAIL", f"{type(e).__name__}: {str(e)[:90]}"))
    n, s, d = results[-1]
    print(f"  {s:<4}  {n:<34} {d}", flush=True)


def imports():
    print("\n[imports]")
    check("faster-whisper", lambda: __import__("faster_whisper").__version__)
    check("nemo.collections.asr", lambda: __import__("nemo.collections.asr") and "")
    check("sentence-transformers", lambda: __import__("sentence_transformers").__version__)
    check("pytok", lambda: __import__("pytok.tiktok") and "")
    check("flask", lambda: __import__("flask") and "")


def tokenizers():
    print("\n[tokenizers]")
    from transformers import AutoConfig, AutoTokenizer
    for m in MODELS:
        check(m, lambda m=m: (AutoTokenizer.from_pretrained(m), AutoConfig.from_pretrained(m)) and "")


def template():
    print("\n[template]")
    import torch
    from transformers import AutoTokenizer

    def shape():
        tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
        out = tok.apply_chat_template([{"role": "user", "content": "salut"}],
                                      add_generation_prompt=True, return_tensors="pt")
        if torch.is_tensor(out):
            return f"tensor {tuple(out.shape)}"
        return f"{type(out).__name__}, input_ids {tuple(out['input_ids'].shape)}"
    check("apply_chat_template return type", shape)


def functional():
    print("\n[functional]")
    import torch

    def generation():
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(SMALL_MODEL)
        mod = AutoModelForCausalLM.from_pretrained(SMALL_MODEL, dtype=torch.bfloat16,
                                                   device_map="cpu").eval()
        enc = tok.apply_chat_template([{"role": "user", "content": "Scrie un singur cuvant: test"}],
                                      add_generation_prompt=True, return_tensors="pt")
        ids = enc if torch.is_tensor(enc) else enc["input_ids"]
        t0 = time.time()
        with torch.no_grad():
            out = mod.generate(ids, max_new_tokens=12, do_sample=False, repetition_penalty=1.1)
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)[:40]
        return f"{text!r} ({time.time()-t0:.0f}s)"

    def embedding():
        from sentence_transformers import SentenceTransformer
        v = SentenceTransformer("BAAI/bge-m3", device="cpu").encode(
            ["Dunarea a scazut", "Nivelul Dunarii a scazut"], normalize_embeddings=True)
        return f"dim={v.shape[1]} cos={float(v[0] @ v[1]):.3f}"

    def whisper():
        from faster_whisper import WhisperModel
        WhisperModel("large-v3", device="cpu", compute_type="int8")

    def parser():
        sys.path.insert(0, str(APP_SCRIPTS))
        from analyze_claims import parse_claims
        return str(parse_claims('{"claims": ["Debitul a scazut cu 60 la suta"]}', 5))

    check("generation (extraction / judge path)", generation)
    check("BGE-M3 embedding (merge path)", embedding)
    check("faster-whisper large-v3 load", whisper)
    check("analyze_claims.parse_claims", parser)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip", nargs="*", default=[],
                    choices=["imports", "tokenizers", "template", "functional"])
    a = ap.parse_args()
    import torch, transformers
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | "
          f"transformers {transformers.__version__}")
    for name, fn in (("imports", imports), ("tokenizers", tokenizers),
                     ("template", template), ("functional", functional)):
        if name not in a.skip:
            fn()
    failed = [n for n, s, _ in results if s != "OK"]
    print(f"\nVERDICT: {'all good' if not failed else 'FAILED: ' + ', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
