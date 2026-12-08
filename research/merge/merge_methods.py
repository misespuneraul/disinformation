#!/usr/bin/env python3
"""Which rule decides that two claims from different accounts are the SAME claim?

Every method runs on the benchmark corpus: one cell of claim_matrix.jsonl
(default gemma-4-12B-it / factual: 147 claims from 46 accounts over 4 topics
after the deictic / invented-number filters). Outputs of the original runs are
in results/experiment_logs.md.

Subcommands (original script in brackets):

  cosine-sweep  [merge_opts.py]       the pipeline's merge_claims at several
                                      cosine thresholds, plus pairs sharing
                                      >= 2 lexical anchors
  anchors       [merge_research.py]   let the threshold fall but require a
                                      shared anchor (a figure or a proper
                                      noun). Failed: names mean "same topic".
  figures       [merge_research2.py]  figures only as anchors. Failed: small
                                      figures collide by accident.
  nli-judge     [merge_research3.py]  NLI mutual entailment vs an LLM judge on
                                      the cosine candidates. NLI too strict
                                      (1 of 229 pairs); the judge was kept.
  density       [merge_density.py]    does merge yield grow with the number of
                                      accounts? (it does: near-zero yield on
                                      this corpus is sparsity, not the method)

Usage:
  python3 merge_methods.py anchors
  python3 merge_methods.py nli-judge --cand 0.50 --skip-judge
  python3 merge_methods.py density --cell gemma-4-12B-it:structured --device cpu
"""
import argparse, itertools, random, re, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common

NUM = re.compile(r"\d[\d.,]*")
PROP = re.compile(r"\b[A-ZĂÂÎȘȚ][\wăâîșțĂÂÎȘȚ]{3,}")
STOP = {"Dar", "Deci", "Iar", "Nu", "Da", "Care", "Acest", "Aceasta", "Acesta", "Pentru",
        "Este", "Sunt", "Apoi", "Insa", "Însă", "Chiar", "Toti", "Toți", "Conform",
        "Astazi", "Astăzi"}


def figs(c):
    return {re.sub(r"[.,]", "", n) for n in NUM.findall(c) if len(re.sub(r"[.,]", "", n)) >= 2}


def anchors(c, stop=True):
    names = {p for p in PROP.findall(c) if not stop or p not in STOP}
    return figs(c) | names


def load(a):
    """Filtered claims of the chosen cell, with account and topic."""
    transcripts = common.load_transcripts()
    topic = {t["video_id"]: t["class"] for t in transcripts}
    rows = common.load_cell(a.cell)
    items = [{"user": r["user"], "topic": topic.get(r["video_id"], "?"), "claim": c,
              "video_id": r["video_id"]}
             for r, c in common.filtered_claims(rows, transcripts)]
    return rows, items, transcripts


def embed(texts, device):
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("BAAI/bge-m3", device=device)
    V = emb.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return V @ V.T, emb


def pairs(n):
    return itertools.combinations(range(n), 2)


# ---------------------------------------------------------------- cosine-sweep
def cmd_cosine_sweep(a):
    import analyze_claims as AC
    rows, items, transcripts = load(a)
    kept = {(it["video_id"], it["claim"]) for it in items}
    per_video = [{"video_id": r["video_id"], "user": r["user"],
                  "claims": [c for c in r["claims"] if (r["video_id"], c) in kept]}
                 for r in rows]
    flat = [(it["user"], it["claim"]) for it in items]
    print(f"input: {len(flat)} claims, {len({u for u, _ in flat})} accounts\n")

    print("1. THRESHOLD SWEEP (merge_claims, cosine only)")
    for thr in (0.55, 0.60, 0.65, 0.70):
        m = AC.merge_claims([dict(v) for v in per_video], argparse.Namespace(
            embed_model="BAAI/bge-m3", sim_threshold=thr, backend=a.backend))
        print(f"   thr={thr}: {len(m)} clusters, "
              f"{len([c for c in m if c['frequency'] > 1])} cross-account")

    print("\n2. NUMBER/ENTITY OVERLAP (merge only when they share a figure or a name)")
    n, shown = 0, []
    for (u1, c1), (u2, c2) in itertools.combinations(flat, 2):
        if u1 == u2:
            continue
        k = anchors(c1, stop=False) & anchors(c2, stop=False)
        if len(k) >= 2:
            n += 1
            if len(shown) < 5:
                shown.append((k, u1, c1, u2, c2))
    print(f"   cross-account pairs sharing >=2 anchors: {n}")
    for k, u1, c1, u2, c2 in shown:
        print(f"     shared={sorted(k)[:3]}")
        print(f"       @{u1}: {c1[:70]}")
        print(f"       @{u2}: {c2[:70]}")


# ---------------------------------------------------------------- anchors
def cmd_anchors(a):
    _, items, _ = load(a)
    users = [it["user"] for it in items]
    texts = [it["claim"] for it in items]
    print(f"{a.cell}: {len(items)} claims after filtering, {len(set(users))} accounts\n")
    S, _ = embed(texts, a.device)
    anc = [anchors(c) for c in texts]

    print(f"{'strategy':<34}{'cross-acct pairs':>18}")
    print("-" * 52)
    results = {}
    for thr in (0.50, 0.55, 0.60, 0.65, 0.75):
        plain = [(i, j) for i, j in pairs(len(items)) if users[i] != users[j] and S[i, j] >= thr]
        results[f"cosine >= {thr}"] = plain
        print(f"{'cosine >= ' + str(thr):<34}{len(plain):>18}")
    for thr in (0.45, 0.50, 0.55, 0.60):
        gated = [(i, j) for i, j in pairs(len(items))
                 if users[i] != users[j] and S[i, j] >= thr and anc[i] & anc[j]]
        results[f"cosine >= {thr} + shared anchor"] = gated
        print(f"{'cosine >= ' + str(thr) + ' + anchor':<34}{len(gated):>18}")

    print("\n=== what the anchored rule at 0.50 merges (the interesting cell) ===")
    for i, j in results["cosine >= 0.5 + shared anchor"][:12]:
        print(f"  sim={S[i, j]:.2f} shared={sorted(anc[i] & anc[j])[:3]}")
        print(f"    @{users[i]}: {texts[i][:78]}")
        print(f"    @{users[j]}: {texts[j][:78]}")
    print("\n=== what plain cosine 0.55 merges that the anchored rule REJECTS ===")
    rejected = set(results["cosine >= 0.55"]) - set(results["cosine >= 0.55 + shared anchor"])
    for i, j in list(rejected)[:6]:
        print(f"  sim={S[i, j]:.2f}  (no shared anchor -> rejected)")
        print(f"    @{users[i]}: {texts[i][:78]}")
        print(f"    @{users[j]}: {texts[j][:78]}")


# ---------------------------------------------------------------- figures
def cmd_figures(a):
    _, items, _ = load(a)
    U = [it["user"] for it in items]
    texts = [it["claim"] for it in items]
    print(f"{len(items)} claims, {len(set(U))} accounts")
    print(f"claims containing a figure: {sum(1 for c in texts if figs(c))}\n")
    S, _ = embed(texts, a.device)
    F = [figs(c) for c in texts]

    print(f"{'rule':<40}{'cross-acct pairs':>18}")
    print("-" * 58)
    for thr in (0.45, 0.50, 0.55, 0.60, 0.65):
        n = sum(1 for i, j in pairs(len(items))
                if U[i] != U[j] and S[i, j] >= thr and F[i] & F[j])
        print(f"{'cosine >= ' + str(thr) + ' + SHARED FIGURE':<40}{n:>18}")

    print("\n=== every pair sharing a figure (any similarity) ===")
    seen = 0
    for i, j in pairs(len(items)):
        if U[i] == U[j] or not (F[i] & F[j]):
            continue
        seen += 1
        if seen <= 10:
            print(f"  sim={S[i, j]:.2f} shared={sorted(F[i] & F[j])}")
            print(f"    @{U[i]}: {texts[i][:76]}")
            print(f"    @{U[j]}: {texts[j][:76]}")
    print(f"  total cross-account pairs sharing a figure: {seen}")


# ---------------------------------------------------------------- nli-judge
def cmd_nli_judge(a):
    import torch
    _, items, _ = load(a)
    U = [it["user"] for it in items]
    texts = [it["claim"] for it in items]
    print(f"{len(items)} claims, {len(set(U))} accounts", flush=True)
    S, emb = embed(texts, a.device)
    cand = [(i, j) for i, j in pairs(len(items)) if U[i] != U[j] and S[i, j] >= a.cand]
    print(f"{len(cand)} cross-account candidate pairs at cosine >= {a.cand}\n", flush=True)
    del emb
    if a.device == "cuda":
        torch.cuda.empty_cache()

    # A) NLI mutual entailment: the same claim iff each entails the other
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.nli)
    nli = AutoModelForSequenceClassification.from_pretrained(a.nli).to(a.device).eval()
    lab = {v.lower(): k for k, v in nli.config.id2label.items()}
    ENT = lab.get("entailment", 0)
    print(f"NLI labels: {nli.config.id2label}", flush=True)

    def ent_scores(ps):
        out = []
        for k in range(0, len(ps), 32):
            ch = ps[k:k + 32]
            with torch.no_grad():
                enc = tok([p for p, _ in ch], [h for _, h in ch], return_tensors="pt",
                          truncation=True, padding=True, max_length=256).to(a.device)
                out += torch.softmax(nli(**enc).logits, -1)[:, ENT].tolist()
        return out

    fwd = ent_scores([(texts[i], texts[j]) for i, j in cand])
    bwd = ent_scores([(texts[j], texts[i]) for i, j in cand])
    mutual = [min(f, b) for f, b in zip(fwd, bwd)]
    del nli
    if a.device == "cuda":
        torch.cuda.empty_cache()

    print(f"\n{'rule':<46}{'pairs':>8}")
    print("-" * 54)
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        print(f"{'cosine>=%.2f + mutual NLI entail >=%.1f' % (a.cand, t):<46}"
              f"{sum(1 for m in mutual if m >= t):>8}")
    acc = sorted([(mutual[k], cand[k]) for k in range(len(cand)) if mutual[k] >= 0.7], reverse=True)
    print("\n=== NLI-accepted pairs (mutual entailment >= 0.7), top 14 ===")
    for m, (i, j) in acc[:14]:
        print(f"  nli={m:.2f} cos={S[i, j]:.2f}")
        print(f"    @{U[i]}: {texts[i][:78]}")
        print(f"    @{U[j]}: {texts[j][:78]}")
    if a.skip_judge:
        return

    # B) LLM-as-judge on the same candidates
    from transformers import AutoModelForCausalLM
    jt = AutoTokenizer.from_pretrained(a.judge)
    jm = AutoModelForCausalLM.from_pretrained(a.judge, dtype=torch.bfloat16,
                                              device_map=a.device).eval()
    Q = ("Ai mai jos două afirmații extrase din videoclipuri TikTok diferite.\n"
         "Răspunde DA doar dacă exprimă exact aceeași afirmație factuală (aceeași\n"
         "entitate, aceeași acțiune, același sens) - o simplă legătură tematică nu e\n"
         "suficientă. Altfel răspunde NU. Răspunde cu un singur cuvânt.\n\nA: {x}\nB: {y}")
    yes, ex = 0, []
    for n, (i, j) in enumerate(cand):
        enc = jt.apply_chat_template(
            [{"role": "user", "content": Q.format(x=texts[i], y=texts[j])}],
            add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = (enc if torch.is_tensor(enc) else enc["input_ids"]).to(jm.device)
        with torch.no_grad():
            o = jm.generate(ids, max_new_tokens=4, do_sample=False,
                            pad_token_id=jt.eos_token_id or 0)
        ans = jt.decode(o[0][ids.shape[-1]:], skip_special_tokens=True).strip().upper()
        if ans.startswith("DA"):
            yes += 1
            if len(ex) < 14:
                ex.append((S[i, j], mutual[n], i, j))
        if (n + 1) % 50 == 0:
            print(f"  judged {n+1}/{len(cand)} -> {yes} DA", flush=True)
    print(f"\ncosine>={a.cand} + LLM judge DA{'':<21}{yes:>8}")
    print("\n=== LLM-judge-accepted pairs, first 14 ===")
    for c, m, i, j in ex:
        print(f"  cos={c:.2f} nli={m:.2f}")
        print(f"    @{U[i]}: {texts[i][:78]}")
        print(f"    @{U[j]}: {texts[j][:78]}")


# ---------------------------------------------------------------- density
def cmd_density(a):
    """If mergeable pairs grow ~quadratically with the number of accounts,
    merging pays off at production scale (one hashtag, many accounts) and the
    near-zero yield on this corpus is just sparsity."""
    _, items, _ = load(a)
    U = [it["user"] for it in items]
    T = [it["topic"] for it in items]
    S, _ = embed([it["claim"] for it in items], a.device)
    accounts = sorted(set(U))
    print(f"{len(items)} claims, {len(accounts)} accounts, {len(set(T))} topics\n")

    def pairs_for(keep):
        idx = [i for i in range(len(items)) if U[i] in keep]
        return sum(1 for i, j in itertools.combinations(idx, 2)
                   if U[i] != U[j] and S[i, j] >= a.thr)

    print(f"{'accounts':>9}{'claims':>8}{'merge pairs (mean)':>21}{'per 1k pairs':>14}")
    print("-" * 52)
    rng = random.Random(0)
    for frac in (0.25, 0.40, 0.55, 0.70, 0.85, 1.0):
        k = max(2, round(frac * len(accounts)))
        ps, cs = [], []
        for _ in range(1 if k == len(accounts) else a.draws):
            keep = set(rng.sample(accounts, k))
            ps.append(pairs_for(keep))
            cs.append(sum(1 for i in range(len(items)) if U[i] in keep))
        mc = statistics.mean(cs)
        tot = mc * (mc - 1) / 2
        print(f"{k:>9}{mc:>8.0f}{statistics.mean(ps):>21.2f}{1000*statistics.mean(ps)/tot:>14.3f}")

    print("\n=== within-topic vs cross-topic (all accounts) ===")
    for t in sorted(set(T)):
        idx = [i for i in range(len(items)) if T[i] == t]
        n = sum(1 for i, j in itertools.combinations(idx, 2) if U[i] != U[j] and S[i, j] >= a.thr)
        print(f"  {t:<22}{len(idx):>4} claims  {len({U[i] for i in idx}):>3} accounts  {n:>3} pairs")
    x = sum(1 for i, j in pairs(len(items)) if U[i] != U[j] and T[i] != T[j] and S[i, j] >= a.thr)
    print(f"  {'CROSS-topic':<22}{'':>4}          {'':>3}           {x:>3} pairs")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"cosine-sweep": cmd_cosine_sweep, "anchors": cmd_anchors, "figures": cmd_figures,
            "nli-judge": cmd_nli_judge, "density": cmd_density}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--cell", default=common.DEFAULT_CELL,
                       help="MODEL:PROMPT from claim_matrix.jsonl, or a .json claims file")
        p.add_argument("--device", default="cuda", help="cuda / cpu / mps")
    sub.choices["cosine-sweep"].add_argument("--backend", default="cpu",
                                             help="analyze_claims embedding backend")
    p = sub.choices["nli-judge"]
    p.add_argument("--cand", type=float, default=0.50, help="cosine recall floor")
    p.add_argument("--nli", default="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
    p.add_argument("--judge", default="google/gemma-4-12B-it")
    p.add_argument("--skip-judge", action="store_true")
    p = sub.choices["density"]
    p.add_argument("--thr", type=float, default=0.65)
    p.add_argument("--draws", type=int, default=40)
    a = ap.parse_args()
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()
