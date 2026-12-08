#!/usr/bin/env python3
"""Claim merging on a real single-hashtag run (#dronagalati, 200 videos).

Merged from merge_sweep2.py, verify_merge.py and write_clusters.py. All three
default to results/runs/dronagalati200/claims.json and the judge-verdict cache
results/merge/merge_verdicts.json (8109 pairs), so nothing needs a GPU unless
the cache is missing.

  sweep     compare merge strategies on the same cached verdicts. Two things
            differ from the benchmark corpus and both matter:
              * topical homogeneity: every claim is about the same drone
                strike, so cosine >= 0.60 admits 8109 candidate pairs from
                ~800 claims - ~8x what the 4-topic benchmark predicted. A
                single-hashtag scrape is the app's normal case and the worst
                case for this.
              * volume of accepted edges: with hundreds of accepted pairs,
                connected components chain A-B-C into one cluster even when A
                and C are unrelated, collapsing the ranking into one blob.
            Result: complete linkage replaced connected components.
  verify    re-merge the run with the shipped code path (merge_claims + the
            cached verdicts), to check the app produces what the sweep showed.
  clusters  write every merged group with the claims clustered under it, for
            reading by eye -> clustere_afirmatii.txt. This is how the chaining
            problem became visible: the top group's label was a three-word
            sentence that 133 other claims had been merged into.

Usage:
  python3 merge_real_run.py sweep
  python3 merge_real_run.py verify
  python3 merge_real_run.py clusters --merge_recall 0.60 --out clustere_afirmatii.txt
      (reproduces results/runs/dronagalati200/clustere_afirmatii.txt byte for
      byte; --merge_recall is needed because that run's params predate it)
"""
import argparse, collections, itertools, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common


def _flat(blob):
    per_video = blob["per_video"] if isinstance(blob, dict) else blob
    return per_video, [(v.get("user") or "?", c) for v in per_video for c in v.get("claims", [])]


def _load_verdicts(path):
    return {tuple(map(int, k.split(","))): v for k, v in json.load(open(path)).items()}


# ---------------------------------------------------------------- sweep
def cmd_sweep(a):
    import analyze_claims as AC
    _, items = _flat(json.load(open(a.claims, encoding="utf-8")))
    texts = [c for _, c in items]
    U = [u for u, _ in items]
    print(f"{len(texts)} claims, {len(set(U))} accounts\n", flush=True)

    emb = AC._embed(texts, argparse.Namespace(embed_model="BAAI/bge-m3", backend=a.backend))
    SIM = emb @ emb.T
    cand = [(i, j) for i, j in itertools.combinations(range(len(texts)), 2)
            if SIM[i, j] >= a.floor]
    print(f"{len(cand)} candidate pairs at cosine >= {a.floor}", flush=True)

    # judge once, cache: every strategy below is evaluated on the same verdicts
    verdict = _load_verdicts(a.cache) if os.path.exists(a.cache) else {}
    if verdict:
        print(f"loaded {len(verdict)} cached verdicts", flush=True)
    todo = [p for p in cand if p not in verdict]
    if todo:
        jargs = common.judge_args(a.judge_model)
        run_judge, name = AC.load_llm(jargs)
        print(f"judging {len(todo)} pairs with {name}", flush=True)
        t0 = time.time()
        for n, (i, j) in enumerate(todo, 1):
            try:
                ok = AC.parse_verdict(run_judge(
                    AC.MERGE_JUDGE_PROMPT.format(a=texts[i], b=texts[j]),
                    jargs.judge_max_tokens))
            except Exception:  # noqa: BLE001
                ok = None
            verdict[(i, j)] = bool(ok is True)
            if n % 500 == 0:
                rate = (time.time() - t0) / n
                print(f"  {n}/{len(todo)}  eta {(len(todo)-n)*rate/60:.0f} min", flush=True)
        json.dump({f"{i},{j}": v for (i, j), v in verdict.items()}, open(a.cache, "w"))
        print(f"cached {len(verdict)} verdicts -> {a.cache}", flush=True)

    def stats(groups, name):
        multi = [g for g in groups if len({U[i] for i in g}) > 1]
        sizes = sorted((len(g) for g in groups if len(g) > 1), reverse=True)
        xpairs = sum(1 for g in groups for i, j in itertools.combinations(g, 2) if U[i] != U[j])
        print(f"{name:<40}{len(multi):>10}{xpairs:>9}{(sizes[0] if sizes else 0):>9}"
              f"{sum(sizes):>9}")
        return multi

    def components(edges):
        g = {}
        for i, l in enumerate(AC._components(len(texts), edges)):
            g.setdefault(l, []).append(i)
        return list(g.values())

    def complete_linkage(edges):
        """Merge two clusters only if EVERY cross pair was accepted.

        This is what stops A-B-C chaining: B may be close to both A and C
        without A and C being the same claim, and requiring the full bipartite
        set of accepted edges rejects exactly that case. (The shipped version
        is analyze_claims._complete_linkage.)
        """
        ok = set(edges)
        clusters = [[i] for i in range(len(texts))]
        where = {i: i for i in range(len(texts))}
        for i, j in sorted(edges, key=lambda p: -SIM[p[0], p[1]]):
            ci, cj = where[i], where[j]
            if ci == cj:
                continue
            A, B = clusters[ci], clusters[cj]
            if all(((min(x, y), max(x, y)) in ok) for x in A for y in B):
                clusters[ci] = A + B
                for y in B:
                    where[y] = ci
                clusters[cj] = []
        return [c for c in clusters if c]

    print(f"\n{'strategy':<40}{'multi-acct':>10}{'x-pairs':>9}{'biggest':>9}{'clustered':>9}")
    print("-" * 77)
    for thr in (0.60, 0.65, 0.70, 0.75):
        e = [(i, j) for i, j in cand if SIM[i, j] >= thr]
        stats(components(e), f"cosine >= {thr:.2f} (components)")
    print("-" * 77)
    best = None
    for thr in (0.60, 0.65, 0.70):
        e = [(i, j) for i, j in cand if SIM[i, j] >= thr and verdict.get((i, j))]
        print()
        stats(components(e), f"judge >= {thr:.2f} + components")
        m = stats(complete_linkage(e), f"judge >= {thr:.2f} + complete linkage")
        if thr == 0.60:
            best = m

    print("\n=== judge@0.60 + complete linkage: multi-account clusters ===")
    for g in sorted(best, key=lambda g: -len({U[i] for i in g}))[:14]:
        accs = sorted({U[i] for i in g})
        print(f"  [{len(accs)} accounts, {len(g)} claims] {accs[:4]}")
        for i in g[:3]:
            print(f"      @{U[i]}: {texts[i][:88]}")


# ---------------------------------------------------------------- verify
def cmd_verify(a):
    import analyze_claims as AC
    per_video, items = _flat(json.load(open(a.claims, encoding="utf-8")))
    texts = [c for _, c in items]
    emb = AC._embed(texts, argparse.Namespace(embed_model="BAAI/bge-m3", backend=a.backend))
    sim = emb @ emb.T
    edges = [p for p, ok in _load_verdicts(a.cache).items() if ok and sim[p[0], p[1]] >= a.floor]
    print(f"{len(texts)} claims, {len(edges)} accepted edges\n")

    # the shipped merge, with the judge replaced by the cached verdicts
    AC._cluster = lambda t, args: (AC._complete_linkage(len(t), edges, sim), emb)
    merged = AC.merge_claims(per_video, argparse.Namespace(
        merge=True, embed_model="BAAI/bge-m3", backend=a.backend))
    multi = [c for c in merged if c["frequency"] > 1]
    print(f"groups: {len(merged)}   multi-account: {len(multi)}   "
          f"biggest: {max(c['n_mentions'] for c in merged)}")
    print("\n=== top multi-account clusters, with the medoid label ===")
    for c in multi[:10]:
        print(f"  [{c['frequency']} accounts] {c['claim']}")
        for v in c["variants"]:
            if v != c["claim"]:
                print(f"      ~ {v[:86]}")


# ---------------------------------------------------------------- clusters
def cmd_clusters(a):
    d = json.load(open(a.claims, encoding="utf-8"))
    groups = d["claims"]
    p = d.get("params", {})
    if a.merge_recall is not None:
        p = {**p, "merge_judge": True, "merge_recall": a.merge_recall}

    # which accounts said each exact claim, so a variant can be attributed
    who = collections.defaultdict(set)
    for v in d.get("per_video", []):
        for c in v.get("claims", []):
            if v.get("user"):
                who[c].add(v["user"])

    L = []
    w = L.append
    w("CLUSTERE DE AFIRMATII")
    w("=" * 78)
    w(f"sursa            : {a.source}")
    w(f"model / prompt   : {p.get('model')} / {p.get('prompt')}")
    w(f"videoclipuri     : {d.get('n_videos')}   conturi: {d.get('n_accounts')}")
    w(f"grupuri          : {len(groups)}")
    if p.get("merge_judge") or p.get("merge_recall"):
        w(f"metoda           : cosinus >= {p.get('merge_recall', 0.60)} ca filtru de recall, "
          f"apoi judecator LLM pe fiecare pereche")
        w(f"judecator        : {p.get('merge_judge_model') or p.get('model')}")
    else:
        w(f"metoda           : cosinus >= {p.get('sim_threshold')}, fara judecator")
    w("")
    w("'frecventa' = numarul de CONTURI distincte care sustin afirmatia, nu numarul")
    w("de repetari. Eticheta fiecarui grup este varianta cea mai scurta - de aceea")
    w("grupurile mari primesc etichete generice, care este chiar problema semnalata")
    w("in raport: componentele conexe inlantuie A-B-C prin afirmatii generice.")
    w("=" * 78)
    w("")
    for i, g in enumerate(groups, 1):
        variants = g.get("variants") or [g["claim"]]
        w(f"[{i:>3}] {g['claim']}")
        w(f"      conturi: {g['frequency']}   mentiuni: {g['n_mentions']}   "
          f"variante: {len(variants)}")
        w(f"      {', '.join('@' + u for u in g.get('accounts', []))}")
        w(f"      {'-' * 68}")
        for v in variants:
            tag = ", ".join("@" + u for u in sorted(who.get(v, []))) or "?"
            marker = "*" if v == g["claim"] else " "
            w(f"      {marker} {v}")
            w(f"          [{tag}]")
        w("")
    text = "\n".join(L)
    open(a.out, "w", encoding="utf-8").write(text)
    print(f"{len(groups)} groups -> {a.out}  ({len(text)} chars)")
    sizes = collections.Counter(len(g.get("variants") or [1]) for g in groups)
    print("  group sizes:", dict(sorted(sizes.items(), reverse=True)[:6]), "...")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"sweep": cmd_sweep, "verify": cmd_verify, "clusters": cmd_clusters}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--claims", default=str(common.REAL_RUN),
                       help="claims.json written by analyze_claims for a run")
    for name in ("sweep", "verify"):
        p = sub.choices[name]
        p.add_argument("--cache", default=str(common.MERGE_VERDICTS))
        p.add_argument("--floor", type=float, default=0.60, help="cosine recall floor")
        p.add_argument("--backend", default="gpu", help="analyze_claims embedding backend")
    sub.choices["sweep"].add_argument("--judge_model", default="google/gemma-4-12B-it")
    p = sub.choices["clusters"]
    p.add_argument("--out", default="clustere_afirmatii.txt")
    p.add_argument("--source", default="#dronagalati, 200 scraped / 99 usable transcripts")
    p.add_argument("--merge_recall", type=float, default=None,
                   help="override for runs written before params recorded it")
    a = ap.parse_args()
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()
