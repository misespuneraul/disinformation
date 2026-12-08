#!/usr/bin/env python3
"""Bridge the downloaded/transcribed records into one frontend result JSON."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import analyze_claims
import analyze_groups


def load_records(input_dir: Path) -> list[dict]:
    records = []
    for path in sorted(input_dir.glob("*_transcriptions.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot read {path}: {exc}") from exc
        if not isinstance(data, list):
            raise RuntimeError(f"expected a JSON array in {path}")
        records.extend(x for x in data if isinstance(x, dict))
    # A video can appear under multiple searched hashtags. De-duplicate it
    # preferring the record with a real transcript. Do this AFTER reading all
    # hashtag files; returning inside the loop would silently ignore every file
    # after the first one.
    unique = {}
    for r in records:
        vid = str(r.get("video_id") or "")
        if not vid:
            continue
        if vid not in unique or (not unique[vid].get("transcription") and r.get("transcription")):
            unique[vid] = r
    return list(unique.values())


def to_analysis_video(records: list[dict]) -> tuple[list[dict], dict[str, str]]:
    videos, transcripts = [], {}
    for r in records:
        account = r.get("user")
        if not account:
            continue
        vid = str(r.get("video_id"))
        posted_at = parse_date(r.get("creation_date"))
        if posted_at is None:
            continue
        tags = r.get("hashtags") or []
        scraped = r.get("scraped_hashtag")
        if scraped and scraped not in tags:
            tags = [*tags, scraped]
        videos.append({
            "video_id": vid,
            "account": str(account),
            "posted_at": posted_at,
            "hashtags": [str(h).lstrip("#").lower() for h in tags if h],
            "sound_id": str(r["sound_id"]) if r.get("sound_id") else None,
        })

        transcripts[vid] = str(r.get("transcription") or "")
    return videos, transcripts

def parse_date(value):
    if isinstance(value, (int, float)):
        return float(value)
    if not value:
        return None
    text = str(value).strip()
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        try:
            return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            return None


def build_claim_args(args, records):
    # analyze_claims.load_records expects files, so use the already-normalized
    # records through a temporary in-memory adapter instead of re-reading them.
    class A: pass
    a = A()
    a.max_chars = args.max_chars
    a.top_k_claims = args.top_k_claims
    a.max_new_tokens = args.max_new_tokens
    a.embed_model = args.embed_model
    a.device = args.device
    a.sim_threshold = args.sim_threshold
    return a


def run_claims(records, args):
    usable = [r for r in records if r.get("user") and len(str(r.get("transcription") or "").strip()) >= args.min_transcript_chars]
    if not usable:
        return []
    claim_args = build_claim_args(args, usable)
    runner = analyze_claims.load_llm(args.model, args.device)
    per_video = analyze_claims.extract_claims(usable, runner, claim_args)
    return analyze_claims.merge_claims(per_video, claim_args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--network-types", default="temporal,audio,semantic")
    ap.add_argument("--accounts", default="all")
    ap.add_argument("--top-k-claims", type=int, default=5)
    ap.add_argument("--model", default="OpenLLM-Ro/RoGemma3-4B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--sim-threshold", type=float, default=.75)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--min-transcript-chars", type=int, default=40)
    args = ap.parse_args()

    records = load_records(args.input_dir)
    videos, transcripts = to_analysis_video(records)
    layers = tuple(dict.fromkeys("semantic" if x.strip() == "content" else x.strip()
                                    for x in args.network_types.split(",") if x.strip()))
    allowed = {"temporal", "audio", "semantic"}
    layers = tuple(x for x in layers if x in allowed)
    if not layers:
        raise RuntimeError("no valid network layers selected")

    accounts = sorted({v["account"] for v in videos})
    if args.accounts != "all":
        wanted = {x.strip() for x in args.accounts.split(",") if x.strip()}
        videos = [v for v in videos if v["account"] in wanted]
        accounts = sorted(wanted.intersection(accounts))

    edges = analyze_groups.build_multilayer_network(videos, transcripts, layers=layers)
    graph = analyze_groups.build_graph(accounts, edges)
    communities_raw = analyze_groups.detect_communities_louvain(graph)
    communities = []
    for members in communities_raw:
        if len(members) < 3:
            continue
        metrics = analyze_groups.compute_suspicion_score(members, graph, videos)
        # Do not throw away a community just because pruning made its density
        # slightly lower; the frontend should show the evidence it found.
        if metrics["density"] <= 0:
            continue
        communities.append({"accounts": sorted(members), "size": len(members), **metrics,
                            "level": analyze_groups.suspicion_level(metrics["score"])})
    communities.sort(key=lambda x: (-x["score"], x["accounts"]))
    
    claims = run_claims(records, args) if records else []
    frontend = analyze_groups.to_frontend_json(graph, communities)

    result = {
    "network": {
        "nodes": frontend["nodes"],
        "edges": frontend["edges"],
    },
    "groups": frontend["groups"],
    "claims": claims,
    "n_videos": len({v["video_id"] for v in videos}),
    "n_accounts": len(accounts),
    "meta": {
        "network_types": list(layers),
        "records": len(records),
    },
}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}: {result['n_videos']} videos, {result['n_accounts']} accounts, {len(result['groups'])} groups")


if __name__ == "__main__":
    main()

