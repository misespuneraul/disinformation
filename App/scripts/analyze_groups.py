"""
Coordinated Behaviour Analysis System
- multi-layer network + CIB communities detection

Layers:
temporal: +-60 minutes window posting on the same hashtag
audio: common sound_id
content/semantic: similarity on the video transcriptions

"""
from __future__ import annotations

import itertools
from collections import defaultdict
from difflib import SequenceMatcher

# 1. Individual layers - each returns {(account_a, account_b): brute weight}

def build_temporal_edges(videos: list[dict], window_minutes: int = 60) -> dict:
    """
    Two users are conected if they posted on the SAME hashtag in the same +-60 minutes window.
    Weight = number of temporal co-appearances
    """

    window_seconds = window_minutes * 60
    by_hashtag = defaultdict(list)
    for v in videos:
        for h in v.get("hashtags", []):
            by_hashtag[h].append(v)

    edges = defaultdict(float)
    for tag_videos in by_hashtag.values():
        tag_videos = sorted(tag_videos, key=lambda v : v["posted_at"])
        n = len(tag_videos)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = tag_videos[i], tag_videos[j]
                if a["account"] == b["account"]:
                    continue
                dt = b["posted_at"] - a["posted_at"]
                if dt > window_seconds:
                    break # sorted by time - the rest have longer times
                key = tuple(sorted((a["account"], b["account"])))
                edges[key] += 1.0
    return dict(edges)

def build_audio_edges(videos: list[dict], u_max_cap: int = 50, u_max_fraction: float = 0.3) -> dict:
    """
    Reuse of the same sound_id by different users. Superior limit U_max = min(50, 0.3 * |U_total|)
    excludes popular sounds (music listened by a lot of people = coincidence, not coordination)
    """

    by_sound = defaultdict(set)
    for v in videos:
        sound_id = v.get("sound_id")
        if sound_id:
            by_sound[sound_id].add(v["account"])

    total_users = len({v["account"] for v in videos}) or 1
    u_max = min(u_max_cap, u_max_fraction * total_users)

    edges = defaultdict(float)
    for accounts in by_sound.values():
        if len(accounts) > u_max:
            continue # popular sound - not a coordination signal
        for a, b in itertools.combinations(sorted(accounts), 2):
            edges[(a, b)] += 1.0
    return dict(edges)

def build_semantic_edges(videos: list[dict], transcripts: dict[str, str], threshold: float = 0.42) -> dict:
    """
    Similarity on the videos transcriptions
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    account_text = defaultdict(list)
    for v in videos:
        t = transcripts.get(v["video_id"], "")
        if t.strip():
            account_text[v["account"]].append(t)

    accounts = sorted(account_text)
    if len(accounts) < 2:
        return {}

    corpus = [" ".join(account_text[a]) for a in accounts]
    vectorizer = TfidfVectorizer(max_features=4096)
    tfidf = vectorizer.fit_transform(corpus)
    sim = cosine_similarity(tfidf)

    edges = {}
    for i, j in itertools.combinations(range(len(accounts)), 2):
        score = float(sim[i, j])
        if score >= threshold:
            edges[(accounts[i], accounts[j])] = score
    return edges

LAYER_BUILDERS = {
    "temporal": lambda videos, transcripts: build_temporal_edges(videos),
    "audio": lambda videos, transcripts: build_audio_edges(videos),
    "semantic": lambda videos, transcripts: build_semantic_edges(videos, transcripts),
}

DEFAULT_LAYER_WEIGHTS = {
    "temporal": 0.30,
    "audio": 0.30,
    "semantic": 0.40,
}

# 2. Normalization + multi layer combination + pruning
def _normalize_weights(edges: dict) -> dict:
    """ Min-max normalization at [0, 1], per layer."""
    if not edges:
        return {}
    values = list(edges.values())
    lo, hi = min(values), max(values)
    if hi == lo:
        return {k: 1.0 for k in edges}
    return {k : (v - lo) / (hi - lo) for k, v in edges.items()}

def build_multilayer_network(
        videos: list[dict],
        transcripts: dict[str, str],
        layers = ("temporal", "audio", "semantic"),
        layer_weights: dict | None = None,
        prune_percentile: float = 85,
) -> dict:
    """
    Combines all layers into one weighted network: normalization [0, 1] per layer,
    combination with the weights, then pruning - only top edges are kept (100 - prune_percentile)%
    (by default top 15%).
    """

    weights = layer_weights or DEFAULT_LAYER_WEIGHTS

    combined = defaultdict(float)
    for layer in layers:
        builder = LAYER_BUILDERS.get(layer)
        if builder is None:
            continue
        raw_edges = builder(videos, transcripts)
        normalized = _normalize_weights(raw_edges)
        alpha = weights.get(layer, 0.0)
        for key, w in normalized.items():
            combined[key] += alpha * w

    if not combined:
        return {}

    import numpy as np
    values = list(combined.values())
    cutoff = float(np.percentile(values, prune_percentile))
    return {k : v for k, v in combined.items() if v >= cutoff}

# 3. Graph + Louvain + suspicion score

def build_graph(accounts: list[str], edges: dict):
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(accounts)

    for (a, b), w in edges.items():
        g.add_edge(a, b, weight=w)
    return g

def detect_communities_louvain(graph, resolution: float = 1.0, seed: int = 42):
    """ Louvain algorithm - greedy optimization"""
    import networkx as nx
    if graph.number_of_edges() == 0:
        return [{a} for a in graph.nodes()]
    return nx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)

def compute_suspicion_score(community_accounts, graph, videos: list[dict], window_minutes: int = 60) -> dict:
    """
    S = 0.35 * r(C) + 0.40 * s(C) + 0.25 * a(C)
    r(c) - intern density in the pruned network (35%)
    s(C) - post pairs proportion in +-60 min - the strongest CIB indicator (40%)
    a(C) - videos proportion with reused sound_id in the community (25 %)
    """

    import networkx as nx

    members = set(community_accounts)
    sub = graph.subgraph(members)
    rho = nx.density(sub) if len(members) > 1 else 0.0

    community_videos = [v for v in videos if v["account"] in members]
    window_seconds = window_minutes * 60

    sorted_videos = sorted(community_videos, key=lambda v: v["posted_at"])
    n_pairs = 0
    n_close_pairs = 0
    for i, j in itertools.combinations(range(len(sorted_videos)), 2):
        n_pairs += 1
        if abs(sorted_videos[j]["posted_at"] - sorted_videos[i]["posted_at"]) <= window_seconds:
            n_close_pairs += 1
    sigma = (n_close_pairs / n_pairs) if n_pairs else 0.0

    sound_counts = defaultdict(int)
    for v in community_videos:
        if v.get("sound_id"):
            sound_counts[v["sound_id"]] += 1
    n_reused = sum(1 for v in community_videos if v.get("sound_id") and sound_counts[v["sound_id"]] > 1)
    audio_ratio = (n_reused / len(community_videos)) if community_videos else 0.0

    score = 0.35 * rho + 0.40 * sigma + 0.25 * audio_ratio
    return {
        "score": round(score, 3),
        "density": round(rho, 3),
        "temporal_ratio": round(sigma, 3),
        "audio_reuse_ratio": round(audio_ratio, 3),
    }

def suspicion_level(score: float) -> str:
    if score >= 0.60:
        return "high"
    if score >= 0.35:
        return "medium"
    return "low"

def detect_communities(
    videos: list[dict],
    transcripts: dict[str, str],
    layers=("temporal", "audio", "semantic"),
    layer_weights: dict | None = None,
    min_size: int = 3,
    min_density: float = 0.30,
):
    """
    Complete pipeline: multilayer network -> Louvain -> filtration
    Returns (graph, communities_list), sorted descending by score
    """
    accounts = sorted({v["account"] for v in videos})
    edges = build_multilayer_network(videos, transcripts, layers=layers, layer_weights=layer_weights)
    graph = build_graph(accounts, edges)
    raw_communities = detect_communities_louvain(graph)

    communities = []
    for members in raw_communities:
        if len(members) < min_size:
            continue
        metrics = compute_suspicion_score(members, graph, videos)
        if metrics["density"] < min_density:
            continue
        communities.append({"accounts": sorted(members),
            "size": len(members),
            **metrics,
            "level": suspicion_level(metrics["score"]),
        })

    communities.sort(key=lambda c: -c["score"])
    return graph, communities

def to_frontend_json(graph, communities: list[dict]) -> dict:
    """ Format for frontend (renderNetwork/renderGroups in app.js)."""

    account_to_group = {}
    for idx, c in enumerate(communities):
        for a in c["accounts"]:
            account_to_group[a] = idx

    nodes = []
    for account in graph.nodes():
        group_idx = account_to_group.get(account)
        coordinated = group_idx is not None and communities[group_idx]["level"] in ("high", "medium")
        nodes.append({"id": account, "cluster": group_idx if group_idx is not None else -1, "coordinated": coordinated})

    edges = []
    for a, b in graph.edges():
        same_group = (
            account_to_group.get(a) is not None
            and account_to_group.get(a) == account_to_group.get(b)
        )
        edges.append({"source": a, "target": b, "coordinated": same_group})

    groups = [
        {
            "id": idx,
            "accounts": c["accounts"],
            "coordinated": c["level"] in ("high", "medium"),
            "size": c["size"],
            "suspicion_score": c["score"],
            "suspicion_level": c["level"],
            "density": c["density"],
            "temporal_ratio": c["temporal_ratio"],
            "audio_reuse_ratio": c["audio_reuse_ratio"],
        }
        for idx, c in enumerate(communities)
    ]

    return {"nodes": nodes, "edges": edges, "groups": groups}

import argparse
def main():
    parser = argparse.ArgumentParser(description="CIB Analysis: multilayer network")

