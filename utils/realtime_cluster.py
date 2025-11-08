# utils/realtime_cluster.py
import inspect
import math
import re
from typing import List, Dict, Any

import requests
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances

# -------- small helpers --------
def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s

def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        xx = x.lower().strip()
        if not xx or xx in seen:
            continue
        seen.add(xx)
        out.append(_clean(x))
    return out

def _serper_search(q: str, key: str, gl: str, hl: str) -> Dict[str, Any]:
    r = requests.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": key, "Content-Type": "application/json"},
        json={"q": q, "gl": gl, "hl": hl},
        timeout=20,
    )
    r.raise_for_status()
    return r.json()

def _harvest_candidates(seed: str, res: Dict[str, Any], max_kws: int) -> List[str]:
    out = []

    # related searches
    for it in res.get("relatedSearches", []):
        q = it.get("query")
        if q:
            out.append(q)

    # PAA
    for it in res.get("peopleAlsoAsk", []):
        q = it.get("question")
        if q:
            out.append(q)

    # organic titles
    for it in res.get("organic", []):
        t = it.get("title") or ""
        t = re.sub(r"[\|\-–—:]+", " ", t)
        t = _clean(t)
        if t:
            out.append(t)

    # Cap, dedupe, keep seed first
    out = _dedupe_keep_order(out)
    if seed and seed.lower() not in [o.lower() for o in out]:
        out.insert(0, seed)

    return out[:max_kws]

def _template_expand(seed: str, need: int) -> List[str]:
    seed = seed.strip()
    audiences = ["beginners", "professionals", "students", "women", "men"]
    intents = ["best", "guide", "checklist", "examples", "tools", "tutorial"]
    actions = ["how to", "what is", "benefits", "cost", "price", "comparison"]
    geos = ["near me", "US", "UK", "India", "Nepal"]
    variants = []
    variants += [f"{seed} for {a}" for a in audiences]
    variants += [f"{i} {seed}" for i in intents]
    variants += [f"{a} {seed}" for a in actions]
    variants += [f"{seed} {g}" for g in geos]
    variants += [f"best {seed} tools", f"{seed} checklist", f"{seed} examples"]
    return _dedupe_keep_order([seed] + variants)[:need]

def _agglo_precomputed(D: np.ndarray, threshold: float = 0.35) -> np.ndarray:
    # sklearn 1.4+ uses 'metric'; older uses 'affinity'
    kwargs = dict(distance_threshold=threshold, n_clusters=None, linkage="average")
    sig = inspect.signature(AgglomerativeClustering.__init__)
    if "metric" in sig.parameters:
        kwargs["metric"] = "precomputed"
    else:
        kwargs["affinity"] = "precomputed"
    if "compute_full_tree" in sig.parameters:
        kwargs["compute_full_tree"] = True
    model = AgglomerativeClustering(**kwargs)
    return model.fit_predict(D)

def _auto_cluster(texts: List[str]) -> Dict[int, List[str]]:
    texts = [t for t in texts if t]
    if len(texts) == 1:
        return {0: texts}

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X = vec.fit_transform(texts)
    # cosine distance (1 - cosine similarity)
    D = pairwise_distances(X, metric="cosine")

    n = len(texts)
    if n <= 6:
        # very small, use KMeans with k=2 or n//2
        k = max(2, min(3, n))
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
    else:
        try:
            labels = _agglo_precomputed(D, threshold=0.35)
            # sometimes agglomerative returns all in one cluster; force k when needed
            if len(set(labels)) == 1:
                k = max(2, min(8, n // 5))
                km = KMeans(n_clusters=k, n_init=10, random_state=42)
                labels = km.fit_predict(X)
        except Exception:
            k = max(2, min(8, n // 5))
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = km.fit_predict(X)

    groups: Dict[int, List[str]] = {}
    for t, lab in zip(texts, labels):
        groups.setdefault(int(lab), []).append(t)
    return groups

def realtime_cluster(
    keywords: List[str] | str,
    serper_key: str,
    gl: str = "us",
    hl: str = "en",
    max_kws: int = 40,
) -> Dict[str, Any] | None:
    """
    Returns:
      {
        "clusters": [{"head": "...", "members": [...]}, ...],
        "serps": { "term": {"top_urls": [...]} }
      }
    """
    if isinstance(keywords, str):
        seeds = [keywords.strip()]
    else:
        seeds = [k.strip() for k in keywords if k and k.strip()]

    if not seeds:
        return None

    # collect candidates from SERP for the first seed (fast)
    candidates: List[str] = []
    serps: Dict[str, Any] = {}

    try:
        res = _serper_search(seeds[0], serper_key, gl, hl)
        cands = _harvest_candidates(seeds[0], res, max_kws)
        candidates.extend(cands)

        # store URLs for later on-page targets
        top_urls = [it.get("link") for it in res.get("organic", []) if it.get("link")]
        serps[seeds[0]] = {"top_urls": top_urls[:10]}
    except Exception:
        # ignore network errors, will fallback
        pass

    # fallback if nothing from SERP
    if len(candidates) == 0:
        # still guarantee output
        candidates = _template_expand(seeds[0], max_kws)

    # cluster
    groups_idx = _auto_cluster(candidates)

    # label cluster heads = shortest member that contains seed or highest length/centrality heuristic
    clusters_out = []
    for cid, members in groups_idx.items():
        # simple head term: the member with minimal length that contains seed, else the shortest
        seed = seeds[0].lower()
        containing = [m for m in members if seed in m.lower()]
        head = min(containing, key=len) if containing else min(members, key=len)
        clusters_out.append({"head": head, "members": members})

    return {"clusters": clusters_out, "serps": serps}
