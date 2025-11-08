# utils/nlp_utils.py  (drop-in replacement)
import re
from typing import List, Dict, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def _clean_kw(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().lower())
    s = re.sub(r"[^a-z0-9\s\-\+\/\&]", "", s)
    return s

def _dedupe_keep_order(seq: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in seq:
        k = _clean_kw(x)
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out

def _score_kw(kw: str, seed: str) -> float:
    words = kw.split()
    seed_ok = 1.0 if seed in kw else 0.0
    length = 1.0 - abs(len(words) - 3) / 5.0
    bad = 1.0 if any(w in kw for w in ["http", "www", "lorem", "ipsum", "class", "div"]) else 0.0
    return 2.0 * seed_ok + length - 1.5 * bad

def _fallback_templates(seed: str) -> List[str]:
    intents = ["what is", "how to", "benefits", "pros and cons", "best", "top", "guide", "tutorial",
               "checklist", "tools", "examples", "case study", "metrics", "pricing", "vs"]
    audiences = ["beginners", "professionals", "students", "small business"]
    usecases = ["for local", "for enterprise", "for ecommerce", "for startups"]
    out = []
    out += [f"{i} {seed}" for i in intents]
    out += [f"{seed} {i}" for i in intents]
    out += [f"{seed} for {a}" for a in audiences]
    out += [f"{seed} {u}" for u in usecases]
    out += [f"{seed} near me", f"{seed} 2025", f"{seed} checklist 2025", f"best {seed} tools"]
    return out

def keyword_expand(seed: str, min_suggestions: int = 16, serper_key: str | None = None) -> List[str]:
    seed = _clean_kw(seed)
    if not seed:
        return []

    candidates: List[str] = []

    if serper_key:
        try:
            import requests
            r = requests.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                json={"q": seed, "gl": "us", "hl": "en"},
                timeout=20
            )
            data = r.json()
            for it in data.get("relatedSearches", []):
                if it.get("query"):
                    candidates.append(it["query"])
            for it in data.get("peopleAlsoAsk", []):
                if it.get("question"):
                    candidates.append(it["question"])
        except Exception:
            pass

    candidates += _fallback_templates(seed)
    parts = [
        f"{seed} strategy", f"{seed} plan", f"{seed} basics", f"{seed} advanced",
        f"{seed} mistakes", f"{seed} best practices", f"{seed} vs alternatives"
    ]
    candidates += parts

    candidates = [_clean_kw(c) for c in candidates if c]
    candidates = [c for c in candidates if seed in c]
    candidates = [c for c in candidates if len(c) >= 3 and len(c.split()) <= 8]
    candidates = _dedupe_keep_order(candidates)
    scored = sorted(candidates, key=lambda x: _score_kw(x, seed), reverse=True)

    if len(scored) < min_suggestions:
        pad = [f"{seed} overview", f"{seed} step by step", f"{seed} for beginners", f"{seed} for advanced"]
        scored = _dedupe_keep_order(scored + pad)

    return scored[:max(min_suggestions, 1)]

def _vectorize(kws: List[str]):
    vec = TfidfVectorizer(ngram_range=(1, 3), stop_words="english", min_df=1)
    X = vec.fit_transform(kws)
    return X

def keyword_clustering(kws: List[str], n_clusters: int = 5, seed: int = 42) -> Dict[int, List[str]]:
    kws = _dedupe_keep_order([_clean_kw(k) for k in kws if k])
    if not kws:
        return {0: []}
    k = max(1, min(n_clusters, len(kws)))
    X = _vectorize(kws)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(X)
    groups: Dict[int, List[str]] = {}
    for kw, lab in zip(kws, labels):
        groups.setdefault(int(lab), []).append(kw)
    return groups

def keyword_clustering_auto(kws: List[str], kmin: int = 2, kmax: int = 8, seed: int = 42) -> Tuple[Dict[int, List[str]], int]:
    kws = _dedupe_keep_order([_clean_kw(k) for k in kws if k])
    if len(kws) <= 2:
        return {0: kws}, 1
    X = _vectorize(kws)
    best_k, best_score, best_labels = 2, -1.0, None
    for k in range(max(2, kmin), min(kmax, len(kws)) + 1):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        lab = km.fit_predict(X)
        try:
            s = silhouette_score(X, lab)
        except Exception:
            s = -1.0
        if s > best_score:
            best_k, best_score, best_labels = k, s, lab
    groups: Dict[int, List[str]] = {}
    for kw, lab in zip(kws, best_labels):
        groups.setdefault(int(lab), []).append(kw)
    return groups, best_k

def ctr_phrases_for(topic: str) -> List[str]:
    base = ["2025 guide", "step-by-step", "expert tips", "checklist", "comparison", "best practices", "quick wins"]
    if not topic:
        return base
    return [f"{topic} checklist", f"{topic} quick wins", f"{topic} best practices"] + base

def build_onpage_assets(keyword: str, ctr_phrase: str | None = None, targets: dict | None = None) -> dict:
    kw = _clean_kw(keyword)
    title = (kw[:52] + "…") if len(kw) > 55 else kw
    if ctr_phrase and ctr_phrase not in kw:
        meta = f"{kw} — {ctr_phrase}. Clear steps, key points, and actions."
    else:
        meta = f"{kw} — clear steps, key points, and actions."
    meta = meta[:155]
    slug = re.sub(r"[^a-z0-9\-]", "-", kw)[:55].strip("-")
    h1 = (kw[:72] + "…") if len(kw) > 75 else kw

    internal_links = targets.get("internal_links", 12) if targets else 12
    external_links = targets.get("external_links", 6) if targets else 6
    images = targets.get("images", 4) if targets else 4
    speed = targets.get("target_speed_sec", 2.5) if targets else 2.5
    cta = f"Get the {ctr_phrase}" if ctr_phrase else "Get the checklist"

    return {
        "meta_title": title,
        "meta_description": meta,
        "slug": slug,
        "h1": h1,
        "recommended_internal_links": internal_links,
        "recommended_external_links": external_links,
        "recommended_images": images,
        "target_speed_sec": speed,
        "cta": cta,
    }

def generate_outline(main_kw: str, support_kws: List[str]) -> dict:
    topic = _clean_kw(main_kw) or "topic"
    return {
        "h1": topic,
        "sections": [
            {"h2": f"What is {topic}?", "h3": ["Definition", "Why it matters"]},
            {"h2": "Table of contents", "h3": []},
            {"h2": f"How {topic} works", "h3": ["Key concepts", "Common workflows"]},
            {"h2": f"{topic} vs alternatives", "h3": ["Comparison", "When to use"]},
            {"h2": f"{topic} best practices", "h3": ["Do’s and don’ts"]},
            {"h2": f"Getting started with {topic}", "h3": ["Checklist", "Quick wins"]},
            {"h2": f"Advanced {topic}", "h3": ["Case study", "Metrics and KPIs"]},
            {"h2": "Resources", "h3": ["Tools", "Courses", "Communities"]},
        ]
    }

# legacy stubs you import elsewhere
def meta_description_fallback(title, keyword=None, max_chars=160):
    text = f"{title} — clear steps, key points, and actions."
    if keyword and keyword.lower() not in text.lower():
        text = f"{title} — {keyword}. Clear steps, key points, and actions."
    return text[:max_chars]

def meta_description_openai(title, api_key, model="gpt-4o-mini", max_chars=160):
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        prompt = f"Write an SEO meta description under {max_chars} characters for: {title}. Keep it concise and clear."
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}]
        )
        content = resp.choices[0].message.content.strip()
        return content[:max_chars] if content else meta_description_fallback(title, None, max_chars)
    except Exception:
        return meta_description_fallback(title, None, max_chars)
