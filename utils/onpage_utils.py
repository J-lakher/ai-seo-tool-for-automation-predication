# utils/onpage_utils.py
from typing import Dict, List
import numpy as np

def summarize_competitors(kw: str, serps: Dict[str, List[str]], page_stats_func):
    # take top URLs for the keyword and measure page stats
    urls = serps.get(kw, [])[:5]
    rows = []
    for u in urls:
        try:
            s = page_stats_func(u)
            rows.append({
                "url": s["url"],
                "word_count": s["word_count"],
                "int_links": s["int_links"],
                "ext_links": s["ext_links"],
                "images": s["images"],
                "page_speed": s["page_speed"]
            })
        except Exception:
            pass
    return rows

def recommend_targets(rows: List[Dict]) -> Dict:
    if not rows:
        # sensible defaults
        return {
            "word_count": 1600,
            "internal_links": 20,
            "external_links": 8,
            "images": 6,
            "target_speed_sec": 2.5
        }
    wc = np.array([r["word_count"] for r in rows if r["word_count"]>0] or [1200])
    il = np.array([r["int_links"] for r in rows] or [10])
    el = np.array([r["ext_links"] for r in rows] or [5])
    im = np.array([r["images"] for r in rows] or [4])
    sp = np.array([r["page_speed"] for r in rows if r["page_speed"]>0] or [3.0])

    # beat top by 15%
    return {
        "word_count": int(np.percentile(wc, 75) * 1.15),
        "internal_links": int(np.percentile(il, 75) * 1.15),
        "external_links": int(np.percentile(el, 75) * 1.10),
        "images": int(np.percentile(im, 75) * 1.10),
        "target_speed_sec": round(float(np.percentile(sp, 25) * 0.9), 2)
    }

def build_surpass_outline(head_term: str, paa: List[str] | None = None) -> Dict:
    # simple surpass outline template you can adjust
    return {
        "h1": head_term,
        "sections": [
            {"h2": f"What is {head_term}?", "h3": ["Definition", "Why it matters"]},
            {"h2": "Table of contents", "h3": []},
            {"h2": f"How {head_term} works", "h3": ["Key concepts", "Common workflows"]},
            {"h2": f"{head_term} vs alternatives", "h3": ["Comparison", "When to use"]},
            {"h2": f"Best practices for {head_term}", "h3": ["Do's and don'ts"]},
            {"h2": "Getting started", "h3": ["Checklist", "Quick wins"]},
            {"h2": "Advanced tips", "h3": ["Case study", "Metrics and KPIs"]},
            {"h2": "FAQ", "h3": (paa or [])[:6]},
            {"h2": "Resources", "h3": ["Tools", "Courses", "Communities"]}
        ]
    }
