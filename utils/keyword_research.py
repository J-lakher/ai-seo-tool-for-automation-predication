import random, requests
from typing import List

def serp_keyword_research(seed: str, serper_key: str, gl: str, hl: str, max_kw: int = 50):
    if not serper_key:
        # Offline fallback with synthetic data
        base = [seed, f"{seed} guide", f"{seed} tools", f"what is {seed}", f"{seed} for beginners",
                f"best {seed} 2025", f"{seed} checklist", f"{seed} vs ppc", f"{seed} audit", f"{seed} course"]
        out=[]
        for k in base[:max_kw]:
            out.append({
                "keyword": k,
                "volume": random.randint(50, 12000),
                "cpc": round(random.uniform(0.1, 8.0),2),
                "difficulty": random.randint(10, 80),
                "serp_title": ""
            })
        return out

    # Real SERP suggestions via Serper (search + related)
    headers = {"X-API-KEY": serper_key, "Content-Type":"application/json"}
    all_terms = set([seed])
    try:
        r = requests.post("https://google.serper.dev/search",
                          headers=headers,
                          json={"q": seed, "gl": gl, "hl": hl}, timeout=20)
        data = r.json()
        for it in data.get("relatedSearches", []):
            term = it.get("query","").strip()
            if term: all_terms.add(term)
        for it in data.get("peopleAlsoAsk", []):
            q = it.get("question","").strip()
            if q: all_terms.add(q.lower().rstrip("?"))
    except Exception:
        pass

    out=[]
    for k in list(all_terms)[:max_kw]:
        # Heuristic scores if no paid volume API
        vol = max(50, int(1000 + 300*len(k) % 8000))
        cpc = round(0.2 + (len(k)%15)*0.35, 2)
        diff = min(95, 10 + (len(k)%70))
        out.append({"keyword": k, "volume": vol, "cpc": cpc, "difficulty": diff, "serp_title": ""})
    return out
