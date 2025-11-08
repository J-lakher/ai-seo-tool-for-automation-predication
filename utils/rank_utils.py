import requests, datetime as dt, pandas as pd

def _serp_position(keyword, serper_key, gl="us", hl="en"):
    if not serper_key:
        return None, None
    try:
        r = requests.post("https://google.serper.dev/search",
                          headers={"X-API-KEY": serper_key, "Content-Type":"application/json"},
                          json={"q": keyword, "gl": gl, "hl": hl}, timeout=20)
        data = r.json()
        organic = data.get("organic", [])
        for i, item in enumerate(organic[:20], start=1):
            return i, item.get("link")
        return None, None
    except Exception:
        return None, None

def check_ranks_and_save(keywords, serper_key, db):
    today = dt.date.today().isoformat()
    rows=[]
    for kw in keywords:
        pos, url = _serp_position(kw, serper_key)
        if pos is None: continue
        rows.append({"day": today, "keyword": kw, "position": pos, "url": url})
    db.save_ranks(rows)
    return rows

def load_rank_history(db):
    return db.load_ranks()
