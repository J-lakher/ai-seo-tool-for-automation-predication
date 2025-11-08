import requests, re
from bs4 import BeautifulSoup
import pandas as pd

def _get(url):
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent":"Mozilla/5.0"})
        return r.text, r.status_code
    except Exception:
        return "", 0

def _psi_speed(url, psi_key):
    if not psi_key: return None
    try:
        api = "https://www.googleapis.com/pagespeedonline/v5/runPagespeed"
        r = requests.get(api, params={"url":url, "strategy":"mobile", "key":psi_key}, timeout=30)
        data = r.json()
        score = data.get("lighthouseResult",{}).get("categories",{}).get("performance",{}).get("score", None)
        fcp = data.get("lighthouseResult",{}).get("audits",{}).get("first-contentful-paint",{}).get("numericValue", None)
        return {"psi_score": score, "fcp_ms": fcp}
    except Exception:
        return None

def audit_url(url, psi_key=None):
    html, status = _get(url)
    soup = BeautifulSoup(html, "html.parser") if html else None
    title = soup.title.text.strip()[:120] if soup and soup.title else ""
    h1s = [h.get_text(strip=True) for h in (soup.find_all("h1") if soup else [])]
    imgs = soup.find_all("img") if soup else []
    alts_missing = sum(1 for i in imgs if not i.get("alt"))
    links = soup.find_all("a") if soup else []
    internal = sum(1 for a in links if a.get("href","").startswith("/"))
    external = len(links) - internal
    text_len = len(soup.get_text(" ", strip=True)) if soup else 0

    psi = _psi_speed(url, psi_key) if psi_key else None
    row = {
        "url": url,
        "status": status,
        "title_len": len(title),
        "h1_count": len(h1s),
        "img_alt_missing": alts_missing,
        "internal_links": internal,
        "external_links": external,
        "word_count": int(text_len/5),
    }
    if psi:
        row.update(psi)
    # Simple fix hints
    fixes = []
    if row["title_len"] == 0: fixes.append("Add <title>.")
    if row["h1_count"] != 1: fixes.append("Use one H1.")
    if row["img_alt_missing"] > 0: fixes.append("Add alt text to images.")
    if row.get("psi_score") is not None and row["psi_score"] < 0.6: fixes.append("Improve performance.")
    row["fixes"] = "; ".join(fixes)
    return row

def audit_url_batch(urls, psi_key=None):
    rows=[audit_url(u, psi_key) for u in urls]
    return pd.DataFrame(rows)
