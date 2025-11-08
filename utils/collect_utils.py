# utils/collect_utils.py
import re, html, time, requests
from functools import lru_cache
from urllib.parse import quote_plus, urlparse
import pandas as pd

try:
    from bs4 import BeautifulSoup
except Exception:
    BeautifulSoup = None

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
CTR_BY_POS = {1:28.5,2:15.7,3:11.0,4:8.0,5:7.2,6:5.1,7:4.0,8:3.2,9:2.8,10:2.5}

def _clean_text(html_text: str) -> str:
    if not html_text: return ""
    if BeautifulSoup is None:
        text = re.sub(r"<[^>]+>", " ", html_text)
        text = html.unescape(text)
        return re.sub(r"\s+", " ", text).strip()
    soup = BeautifulSoup(html_text, "html.parser")
    for t in soup(["script","style","noscript","iframe","svg"]): t.extract()
    text = soup.get_text(" ")
    text = html.unescape(text)
    return re.sub(r"\s+"," ",text).strip()

@lru_cache(maxsize=256)
def _fetch(url: str) -> str:
    try:
        r = requests.get(url, headers=UA, timeout=15)
        if 200 <= r.status_code < 300:
            return r.text
    except Exception:
        pass
    return ""

def _title_meta(html_text: str):
    if not html_text or BeautifulSoup is None: return "", ""
    soup = BeautifulSoup(html_text, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    md = soup.find("meta", attrs={"name":"description"})
    desc = md["content"].strip() if md and md.get("content") else ""
    return title, desc

def _external_links_count(html_text: str) -> int:
    if not html_text: return 0
    if BeautifulSoup is None:
        return len(re.findall(r"https?://", html_text))
    soup = BeautifulSoup(html_text, "html.parser")
    c = 0
    for a in soup.find_all("a", href=True):
        if a["href"].startswith("http"): c += 1
    return c

def _internal_links_count(html_text: str, base_domain: str) -> int:
    if not html_text or BeautifulSoup is None: return 0
    soup = BeautifulSoup(html_text, "html.parser")
    c = 0
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("/") or base_domain in href: c += 1
    return c

def _images_count(html_text: str) -> int:
    if not html_text: return 0
    if BeautifulSoup is None:
        return len(re.findall(r"<img\b", html_text, re.I))
    soup = BeautifulSoup(html_text, "html.parser")
    return len(soup.find_all("img"))

def _word_count_from_html(html_text: str) -> int:
    return len(_clean_text(html_text).split())

def _get_pagespeed_seconds(url: str, psi_key: str | None, fast_mode: bool) -> float:
    if fast_mode or not psi_key: return 2.5
    try:
        api="https://www.googleapis.com/pagespeedonline/v5/runPagespeed"
        r=requests.get(api, params={"url":url,"strategy":"desktop","key":psi_key}, headers=UA, timeout=20)
        j=r.json()
        lcp=j.get("lighthouseResult",{}).get("audits",{}).get("largest-contentful-paint",{}).get("numericValue")
        if lcp: return round(float(lcp)/1000,2)
    except Exception:
        pass
    return 2.5

def _serper_search(keyword: str, serper_key: str, gl="us", hl="en", num=10) -> list[dict]:
    url="https://google.serper.dev/search"
    h={"X-API-KEY":serper_key,"Content-Type":"application/json"}
    payload={"q":keyword,"gl":gl,"hl":hl}
    r=requests.post(url, json=payload, headers=h, timeout=20)
    r.raise_for_status()
    data=r.json()
    res=[]
    for it in data.get("organic",[])[:num]:
        if it.get("title") and it.get("link"):
            res.append({"title":it["title"],"link":it["link"]})
    return res

def _ddg_search(keyword: str, num=10) -> list[dict]:
    url=f"https://html.duckduckgo.com/html/?q={quote_plus(keyword)}&kl=us-en"
    r=requests.get(url, headers=UA, timeout=20); r.raise_for_status()
    html_txt=r.text
    res=[]
    if BeautifulSoup is not None:
        soup=BeautifulSoup(html_txt,"html.parser")
        for a in soup.select("a.result__a")[:num]:
            t=a.get_text(" ",strip=True); href=a.get("href")
            if t and href: res.append({"title":t,"link":href})
    return res

def guess_topic_from_html(html_text: str) -> str:
    title, desc = _title_meta(html_text)
    pool = (title + " " + desc + " " + _clean_text(html_text)[:600]).lower()
    tokens = [t for t in re.findall(r"[a-z0-9]+", pool) if len(t) > 2 and t not in {"http","https","class","div","span","false","true"}]
    if not tokens: return ""
    from collections import Counter
    common = [w for w,_ in Counter(tokens).most_common(200)]
    if len(common) >= 2:
        return f"{common[0]} {common[1]}".strip()
    return common[0]

def get_top_links_for_keyword(keyword: str, serper_key: str | None, top_n: int = 3) -> list[str]:
    links=[]
    if serper_key:
        try: links=[h["link"] for h in _serper_search(keyword, serper_key, num=top_n)]
        except Exception: links=[]
    if not links:
        try: links=[h["link"] for h in _ddg_search(keyword, num=top_n)]
        except Exception: links=[]
    return links[:top_n]

def build_dataset_from_keyword(
    keyword: str,
    serper_key: str | None = None,
    psi_key: str | None = None,
    gl: str = "us",
    hl: str = "en",
    top_n: int = 10,
    fast_mode: bool = True,
    **kwargs
) -> pd.DataFrame:
    # search
    results=[]
    if serper_key:
        try: results=_serper_search(keyword, serper_key, gl=gl, hl=hl, num=top_n)
        except Exception: results=[]
    if not results:
        results=_ddg_search(keyword, num=top_n)

    if not results:
        return pd.DataFrame()

    # rough KD from title match ratio
    titles=[r["title"] for r in results]
    ratio=sum(1 for t in titles if keyword.lower() in t.lower())/max(1,len(titles))
    kd_est=int(max(0, min(100, 30+ratio*50)))

    rows=[]
    for i, it in enumerate(results[:top_n], start=1):
        url=it["link"]; html_txt=_fetch(url)
        wc=_word_count_from_html(html_txt) if html_txt else 0
        ext=_external_links_count(html_txt) if html_txt else 0
        ps=_get_pagespeed_seconds(url, psi_key=psi_key, fast_mode=fast_mode)
        t, d = _title_meta(html_txt)
        rows.append({
            "word_count":wc,
            "backlinks":ext,
            "page_speed":ps,
            "keyword_difficulty":kd_est,
            "CTR":CTR_BY_POS.get(i,1.5),
            "ranking_position":i,
            "url":url,"title":t,"meta_description":d
        })
    return pd.DataFrame(rows)

def build_dataset_from_url(url: str, serper_key: str | None = None, psi_key: str | None = None, top_n: int = 3, fast_mode: bool = True):
    html_txt=_fetch(url)
    topic = guess_topic_from_html(html_txt) or urlparse(url).path.strip("/").replace("-"," ")
    topic = (topic or "target topic").strip()
    comp_links=[u for u in get_top_links_for_keyword(topic, serper_key, top_n) if u != url][:top_n]

    rows=[]; all_links=[url]+comp_links
    for i, link in enumerate(all_links, start=1):
        h=_fetch(link)
        wc=_word_count_from_html(h); ext=_external_links_count(h)
        dom=urlparse(link).netloc
        intr=_internal_links_count(h, dom); imgs=_images_count(h)
        t, d = _title_meta(h)
        ps=_get_pagespeed_seconds(link, psi_key=psi_key, fast_mode=fast_mode)
        rows.append({
            "ranking_position":i,"url":link,"title":t,"meta_description":d,
            "word_count":wc,"backlinks":ext,"internal_links":intr,"images":imgs,
            "page_speed":ps,"CTR":CTR_BY_POS.get(i,2.0),
            "keyword_difficulty": max(20, min(85, int(30+len(topic))))
        })
    return pd.DataFrame(rows), topic, comp_links

def fetch_page_stats(url: str, psi_key: str | None = None) -> dict:
    h=_fetch(url); dom=urlparse(url).netloc
    return {
        "url": url,
        "word_count": _word_count_from_html(h),
        "ext_links": _external_links_count(h),
        "int_links": _internal_links_count(h, dom),
        "images": _images_count(h),
        "page_speed": _get_pagespeed_seconds(url, psi_key=psi_key, fast_mode=True),
        "headings": {"h1":[], "h2":[], "h3":[]},
        "raw_html": h
    }
