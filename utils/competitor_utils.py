from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

STOP = set("""
a an the of for to in on with from by and or as is are be this that your you our
""".split())

def extract_top_keywords(texts:list[str], top_k:int=40)->list[str]:
    docs=[t.lower() for t in texts if isinstance(t,str) and t]
    if not docs: return []
    tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1,2), stop_words="english")
    X = tfidf.fit_transform(docs)
    scores = X.sum(axis=0).A1
    feats = tfidf.get_feature_names_out()
    pairs = sorted(zip(feats, scores), key=lambda x: x[1], reverse=True)
    out=[]
    for w,_ in pairs:
        if w in STOP: continue
        out.append(w)
        if len(out)>=top_k: break
    return out

def recommend_onpage_targets(stats_df: pd.DataFrame)->dict:
    avg_wc = int(stats_df["word_count"].mean())
    avg_int = int(stats_df["internal_links"].mean())
    avg_ext = int(stats_df["external_links"].mean())
    avg_img = int(stats_df["images"].mean())
    avg_ps = float(stats_df["page_speed"].mean())
    return {
        "word_count": int(round(avg_wc*1.15)),
        "internal_links": max(5, int(round(avg_int*1.2))),
        "external_links": max(3, int(round(avg_ext*0.9))),
        "images": max(3, int(round(avg_img*1.2))),
        "target_speed_sec": max(1.2, round(avg_ps*0.85,2))
    }

def build_outline(main_kw:str, support_kws:list[str], h2_n:int=6, h3_per_h2:int=2)->dict:
    h1 = main_kw.strip().capitalize()
    h2s = [s.capitalize() for s in support_kws[:h2_n]]
    outline=[]
    for h2 in h2s:
        outline.append({"h2": h2, "h3":[f"{h2} basics", f"{h2} best practices"][:h3_per_h2]})
    return {"h1": h1, "sections": outline}
