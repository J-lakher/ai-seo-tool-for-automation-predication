import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

def suggest_internal_links(pages_df: pd.DataFrame, focus_keywords):
    df = pages_df.dropna(subset=["url"]).copy()
    text = (df.get("content") or df.get("text") or df.get("body"))
    if text is None:
        df["text"] = df["title"].fillna("")
    else:
        df["text"] = text.fillna("") + " " + df["title"].fillna("")

    vec = TfidfVectorizer(stop_words="english", max_features=5000)
    X = vec.fit_transform(df["text"])
    sims = linear_kernel(X, X)

    rows=[]
    for i, src in df.iterrows():
        # pick top 3 similar different pages
        sim_idx = sims[i].argsort()[::-1]
        count=0
        for j in sim_idx:
            if j==i: continue
            tgt = df.iloc[j]
            anchor = ""
            for k in focus_keywords:
                if k.lower() in tgt["text"].lower():
                    anchor = k; break
            rows.append({"source": src["url"], "target": tgt["url"], "anchor": anchor})
            count+=1
            if count>=3: break
    out = pd.DataFrame(rows).drop_duplicates()
    return out
