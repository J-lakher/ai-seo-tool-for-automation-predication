# app.py
import os, json, re, pickle
from datetime import datetime
from typing import List, Dict, Tuple
from collections import Counter, defaultdict

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# sklearn (used for clustering / TF-IDF)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances
from sklearn.cluster import AgglomerativeClustering
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

# ---------------- local utils (must exist under utils/*) ----------------
from utils.storage import DB, ensure_db
from utils.keyword_research import serp_keyword_research
from utils.gsc_ga import load_gsc_csv, load_ga4_csv
from utils.audit_utils import audit_url_batch
from utils.backlink_utils import backlink_gap_from_csv
from utils.brief_writer import build_content_brief, ai_write_article
from utils.internal_links import suggest_internal_links
from utils.authority_utils import build_topic_graph, draw_topic_graph
from utils.rank_utils import check_ranks_and_save, load_rank_history
from utils.decay_utils import find_content_decay
from utils.collect_utils import build_dataset_from_keyword, build_dataset_from_url, fetch_page_stats
from utils.competitor_utils import extract_top_keywords, recommend_onpage_targets
from utils.data_utils import generate_synthetic_seo, preprocess, split_data
from utils.model_utils import train_random_forest, train_xgboost, evaluate, feature_importance
from utils.serp_utils import serper_search
from utils.survey_utils import summarize_survey

# --------------- Streamlit base ---------------
st.set_page_config(page_title="AI SEO Suite", layout="wide")
st.sidebar.title("AI SEO Suite")
st.sidebar.caption("Automation and prediction")

OPENAI_KEY = st.sidebar.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY",""))
SERPER_KEY = st.sidebar.text_input("Serper.dev Key", type="password")
PSI_KEY    = st.sidebar.text_input("PageSpeed Insights Key", type="password")

ensure_db()
db = DB()
st.sidebar.markdown("---")
proj_name = st.sidebar.text_input("Active project", value=db.get_or_create_default_project())
if st.sidebar.button("Save / switch project"):
    db.set_active_project(proj_name)
st.sidebar.write(f"Active: {db.active_project}")

pages = [
    "Home","Projects","Dataset","Train & Evaluate","Feature Importance",
    "Keyword Research","Keyword Lab","Integrations GSC + GA4","Page Audit",
    "Backlinks Gap","Competitor Analyzer","Brief + Writer","Internal Links",
    "Topical Authority","Rank Tracker","Decay Alerts","Predict Ranking",
    "Scenario Comparison","Survey Analysis","Prediction Logs","Export"
]
page = st.sidebar.radio("Pages", pages, index=0)

# --------------- session state ---------------
ss = st.session_state
defaults = {
    "df":None,"X":None,"y":None,"scaler":None,
    "X_train":None,"X_test":None,"y_train":None,"y_test":None,
    "rf":None,"xgb":None,"prediction_log":[],
    "primary_kw":None,"competitor_urls":[],
    "clusters_kw":None,            # [{'label': 'email marketing basics', 'members': [...]}, ...]
    "selected_cluster_terms":[],   # chosen keywords from UI
    "assets_df":None,
    "targets":None,                # {'word_count':..., 'internal_links':...}
    "sample_urls":[],              # top SERP urls used
    "outline":None,                # [{'h2':..., 'h3':[...]}...]
}
for k,v in defaults.items():
    if k not in ss: ss[k]=v

# --------------- helpers ---------------
def _plot_scatter(y_true, y_pred, title):
    fig, ax = plt.subplots()
    ax.scatter(y_true, y_pred)
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); ax.set_title(title)
    st.pyplot(fig)

def _keyword_contexts()->List[str]:
    out=[]
    if ss.primary_kw: out.append(ss.primary_kw)
    out += [t for t in ss.selected_cluster_terms if t not in out]
    return out or ["-"]

STOPWORDS = set("""
a an the and or for with of in to from on by vs how why what which who where when your you we our their its is are be
about guide list best top complete everything ultimate step steps beginners learn get free cheap under near review
""".split())

BAN_H2 = {"in this article","contents","table of contents","tl;dr","tip","tips","learn more","conclusion","resources","additional resources"}

def normalize_term(s:str)->str:
    s = re.sub(r"[^a-z0-9\s\-]", " ", s.lower()).strip()
    s = re.sub(r"\s+", " ", s)
    toks = [t for t in s.split() if t not in STOPWORDS and len(t)>2]
    return " ".join(toks)

def extract_terms_from_serp(serp_json:dict, max_terms:int=80)->Tuple[List[str], List[str]]:
    terms=set()
    sample_urls=[]
    for item in serp_json.get("organic",[])[:10]:
        t = normalize_term(item.get("title",""))
        d = normalize_term(item.get("snippet",""))
        for chunk in (t+" "+d).split():
            # accumulate meaningful ngrams later via simple join windows
            pass
        # harvest nounish phrases via simple split on separators
        for phrase in re.split(r"[|,:/>\-–]+", item.get("title","")):
            phrase = normalize_term(phrase)
            if phrase and phrase not in STOPWORDS and len(phrase.split())<=6:
                terms.add(phrase)
        if item.get("link"): sample_urls.append(item["link"])
    for q in serp_json.get("relatedSearches",[]):
        terms.add(normalize_term(q))
    for qa in serp_json.get("peopleAlsoAsk",[]):
        terms.add(normalize_term(qa.get("question","")))
    # prune empties and overly short tokens
    terms = [t for t in terms if t and len(t.replace(" ",""))>=4]
    # keep most informative (longer first)
    terms = sorted(terms, key=lambda x:(-len(x), x))[:max_terms]
    return terms, sample_urls

def tfidf_agglom_clusters(terms:List[str], min_k:int=3, max_k:int=10)->List[Dict]:
    if len(terms)<=min_k:
        return [{"label": terms[0] if terms else "cluster", "members": terms}]
    vect = TfidfVectorizer(ngram_range=(1,3), min_df=1)
    X = vect.fit_transform(terms)
    X = Normalizer(copy=False).fit_transform(X)
    D = cosine_distances(X)
    # try K by silhouette approximation (cheap heuristic)
    best_labels=None; best_score=-1; best_k=None
    for k in range(min_k, min(max_k, len(terms))+1):
        lab = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(D)
        # proxy score: average intra-cluster similarity
        sc=0.0; cnt=0
        for g in set(lab):
            idx=np.where(lab==g)[0]
            if len(idx)>=2:
                sim=1-D[np.ix_(idx,idx)]
                sc+=sim[np.triu_indices_from(sim,1)].mean()
                cnt+=1
        score = sc/max(cnt,1)
        if score>best_score:
            best_score=score; best_labels=lab; best_k=k
    labels = best_labels if best_labels is not None else AgglomerativeClustering(n_clusters=min_k, metric="precomputed", linkage="average").fit_predict(D)
    groups=defaultdict(list)
    for term,l in zip(terms, labels):
        groups[int(l)].append(term)
    # choose label as longest common-ish term or simply the highest TF-IDF length
    clusters=[]
    for gid, members in groups.items():
        head=max(members, key=lambda x:len(x))
        clusters.append({"label": head, "members": sorted(set(members), key=lambda x:(-len(x),x))})
    clusters=sorted(clusters, key=lambda c:c["label"])
    return clusters

def summarize_competitors_basic(urls:List[str])->pd.DataFrame:
    rows=[]
    for u in urls[:8]:
        try:
            stats = fetch_page_stats(u, psi_key=PSI_KEY if PSI_KEY else None)
            rows.append({
                "url":u,
                "domain":u.split("/")[2],
                "word_count": stats.get("word_count",0),
                "internal_links": stats.get("int_links",0),
                "external_links": stats.get("ext_links",0),
                "images": stats.get("images",0),
                "page_speed": stats.get("page_speed",0.0),
                "raw_html": stats.get("raw_html","")
            })
        except Exception:
            continue
    return pd.DataFrame(rows)

def derive_targets_from_comp(df:pd.DataFrame)->Dict:
    if df is None or len(df)==0:
        return {"word_count":1400,"internal_links":8,"external_links":5,"images":5,"target_speed_sec":2.5}
    def _med(col, default):
        try:
            return int(np.nanmedian(df[col].astype(float).values))
        except Exception:
            return default
    def _medf(col, default):
        try:
            return float(np.nanmedian(df[col].astype(float).values))
        except Exception:
            return default
    return {
        "word_count": max(1000, _med("word_count", 1400)),
        "internal_links": max(4, _med("internal_links", 8)),
        "external_links": max(3, _med("external_links", 5)),
        "images": max(3, _med("images", 5)),
        "target_speed_sec": max(1.5, round(_medf("page_speed", 2.5), 2))
    }

def extract_headings(html:str)->Tuple[List[str], List[str]]:
    # very light parser to avoid extra deps; works well enough
    if not html: return [], []
    # normalize
    html = re.sub(r"(?is)<script.*?>.*?</script>", " ", html)
    html = re.sub(r"(?is)<style.*?>.*?</style>", " ", html)
    # capture H2/H3 text
    h2 = [re.sub(r"\s+"," ",re.sub(r"<.*?>","",m)).strip() for m in re.findall(r"(?is)<h2[^>]*>(.*?)</h2>", html)]
    h3 = [re.sub(r"\s+"," ",re.sub(r"<.*?>","",m)).strip() for m in re.findall(r"(?is)<h3[^>]*>(.*?)</h3>", html)]
    return h2, h3

def clean_heading(s:str)->str:
    s = re.sub(r"[\u200b\-\–\|▶•·•»«→]+"," ", s).strip()
    s = re.sub(r"\s+"," ", s)
    s_low = s.lower()
    if s_low in BAN_H2: return ""
    if len(s_low)<3: return ""
    return s

def merge_competitor_outline(urls:List[str])->List[Dict]:
    all_h2=[]; h2_to_h3=defaultdict(list)
    for u in urls[:8]:
        try:
            stats = fetch_page_stats(u, psi_key=PSI_KEY if PSI_KEY else None)
            h2, h3 = extract_headings(stats.get("raw_html",""))
            h2=[clean_heading(x) for x in h2 if clean_heading(x)]
            h3=[clean_heading(x) for x in h3 if clean_heading(x)]
            all_h2.extend(h2)
            # naive pairing: push all h3 under previous h2 if exists
            cur=None
            for tag in re.findall(r"(?is)<h[23][^>]*>.*?</h[23]>", stats.get("raw_html","")):
                is_h2 = bool(re.match(r"(?is)<h2", tag))
                txt = clean_heading(re.sub(r"\s+"," ",re.sub(r"<.*?>","",tag)).strip())
                if not txt: continue
                if is_h2:
                    cur = txt
                    if cur not in h2_to_h3: h2_to_h3[cur]=[]
                else:
                    if cur: h2_to_h3[cur].append(txt)
        except Exception:
            continue
    # rank H2 by frequency across competitors
    counts = Counter([h for h in all_h2 if h.lower() not in BAN_H2])
    best = [h for h,_ in counts.most_common(12)]
    outline=[]
    for h in best:
        sub = h2_to_h3.get(h, [])
        # dedup small noisy subheads
        seen=set(); sub_clean=[]
        for s in sub:
            key=s.lower()
            if key not in seen and len(s)>3 and key not in BAN_H2:
                sub_clean.append(s); seen.add(key)
            if len(sub_clean)>=6: break
        outline.append({"h2": h, "h3": sub_clean})
    # ensure at least 5 sections
    if len(outline)<5:
        outline += [{"h2":"FAQs","h3":[]}]
    return outline[:12]

def ensure_outline_list(outline_obj)->List[Dict]:
    # guarantee the format required by ai_write_article
    if isinstance(outline_obj, list) and all(isinstance(x, dict) and "h2" in x for x in outline_obj):
        return outline_obj
    # fallback
    return [{"h2":"Introduction","h3":[]},{"h2":"Key points","h3":[]},{"h2":"FAQ","h3":[]}]

# --------------- 1) Home ---------------
if page == "Home":
    st.header("Home")
    c1,c2,c3 = st.columns(3)
    with c1: st.metric("Dataset rows", 0 if ss.df is None else len(ss.df))
    with c2: st.metric("Model trained", "Yes" if (ss.rf is not None or ss.xgb is not None) else "No")
    with c3: st.metric("Keyword contexts", len(_keyword_contexts()) if (ss.primary_kw or ss.selected_cluster_terms) else 0)
    if ss.primary_kw: st.info(f"Primary keyword: {ss.primary_kw}")

# --------------- 2) Projects ---------------
elif page == "Projects":
    st.header("Projects")
    c1,c2 = st.columns(2)
    with c1:
        st.subheader("Create project")
        new_p = st.text_input("Name", value="")
        if st.button("Create"):
            if new_p.strip():
                db.create_project(new_p.strip()); st.success("Created.")
    with c2:
        st.subheader("All projects")
        st.dataframe(pd.DataFrame({"project": db.list_projects()}))
    st.subheader("Data overview"); st.json(db.project_overview())

# --------------- 3) Dataset ---------------
elif page == "Dataset":
    st.header("Dataset")
    tabs = st.tabs(["Generate synthetic","Upload CSV","Auto from keyword","From URL"])
    with tabs[0]:
        n = st.number_input("Rows", 200, 5000, 1000, 100)
        if st.button("Generate synthetic"):
            ss.df = generate_synthetic_seo(n=n, seed=42)
            st.success(f"Generated {len(ss.df)} rows."); st.dataframe(ss.df.head(10))
    with tabs[1]:
        st.caption("Columns: word_count, backlinks, page_speed, keyword_difficulty, CTR, ranking_position")
        upl = st.file_uploader("Upload seo_data.csv", type=["csv"])
        if upl is not None:
            ss.df = pd.read_csv(upl); st.success(f"Loaded {len(ss.df)} rows."); st.dataframe(ss.df.head(10))
    with tabs[2]:
        kw = st.text_input("Target keyword", value=ss.primary_kw or "SEO")
        gl = st.text_input("Country code (gl)", value="us")
        hl = st.text_input("Language code (hl)", value="en")
        top_n = st.number_input("Top results", 5, 20, 10, 1)
        fast = st.checkbox("Fast mode", True)
        if st.button("Build dataset from live SERP"):
            df = build_dataset_from_keyword(keyword=kw, serper_key=SERPER_KEY if SERPER_KEY else None,
                                            psi_key=PSI_KEY if PSI_KEY else None, gl=gl, hl=hl,
                                            top_n=int(top_n), fast_mode=fast)
            if df is None or len(df)==0:
                st.error("No rows. Try a different keyword or key.")
            else:
                ss.df = df; ss.primary_kw = kw.strip()
                st.success(f"Collected {len(df)} rows for '{ss.primary_kw}'.")
                cols=[c for c in ["ranking_position","url","title","meta_description","word_count","backlinks","page_speed"] if c in df.columns]
                st.dataframe(df[cols], use_container_width=True)
    with tabs[3]:
        url = st.text_input("Paste your page URL")
        top_n_u = st.number_input("Fetch competitors", 3, 5, 3, 1)
        fast_u = st.checkbox("Fast mode", True, key="fast_url")
        if st.button("Build dataset from URL"):
            try:
                df, topic, comps = build_dataset_from_url(
                    url=url, serper_key=SERPER_KEY if SERPER_KEY else None, psi_key=PSI_KEY if PSI_KEY else None,
                    top_n=int(top_n_u), fast_mode=fast_u
                )
                keep=["word_count","backlinks","page_speed","keyword_difficulty","CTR","ranking_position"]
                ss.df=df[[c for c in keep if c in df.columns]]
                ss.primary_kw=topic; ss.competitor_urls=comps
                st.success(f"Topic: {topic}"); st.write("Competitors:", comps); st.dataframe(df, use_container_width=True)
            except Exception as e:
                st.error(f"Failed: {e}")
    if ss.df is not None and st.button("Preprocess current dataset"):
        X,y,scaler = preprocess(ss.df); ss.X,ss.y,ss.scaler = X,y,scaler
        X_train,X_test,y_train,y_test = split_data(X,y)
        ss.X_train,ss.X_test,ss.y_train,ss.y_test = X_train,X_test,y_train,y_test
        st.success("Preprocessed."); st.download_button("Download dataset CSV", ss.df.to_csv(index=False).encode(), "seo_data_current.csv")

# --------------- 4) Train & Evaluate ---------------
elif page == "Train & Evaluate":
    st.header("Train & Evaluate")
    if ss.X_train is None:
        st.warning("Go to Dataset and preprocess first.")
    else:
        c1,c2=st.columns(2)
        with c1:
            if st.button("Train Random Forest"):
                ss.rf = train_random_forest(ss.X_train, ss.y_train); st.success("RF trained.")
            if ss.rf is not None:
                m,p = evaluate(ss.rf, ss.X_test, ss.y_test); st.write({k:round(v,3) for k,v in m.items()}); _plot_scatter(ss.y_test,p,"RF: Pred vs Actual")
        with c2:
            if st.button("Train XGBoost"):
                ss.xgb = train_xgboost(ss.X_train, ss.y_train); st.success("XGB trained." if ss.xgb else "XGB not available.")
            if ss.xgb is not None:
                m,p = evaluate(ss.xgb, ss.X_test, ss.y_test); st.write({k:round(v,3) for k,v in m.items()}); _plot_scatter(ss.y_test,p,"XGB: Pred vs Actual")

# --------------- 5) Feature Importance ---------------
elif page == "Feature Importance":
    st.header("Feature Importance")
    if ss.rf is None and ss.xgb is None:
        st.warning("Train a model first.")
    else:
        names=list(ss.X.columns)
        if ss.rf is not None:
            n,v = feature_importance(ss.rf, names)
            if n:
                fig,ax=plt.subplots(); ax.bar(range(len(v)),v); ax.set_xticks(range(len(v))); ax.set_xticklabels(n, rotation=45, ha="right"); ax.set_title("RandomForest"); st.pyplot(fig)
        if ss.xgb is not None:
            n,v = feature_importance(ss.xgb, names)
            if n:
                fig,ax=plt.subplots(); ax.bar(range(len(v)),v); ax.set_xticks(range(len(v))); ax.set_xticklabels(n, rotation=45, ha="right"); ax.set_title("XGBoost"); st.pyplot(fig)

# --------------- 6) Keyword Research ---------------
elif page == "Keyword Research":
    st.header("Keyword Research")
    seed = st.text_input("Seed keyword", value=ss.primary_kw or "seo")
    country = st.selectbox("Country", ["us","uk","ca","au","in","np"], index=0)
    lang = st.selectbox("Language", ["en"], index=0)
    max_kw = st.slider("Max keywords", 10, 200, 50, 10)
    if st.button("Research"):
        kws = serp_keyword_research(seed, SERPER_KEY, country, lang, max_kw)
        if not kws: st.error("No keywords. Check key or try another seed.")
        else:
            df=pd.DataFrame(kws); st.dataframe(df, use_container_width=True); db.save_keywords(df); st.success(f"Saved {len(df)} keywords.")
            st.download_button("Download CSV", df.to_csv(index=False).encode(), "keywords.csv")
    st.subheader("Project keywords"); dfk=db.load_keywords()
    if len(dfk): st.dataframe(dfk, use_container_width=True)

# --------------- 7) Keyword Lab (live SERP → real keyword clusters → assets → outline) ---------------
elif page == "Keyword Lab":
    st.header("Keyword Lab")
    gl = st.text_input("Country code (gl)", value="us")
    hl = st.text_input("Language code (hl)", value="en")
    raw = st.text_area("Keywords, one per line. If one, system expands using live SERP.", value=ss.primary_kw or "SEO")
    seeds = [x.strip() for x in raw.splitlines() if x.strip()]

    if st.button("Cluster"):
        if not SERPER_KEY:
            st.error("Add Serper.dev key in sidebar."); st.stop()
        try:
            # When 1 seed, expand terms from SERP; when many, cluster them directly
            if len(seeds)==1:
                serp = serper_search(seeds[0], SERPER_KEY, gl, hl)
                terms, urls = extract_terms_from_serp(serp, max_terms=80)
                ss.sample_urls = urls
                ss.primary_kw = seeds[0]
            else:
                terms = [normalize_term(s) for s in seeds]
                ss.sample_urls = []
            clusters = tfidf_agglom_clusters(terms, 3, 10)
            ss.clusters_kw = clusters
            # reset selections
            ss.selected_cluster_terms = []
            st.success(f"Built {len(clusters)} clusters from live SERP.")
        except Exception as e:
            st.error(f"Clustering failed: {e}")
            st.stop()

    if not ss.clusters_kw:
        st.info("Press Cluster.")
        st.stop()

    st.subheader("Keyword clusters")
    chosen_terms=[]
    for c in ss.clusters_kw:
        with st.expander(c["label"][:80]):
            sel = st.multiselect("Select terms", c["members"], key=f"cl_{c['label']}")
            chosen_terms += sel
    ss.selected_cluster_terms = chosen_terms
    if not ss.selected_cluster_terms:
        st.info("Select at least one keyword from clusters."); st.stop()

    # one focus keyword for assets (highest length -> more specific)
    focus_kw = sorted(ss.selected_cluster_terms, key=lambda x:(-len(x),x))[0]

    # SERP snapshot → competitors → targets
    if not ss.sample_urls:
        serp = serper_search(focus_kw, SERPER_KEY, gl, hl)
        _, urls = extract_terms_from_serp(serp, max_terms=40)
        ss.sample_urls = urls

    comp_df = summarize_competitors_basic(ss.sample_urls)
    tgt = derive_targets_from_comp(comp_df)
    ss.targets = tgt

    with st.expander("SERP summary used for targets"):
        info = {
            "top_domains": comp_df["domain"].value_counts().head(5).index.tolist() if len(comp_df) else [],
            "avg_word_count": int(comp_df["word_count"].mean()) if len(comp_df) else tgt["word_count"],
            "median_speed_sec": float(comp_df["page_speed"].median()) if len(comp_df) else tgt["target_speed_sec"],
        }
        st.json({"summary": info, "targets": tgt, "sample_urls": ss.sample_urls[:8]})

    # Asset variants – genuinely different angles; keep resource counts in separate columns
    def clip(s,n): return (s[:n-1]+"…") if len(s)>n else s
    angles = [
        {"name":"Beginner guide","title_pfx":"What is","desc_pfx":"Intro guide"},
        {"name":"Checklist","title_pfx":"Checklist for","desc_pfx":"Step-by-step plan"},
        {"name":"Best practices","title_pfx":"Best practices for","desc_pfx":"Do this first"},
        {"name":"Comparison","title_pfx":"Compare","desc_pfx":"Key differences"},
        {"name":"Buyer’s guide","title_pfx":"How to choose","desc_pfx":"Pick the right one"},
    ]
    rows=[]
    for i,ang in enumerate(angles):
        title = clip(f"{ang['title_pfx']} {focus_kw}", 55)
        desc  = clip(f"{ang['desc_pfx']} {focus_kw}. Clear steps, useful examples, and up-to-date guidance.", 155)
        slug  = clip(focus_kw.replace(" ","-"), 55)
        h1    = clip(f"{focus_kw}: {ang['name'].title()}", 75)
        rows.append({
            "variant": i, "angle": ang["name"], "keyword": focus_kw,
            "meta_title (<=55)": title, "meta_description (<=155)": desc, "slug (<=55)": slug, "h1 (<=75)": h1,
            "target_word_count": tgt["word_count"], "internal_links": tgt["internal_links"],
            "external_links": tgt["external_links"], "images": tgt["images"], "target_speed_sec": tgt["target_speed_sec"]
        })
    ss.assets_df = pd.DataFrame(rows)

    st.subheader("On-page assets, competitor-aware")
    st.dataframe(ss.assets_df, use_container_width=True)
    pick = st.number_input("Pick a variant index for brief and draft", 0, 4, 0, 1)
    picked = ss.assets_df.iloc[int(pick)].to_dict()

    # Merge competitor headings → outline
    dynamic_outline = merge_competitor_outline(ss.sample_urls)
    # Always ensure correct format
    dynamic_outline = ensure_outline_list(dynamic_outline)
    ss.outline = dynamic_outline

    st.subheader("Structured brief from competitor headings")
    brief = {
        "h1": picked["h1 (<=75)"],
        "sections": dynamic_outline,
        "targets": {
            "word_count": picked["target_word_count"],
            "internal_links": picked["internal_links"],
            "external_links": picked["external_links"],
            "images": picked["images"],
            "target_speed_sec": picked["target_speed_sec"],
        },
        "meta": {
            "title": picked["meta_title (<=55)"],
            "description": picked["meta_description (<=155)"],
            "slug": picked["slug (<=55)"],
            "keyword": picked["keyword"],
            "variant": int(pick),
        },
        "sample_urls": ss.sample_urls[:8]
    }
    st.json(brief)

    st.subheader("Generate draft from this brief")
    word_goal = st.slider("Word target", 700, 3000, max(1200, int(picked["target_word_count"])), 100)
    if st.button("Write draft now"):
        payload_for_writer = {
            "keyword": brief["meta"]["keyword"],
            "h1": brief["h1"],
            "outline": [{"h2": s["h2"], "h3": s.get("h3",[])} for s in dynamic_outline],
            "targets": brief["targets"],
            "cta": f"Get started with {brief['meta']['keyword']} today."
        }
        if not OPENAI_KEY:
            draft_text = "(Provide OpenAI API key in the sidebar to generate a draft.)"
        else:
            try:
                draft_text = ai_write_article(payload_for_writer, word_goal, OPENAI_KEY)
            except Exception as e:
                draft_text = f"(Draft generation error: {e})"
        export_payload = {"clusters": ss.clusters_kw or [], "brief_and_draft": {"brief": brief, "draft": draft_text}}
        st.subheader("Export JSON"); st.json(export_payload)
        st.download_button("Download JSON", data=json.dumps(export_payload, ensure_ascii=False, indent=2).encode(), file_name="brief_and_draft.json")
        st.download_button("Download draft.md", data=draft_text.encode(), file_name="draft.md")

# --------------- 8) Integrations ---------------
elif page == "Integrations GSC + GA4":
    st.header("GSC")
    gsc = st.file_uploader("Upload GSC CSV", type=["csv"])
    if gsc:
        df = load_gsc_csv(gsc); st.success(f"Loaded {len(df)} rows."); st.dataframe(df.head(20)); db.save_gsc(df)
    st.header("GA4")
    ga = st.file_uploader("Upload GA4 CSV", type=["csv"])
    if ga:
        df = load_ga4_csv(ga); st.success(f"Loaded {len(df)} rows."); st.dataframe(df.head(20)); db.save_ga4(df)

# --------------- 9) Page Audit ---------------
elif page == "Page Audit":
    st.header("Page Audit")
    urls = st.text_area("One URL per line")
    run_psi = st.checkbox("Include CWV via PSI", value=False)
    if st.button("Audit"):
        url_list=[u.strip() for u in urls.splitlines() if u.strip()]
        df=audit_url_batch(url_list, PSI_KEY if run_psi else None)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download audit CSV", df.to_csv(index=False).encode(), "audit.csv")

# --------------- 10) Backlinks Gap ---------------
elif page == "Backlinks Gap":
    st.header("Backlinks Gap")
    st.caption("Upload two CSVs. Columns: domain, url, dr, anchor, first_seen.")
    your_csv = st.file_uploader("Your backlinks", type=["csv"])
    comp_csv = st.file_uploader("Competitor backlinks", type=["csv"])
    if your_csv and comp_csv:
        gap = backlink_gap_from_csv(your_csv, comp_csv)
        st.subheader("Gap"); st.dataframe(gap, use_container_width=True)
        st.download_button("Download gap CSV", gap.to_csv(index=False).encode(), "backlink_gap.csv")

# --------------- 11) Competitor Analyzer ---------------
elif page == "Competitor Analyzer":
    st.header("Competitor Analyzer")
    kw_auto = st.text_input("Keyword", value=ss.primary_kw or "")
    if st.button("Fetch top 3"):
        import requests
        links=[]
        if SERPER_KEY and kw_auto.strip():
            try:
                r=requests.post("https://google.serper.dev/search",
                                headers={"X-API-KEY":SERPER_KEY,"Content-Type":"application/json"},
                                json={"q":kw_auto.strip(),"gl":"us","hl":"en"}, timeout=20)
                data=r.json()
                for it in data.get("organic",[])[:3]:
                    if it.get("link"): links.append(it["link"])
            except Exception:
                links=[]
        if links:
            ss.competitor_urls=links; ss.primary_kw=kw_auto.strip()
            st.success("Loaded."); st.write(links)
        else:
            st.warning("No links.")
    if st.button("Analyze competitors") and ss.competitor_urls:
        rows=[]; texts=[]
        for u in ss.competitor_urls:
            stats=fetch_page_stats(u, psi_key=PSI_KEY if PSI_KEY else None)
            rows.append({"url":stats["url"],"word_count":stats["word_count"],"internal_links":stats["int_links"],
                         "external_links":stats["ext_links"],"images":stats["images"],"page_speed_sec":stats["page_speed"]})
            texts.append(stats["raw_html"])
        df=pd.DataFrame(rows); st.dataframe(df, use_container_width=True)
        terms=extract_top_keywords(texts, top_k=40); st.subheader("Topic keywords"); st.write(terms)
        plan=recommend_onpage_targets(df.rename(columns={"page_speed_sec":"page_speed"})); st.subheader("On-page targets"); st.json(plan)

# --------------- 12) Brief + Writer ---------------
elif page == "Brief + Writer":
    st.header("Brief + Writer")
    kw_primary = st.text_input("Primary keyword", value=ss.primary_kw or "")
    # reuse outline from Keyword Lab if present
    use_lab_outline = st.checkbox("Use outline from Keyword Lab", value=bool(ss.outline))
    outline_here = ss.outline if use_lab_outline else None
    if not outline_here:
        st.info("No outline from Keyword Lab yet. Build one in Keyword Lab or paste a custom outline below.")
        raw_outline = st.text_area("Optional: paste outline JSON [{'h2':..., 'h3':[...]}]", value="")
        if raw_outline.strip():
            try:
                outline_here = ensure_outline_list(json.loads(raw_outline))
            except Exception:
                outline_here = None
    sec = st.text_area("Secondary keywords, one per line", value="\n".join(ss.selected_cluster_terms) if ss.selected_cluster_terms else "")
    intent = st.selectbox("Intent", ["Informational","Commercial","Transactional"], index=0)
    audience = st.text_input("Audience", value="Beginners")
    if st.button("Build brief"):
        secs=[s.strip() for s in sec.splitlines() if s.strip()]
        brief = build_content_brief(kw_primary, secs, intent, audience)
        # attach the stronger outline if available
        if outline_here: brief["outline"] = outline_here
        st.json(brief); db.save_brief(brief)
    st.subheader("AI draft")
    word_goal = st.slider("Word target", 700, 2500, 1400, 100)
    if st.button("Generate draft"):
        briefd = db.load_last_brief()
        if not briefd: st.warning("Create a brief first.")
        else:
            # make sure outline fits writer
            if "outline" in briefd:
                briefd["outline"] = ensure_outline_list(briefd["outline"])
            draft = ai_write_article(briefd, word_goal, OPENAI_KEY) if OPENAI_KEY else "(Provide OpenAI API key in the sidebar.)"
            st.download_button("Download draft.md", draft.encode(), "draft.md"); st.text_area("Preview", value=draft, height=400)

# --------------- 13) Internal Links ---------------
elif page == "Internal Links":
    st.header("Internal Links")
    csv_pages = st.file_uploader("Upload pages CSV (url,title,content)", type=["csv"])
    if csv_pages:
        pages_df=pd.read_csv(csv_pages)
        kw_focus = st.multiselect("Focus keywords", db.load_keywords()["keyword"].tolist() if len(db.load_keywords()) else [], [])
        out=suggest_internal_links(pages_df, kw_focus)
        st.dataframe(out, use_container_width=True)
        st.download_button("Download links CSV", out.to_csv(index=False).encode(), "internal_links.csv")

# --------------- 14) Topical Authority ---------------
elif page == "Topical Authority":
    st.header("Topical Authority")
    seed = st.text_input("Seed topic", value=ss.primary_kw or "seo")
    kws_df = db.load_keywords()
    kws = kws_df["keyword"].tolist() if len(kws_df) else [seed]
    edges = build_topic_graph(kws); st.write(f"Nodes: {len(set([n for e in edges for n in e]))}, Edges: {len(edges)}")
    fig = draw_topic_graph(edges); st.pyplot(fig)

# --------------- 15) Rank Tracker ---------------
elif page == "Rank Tracker":
    st.header("Rank Tracker")
    dfk = db.load_keywords()
    my_url = st.text_input("Your URL to compare (optional)", value="")
    if len(dfk)==0:
        st.info("Add keywords in Keyword Research.")
    else:
        to_track = st.multiselect("Select keywords", dfk["keyword"].tolist(), dfk["keyword"].tolist()[:20])
        if st.button("Check ranks now"):
            res = check_ranks_and_save(to_track, SERPER_KEY, db, my_url=my_url if my_url else None)
            st.dataframe(pd.DataFrame(res))
    st.subheader("History")
    hist = load_rank_history(db)
    if len(hist):
        st.dataframe(hist, use_container_width=True)
        st.download_button("Download history CSV", hist.to_csv(index=False).encode(), "rank_history.csv")

# --------------- 16) Decay Alerts ---------------
elif page == "Decay Alerts":
    st.header("Decay Alerts")
    gsc = db.load_gsc()
    if len(gsc)==0:
        st.info("Upload GSC CSV in Integrations.")
    else:
        alerts = find_content_decay(gsc)
        st.dataframe(alerts, use_container_width=True)
        st.download_button("Download alerts CSV", alerts.to_csv(index=False).encode(), "decay_alerts.csv")

# --------------- 17) Predict Ranking ---------------
elif page == "Predict Ranking":
    st.header("Predict Ranking")
    model_choice = st.selectbox("Model", ["Random Forest","XGBoost"])
    model = ss.rf if model_choice=="Random Forest" else ss.xgb
    kw = st.selectbox("Keyword context", options=_keyword_contexts())
    if model is None:
        st.warning("Train a model first.")
    else:
        c1,c2,c3 = st.columns(3)
        with c1:
            word_count = st.number_input("word_count", 100, 5000, 1200, 50)
            backlinks = st.number_input("backlinks", 0, 5000, 60, 5)
        with c2:
            page_speed = st.number_input("page_speed (sec)", 0.1, 10.0, 2.0, 0.1, format="%.1f")
            keyword_difficulty = st.number_input("keyword_difficulty (0-100)", 0, 100, 55, 1)
        with c3:
            ctr = st.number_input("CTR (%)", 0.0, 100.0, 4.0, 0.1, format="%.1f")
        if st.button("Predict"):
            if ss.scaler is None: st.error("Preprocess first.")
            else:
                X_new=pd.DataFrame([{"word_count":word_count,"backlinks":backlinks,"page_speed":page_speed,"keyword_difficulty":keyword_difficulty,"CTR":ctr}])
                cols=list(ss.X.columns)
                pred=(ss.rf if model_choice=="Random Forest" else ss.xgb).predict(ss.scaler.transform(X_new[cols]))[0]
                st.success(f"{kw}: position {pred:.1f}")
                ss.prediction_log.append({
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "keyword": kw, "model": model_choice,
                    "word_count": word_count, "backlinks": backlinks, "page_speed": page_speed,
                    "keyword_difficulty": keyword_difficulty, "CTR": ctr,
                    "predicted_ranking": float(pred)
                })

# --------------- 18) Scenario Comparison ---------------
elif page == "Scenario Comparison":
    st.header("Scenario Comparison")
    kw = st.selectbox("Keyword context", options=_keyword_contexts())
    cA,cB=st.columns(2)
    with cA:
        st.subheader("A")
        A={"word_count":st.number_input("A word_count",100,5000,1000),
           "backlinks":st.number_input("A backlinks",0,5000,10),
           "page_speed":st.number_input("A page_speed",0.1,10.0,3.0),
           "keyword_difficulty":st.number_input("A keyword_difficulty",0,100,60),
           "CTR":st.number_input("A CTR",0.0,100.0,2.0)}
    with cB:
        st.subheader("B")
        B={"word_count":st.number_input("B word_count",100,5000,1500),
           "backlinks":st.number_input("B backlinks",0,5000,50),
           "page_speed":st.number_input("B page_speed",0.1,10.0,2.0),
           "keyword_difficulty":st.number_input("B keyword_difficulty",0,100,50),
           "CTR":st.number_input("B CTR",0.0,100.0,5.0)}
    if st.button("Compare"):
        if ss.scaler is None or (ss.rf is None and ss.xgb is None):
            st.warning("Train a model first.")
        else:
            model = ss.rf if ss.rf else ss.xgb
            df_tmp=pd.DataFrame([A,B]); preds=model.predict(ss.scaler.transform(df_tmp[list(ss.X.columns)]))
            st.write(f"{kw}: A={round(float(preds[0]),1)} vs B={round(float(preds[1]),1)}")

# --------------- 19) Survey Analysis ---------------
elif page == "Survey Analysis":
    st.header("Survey Analysis")
    st.caption("Columns: consent, experience, ai_used, ai_area, effectiveness, human_tasks, threat_originality")
    upl = st.file_uploader("Upload survey_responses.csv", type=['csv'])
    if upl is not None:
        df=pd.read_csv(upl); st.success(f"Loaded {len(df)} rows."); st.dataframe(df.head(10))
        do_filter = st.checkbox("Filter by keyword context", value=False)
        if do_filter:
            ctxs=set([c for c in _keyword_contexts() if c!="-"])
            text_cols=[c for c in df.columns if df[c].dtype=="object"]
            blob=df[text_cols].fillna("").agg(lambda r:" ".join(map(str,r)), axis=1).str.lower()
            mask=False
            for k in ctxs:
                if not k: continue
                mask = blob.str.contains(str(k).lower()) if mask is False else (mask | blob.str.contains(str(k).lower()))
            if isinstance(mask, pd.Series): df=df[mask]; st.info(f"Filtered rows: {len(df)}")
        stats=summarize_survey(df); st.subheader("Summary"); st.json(stats)
    else:
        st.info("No file uploaded.")

# --------------- 20) Prediction Logs ---------------
elif page == "Prediction Logs":
    st.header("Prediction Logs")
    if len(ss.prediction_log)==0:
        st.info("No predictions yet.")
    else:
        df_logs=pd.DataFrame(ss.prediction_log)
        opt=st.selectbox("Filter by keyword", options=["All"]+list(sorted({r.get("keyword","-") for r in ss.prediction_log})))
        if opt!="All": df_logs=df_logs[df_logs["keyword"]==opt]
        st.dataframe(df_logs, use_container_width=True)
        st.download_button("Download Logs CSV", df_logs.to_csv(index=False).encode(), "prediction_logs.csv")

# --------------- 21) Export ---------------
elif page == "Export":
    st.header("Export")
    c1,c2 = st.columns(2)
    with c1:
        st.subheader("Models")
        if ss.rf is not None: st.download_button("RandomForest .pkl", data=pickle.dumps(ss.rf), file_name="random_forest.pkl")
        if ss.xgb is not None: st.download_button("XGBoost .pkl", data=pickle.dumps(ss.xgb), file_name="xgboost.pkl")
    with c2:
        st.subheader("Assets & Logs")
        if ss.assets_df is not None and len(ss.assets_df)>0:
            st.download_button("On-page assets CSV", ss.assets_df.to_csv(index=False).encode(), "onpage_assets.csv")
        if len(ss.prediction_log)>0:
            df_logs=pd.DataFrame(ss.prediction_log)
            st.download_button("Prediction logs CSV", df_logs.to_csv(index=False).encode(), "prediction_logs.csv")
