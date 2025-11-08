import pandas as pd

def load_gsc_csv(file):
    df = pd.read_csv(file)
    # Normalize common column names
    df.columns = [c.strip().lower() for c in df.columns]
    rename = {
        "date":"date","page":"page","query":"query",
        "clicks":"clicks","impressions":"impressions",
        "ctr":"ctr","position":"position"
    }
    df = df[[c for c in rename if c in df.columns]].rename(columns=rename)
    return df

def load_ga4_csv(file):
    df = pd.read_csv(file)
    df.columns = [c.strip().lower() for c in df.columns]
    # Expected: date, page, sessions, users, pageviews
    return df
