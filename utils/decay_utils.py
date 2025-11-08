import pandas as pd

def find_content_decay(gsc_df: pd.DataFrame, lookback_days: int = 56):
    if len(gsc_df)==0: return pd.DataFrame()
    df = gsc_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    latest = df["date"].max()
    recent = df[df["date"] >= latest - pd.Timedelta(days=lookback_days)]
    prev   = df[(df["date"] <  latest - pd.Timedelta(days=lookback_days)) &
                (df["date"] >= latest - pd.Timedelta(days=lookback_days*2))]

    rec = recent.groupby("page", as_index=False)["clicks"].sum().rename(columns={"clicks":"clicks_recent"})
    prv = prev.groupby("page", as_index=False)["clicks"].sum().rename(columns={"clicks":"clicks_prev"})
    out = rec.merge(prv, on="page", how="left").fillna(0.0)
    out["change"] = out["clicks_recent"] - out["clicks_prev"]
    alerts = out[out["change"] < -max(10, out["clicks_prev"]*0.3)].sort_values("change")
    return alerts
