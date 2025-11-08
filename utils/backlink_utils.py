import pandas as pd

def backlink_gap_from_csv(your_csv, comp_csv):
    you = pd.read_csv(your_csv)
    comp = pd.read_csv(comp_csv)
    you_domains = set(you["domain"].str.lower())
    comp_only = comp[~comp["domain"].str.lower().isin(you_domains)].copy()
    comp_only = comp_only.sort_values(by=["dr"], ascending=False)
    # Return unique domains to target
    out = comp_only.groupby("domain", as_index=False).agg({"dr":"max","url":"count"}).rename(columns={"url":"links"})
    return out
