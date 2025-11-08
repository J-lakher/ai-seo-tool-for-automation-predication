import pandas as pd

def summarize_survey(df):
    result = {}

    if "consent" in df.columns:
        result["consent_rate"] = (df["consent"] == "Yes").mean()

    if "ai_used" in df.columns:
        result["ai_adoption_rate"] = (df["ai_used"] == "Yes").mean()

    if "effectiveness" in df.columns:
        result["avg_effectiveness"] = df["effectiveness"].astype(float).mean()

    if "experience" in df.columns:
        result["experience_counts"] = df["experience"].value_counts().to_dict()

    return result
