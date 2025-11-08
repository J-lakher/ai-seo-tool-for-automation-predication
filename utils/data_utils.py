import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

def generate_synthetic_seo(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    word_count = rng.normal(1200, 300, n).clip(200, 3000)
    backlinks = rng.poisson(60, n).clip(0, 500)
    page_speed = rng.normal(2.0, 0.6, n).clip(0.5, 5.0)
    keyword_difficulty = rng.normal(55, 15, n).clip(5, 95)
    ctr = rng.normal(4.0, 1.5, n).clip(0.1, 20.0)

    noise = rng.normal(0, 3, n)
    ranking_position = (
        30
        + 0.02 * keyword_difficulty
        - 0.03 * backlinks
        - 0.5 * (2000 - word_count)/1000
        + 1.0 * page_speed
        - 0.2 * ctr
        + noise
    ).clip(1, 100)

    df = pd.DataFrame({
        'word_count': np.round(word_count).astype(int),
        'backlinks': backlinks.astype(int),
        'page_speed': np.round(page_speed, 2),
        'keyword_difficulty': np.round(keyword_difficulty, 1),
        'CTR': np.round(ctr, 2),
        'ranking_position': np.round(ranking_position, 1)
    })
    return df

def preprocess(df, feature_cols=None, target_col='ranking_position'):
    if feature_cols is None:
        feature_cols = ['word_count','backlinks','page_speed','keyword_difficulty','CTR']
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    Xs = pd.DataFrame(X_scaled, columns=feature_cols)
    return Xs, y, scaler

def split_data(X, y, test_size=0.2, seed=42):
    return train_test_split(X, y, test_size=test_size, random_state=seed)
