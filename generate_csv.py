import os
import numpy as np
import pandas as pd

os.makedirs("sample_data", exist_ok=True)
rng = np.random.default_rng(42)
N = 1000

word_count = rng.normal(1200, 300, N).clip(200, 3000)
backlinks = rng.poisson(60, N).clip(0, 500)
page_speed = rng.normal(2.0, 0.6, N).clip(0.5, 5.0)
keyword_difficulty = rng.normal(55, 15, N).clip(5, 95)
ctr = rng.normal(4.0, 1.5, N).clip(0.1, 20.0)
noise = rng.normal(0, 3, N)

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
    "word_count": np.round(word_count).astype(int),
    "backlinks": backlinks.astype(int),
    "page_speed": np.round(page_speed, 2),
    "keyword_difficulty": np.round(keyword_difficulty, 1),
    "CTR": np.round(ctr, 2),
    "ranking_position": np.round(ranking_position, 1)
})
df.to_csv("sample_data/seo_data.csv", index=False)
print("Wrote sample_data/seo_data.csv with", len(df), "rows")
