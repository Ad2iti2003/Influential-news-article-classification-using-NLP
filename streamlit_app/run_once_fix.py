# run_once_fix.py
# Place this file inside streamlit_app/ and run it once

import pandas as pd

# Load
df = pd.read_csv('data/processed/articles_cleaned.csv')
print("Before:", df['influence_label'].value_counts())

# Recompute influence score
def recompute_score(row):
    sentiment    = min(abs(float(row.get('sentiment_polarity', 0))), 1.0)
    subjectivity = float(row.get('sentiment_subjectivity', 0))
    word_score   = min(float(row.get('word_count', 0)) / 800, 1.0)
    title_score  = min(float(row.get('title_length', 0)) / 100, 1.0)
    gdelt_tone   = min(abs(float(row.get('gdelt_tone', 0))) / 10, 1.0)
    gdelt_hits   = min(float(row.get('gdelt_hits', 0)) / 5, 1.0)
    score = (0.30 * sentiment + 0.20 * subjectivity +
             0.20 * word_score + 0.15 * title_score +
             0.10 * gdelt_tone + 0.05 * gdelt_hits)
    return round(min(score, 1.0), 4)

df['influence_score'] = df.apply(recompute_score, axis=1)

# Percentile-based labels (guarantees all 3 classes)
low_cut  = df['influence_score'].quantile(0.33)
high_cut = df['influence_score'].quantile(0.66)

def label_influence(score):
    if   score >= high_cut: return 'High'
    elif score >= low_cut:  return 'Medium'
    else:                   return 'Low'

df['influence_label']   = df['influence_score'].apply(label_influence)
df['influence_encoded'] = df['influence_label'].map({'Low':0,'Medium':1,'High':2})

print("After:", df['influence_label'].value_counts())

# Save fixed CSV
df.to_csv('data/processed/articles_cleaned.csv', index=False)
print("✅ CSV fixed and saved!")
