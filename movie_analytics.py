"""
Movie Data Analytics
====================
Just run this file. It will generate all charts and print all findings.
No Jupyter needed. Just Python.

HOW TO RUN:
-----------
1. Open Anaconda Prompt
2. Type: pip install pandas matplotlib seaborn
3. Press Enter, wait for it to finish
4. Then type: python movie_analytics.py
5. Press Enter — charts will pop up one by one!
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='darkgrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 50)
print("   MOVIE DATA ANALYTICS — Starting...")
print("=" * 50)

# ── STEP 1: CREATE THE DATASET ───────────────────────────────
print("\n[1/5] Creating dataset...")

np.random.seed(42)
n = 5000

genres = ['Action', 'Drama', 'Comedy', 'Horror', 'Romance',
          'Thriller', 'Animation', 'Sci-Fi', 'Documentary', 'Fantasy']
genre_weights = [0.18, 0.20, 0.15, 0.10, 0.08, 0.10, 0.07, 0.06, 0.03, 0.03]

genre_profiles = {
    'Action':      {'budget_mean': 120, 'revenue_multiplier': 2.8, 'rating_mean': 6.5},
    'Drama':       {'budget_mean': 40,  'revenue_multiplier': 3.1, 'rating_mean': 7.2},
    'Comedy':      {'budget_mean': 35,  'revenue_multiplier': 2.2, 'rating_mean': 6.1},
    'Horror':      {'budget_mean': 15,  'revenue_multiplier': 3.5, 'rating_mean': 5.9},
    'Romance':     {'budget_mean': 25,  'revenue_multiplier': 1.9, 'rating_mean': 6.3},
    'Thriller':    {'budget_mean': 50,  'revenue_multiplier': 2.4, 'rating_mean': 6.8},
    'Animation':   {'budget_mean': 90,  'revenue_multiplier': 3.0, 'rating_mean': 7.0},
    'Sci-Fi':      {'budget_mean': 100, 'revenue_multiplier': 2.6, 'rating_mean': 6.7},
    'Documentary': {'budget_mean': 5,   'revenue_multiplier': 2.0, 'rating_mean': 7.5},
    'Fantasy':     {'budget_mean': 95,  'revenue_multiplier': 2.5, 'rating_mean': 6.9},
}

rows = []
for _ in range(n):
    genre = np.random.choice(genres, p=genre_weights)
    p = genre_profiles[genre]
    budget  = max(1, np.random.normal(p['budget_mean'], p['budget_mean'] * 0.4)) * 1_000_000
    revenue = max(0, budget * np.random.normal(p['revenue_multiplier'], 0.8))
    rating  = min(10, max(1, np.random.normal(p['rating_mean'], 1.0)))
    year    = np.random.randint(2000, 2024)
    rows.append({'genre': genre, 'budget': budget,
                 'revenue': revenue, 'rating': round(rating, 1), 'year': year})

df = pd.DataFrame(rows)

# Add nulls to make cleaning realistic
null_idx = np.random.choice(df.index, size=150, replace=False)
df.loc[null_idx[:75], 'revenue'] = np.nan
df.loc[null_idx[75:], 'budget']  = np.nan

print(f"   Dataset created: {len(df)} rows")

# ── STEP 2: CLEAN THE DATA ───────────────────────────────────
print("\n[2/5] Cleaning data...")

before = len(df)
df_clean = df.dropna(subset=['revenue', 'budget'])
df_clean = df_clean[(df_clean['budget'] > 0) & (df_clean['revenue'] > 0)].copy()

df_clean['ROI']       = ((df_clean['revenue'] - df_clean['budget']) / df_clean['budget']) * 100
df_clean['profit']    = df_clean['revenue'] - df_clean['budget']
df_clean['budget_M']  = df_clean['budget']  / 1_000_000
df_clean['revenue_M'] = df_clean['revenue'] / 1_000_000
df_clean['profit_M']  = df_clean['profit']  / 1_000_000

print(f"   Before cleaning: {before} rows")
print(f"   After cleaning:  {len(df_clean)} rows")
print(f"   New columns added: ROI, profit, budget_M, revenue_M")

# ── STEP 3: ANALYSE ─────────────────────────────────────────
print("\n[3/5] Analysing genres...")

genre_stats = df_clean.groupby('genre').agg(
    avg_budget   = ('budget_M',   'mean'),
    avg_revenue  = ('revenue_M',  'mean'),
    avg_ROI      = ('ROI',        'mean'),
    avg_rating   = ('rating',     'mean'),
    total_movies = ('genre',      'count')
).round(2).reset_index().sort_values('avg_ROI', ascending=False)

print("\n   Genre Stats (sorted by ROI):")
print(genre_stats[['genre', 'avg_ROI', 'avg_revenue', 'avg_rating']].to_string(index=False))

# ── STEP 4: CHARTS ──────────────────────────────────────────
print("\n[4/5] Creating charts (they will open one by one)...")

# Chart 1: ROI by Genre
fig, ax = plt.subplots(figsize=(12, 6))
colors = ['#2ecc71' if roi > genre_stats['avg_ROI'].mean() else '#e74c3c'
          for roi in genre_stats['avg_ROI']]
bars = ax.barh(genre_stats['genre'], genre_stats['avg_ROI'],
               color=colors, edgecolor='white')
for bar, val in zip(bars, genre_stats['avg_ROI']):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
            f'{val:.0f}%', va='center', fontsize=10, fontweight='bold')
ax.axvline(genre_stats['avg_ROI'].mean(), color='orange', linestyle='--',
           linewidth=2, label=f'Average: {genre_stats["avg_ROI"].mean():.0f}%')
ax.set_xlabel('Average ROI (%)', fontsize=12)
ax.set_title('Average ROI by Movie Genre', fontsize=15, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('roi_by_genre.png', dpi=150, bbox_inches='tight')
print("   Chart 1 saved: roi_by_genre.png")
plt.show()

# Chart 2: Rating Distribution
fig, ax = plt.subplots(figsize=(13, 6))
genre_order = df_clean.groupby('genre')['rating'].median().sort_values(ascending=False).index
sns.boxplot(data=df_clean, x='genre', y='rating', order=genre_order,
            palette='viridis', ax=ax)
ax.set_xlabel('Genre', fontsize=12)
ax.set_ylabel('Audience Rating (out of 10)', fontsize=12)
ax.set_title('Audience Rating Distribution by Genre', fontsize=14, fontweight='bold')
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig('rating_by_genre.png', dpi=150, bbox_inches='tight')
print("   Chart 2 saved: rating_by_genre.png")
plt.show()

# Chart 3: Rating vs Revenue Correlation
fig, ax = plt.subplots(figsize=(10, 6))
sns.scatterplot(data=df_clean, x='rating', y='revenue_M',
                hue='genre', alpha=0.5, s=40, ax=ax)
z = np.polyfit(df_clean['rating'], df_clean['revenue_M'], 1)
p = np.poly1d(z)
x_line = np.linspace(df_clean['rating'].min(), df_clean['rating'].max(), 100)
ax.plot(x_line, p(x_line), 'red', linewidth=2, linestyle='--', label='Trend line')
corr = df_clean['rating'].corr(df_clean['revenue_M'])
ax.set_title(f'Rating vs Revenue Correlation  (r = {corr:.2f})', fontsize=14, fontweight='bold')
ax.set_xlabel('Audience Rating', fontsize=12)
ax.set_ylabel('Revenue (Million $)', fontsize=12)
ax.legend(fontsize=8, bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('rating_vs_revenue.png', dpi=150, bbox_inches='tight')
print("   Chart 3 saved: rating_vs_revenue.png")
plt.show()

# ── STEP 5: FINDINGS ────────────────────────────────────────
print("\n[5/5] Key Findings:")
print()
top2   = genre_stats.nlargest(2, 'avg_ROI')
bottom = genre_stats.nsmallest(1, 'avg_ROI')
best_rated = genre_stats.nlargest(1, 'avg_rating').iloc[0]

print("=" * 50)
print("   KEY FINDINGS — MOVIE DATA ANALYTICS")
print("=" * 50)
print()
print("TOP 2 GENRES BY ROI:")
for _, r in top2.iterrows():
    print(f"  {r['genre']}: {r['avg_ROI']:.0f}% ROI | Revenue: ${r['avg_revenue']:.0f}M avg")
print()
print(f"LOWEST ROI GENRE: {bottom.iloc[0]['genre']} ({bottom.iloc[0]['avg_ROI']:.0f}%)")
print()
print(f"HIGHEST RATED:    {best_rated['genre']} ({best_rated['avg_rating']:.1f}/10 avg)")
print()
print(f"RATING-REVENUE CORRELATION: {corr:.2f}")
print("  (0 = no link, 1 = perfect link, 0.3 = moderate)")
print()
print(f"TOTAL MOVIES ANALYZED: {len(df_clean):,}")
print()
print("3 chart images saved in the same folder as this script.")
print("=" * 50)
print()
print("DONE! Close a chart window to see the next one.")
