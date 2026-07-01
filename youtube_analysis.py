# ============================================================
# YouTube Trending Video Analysis
# Author: Sanika Vichare
# Project: YouTube Analytics System — Offline Pipeline
# Dataset: USvideos.csv + US_category_id.json (Kaggle)
# ============================================================

import pandas as pd
import numpy as np
import json
import sqlite3
import warnings
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from wordcloud import WordCloud

warnings.filterwarnings('ignore')

# ============================================================
# STEP 1: LOAD RAW DATA
# ============================================================

df = pd.read_csv('USvideos.csv', encoding='utf-8-sig')
print('Raw shape:', df.shape)  # (40949, 16)

# ============================================================
# STEP 2: DATA CLEANING — 4 Operations
# ============================================================

# Operation 1: Parse date columns
df['trending_date'] = pd.to_datetime(df['trending_date'], format='%y.%d.%m')
df['publish_time']  = pd.to_datetime(df['publish_time'], utc=True)

# Operation 2: Map category IDs to names
with open('US_category_id.json') as f:
    raw = json.load(f)
cat_map = {int(i['id']): i['snippet']['title'] for i in raw['items']}
df['category_name'] = df['category_id'].map(cat_map)
print('Categories mapped:', df['category_name'].nunique())  # 16

# Operation 3: Remove duplicates
df = df.drop_duplicates()

# Operation 4: Remove zero-view records
df = df[df['views'] > 0]
print('Clean shape:', df.shape)  # (40901, 17)

# Save cleaned dataset
df.to_csv('youtube_clean.csv', index=False)

# ============================================================
# STEP 3: FEATURE ENGINEERING — 5 Derived Variables
# ============================================================

df['like_ratio']      = df['likes'] / (df['likes'] + df['dislikes'] + 1)
df['engagement_rate'] = (df['likes'] + df['dislikes'] + df['comment_count']) / (df['views'] + 1)
df['publish_date']    = df['publish_time'].dt.tz_localize(None)
df['days_to_trend']   = (df['trending_date'] - df['publish_date']).dt.days.abs()
df['publish_hour']    = df['publish_time'].dt.hour
df['publish_day']     = df['publish_time'].dt.day_name()

print(df[['like_ratio', 'engagement_rate', 'days_to_trend', 'publish_hour', 'publish_day']].describe())

# ============================================================
# STEP 4: EDA — CHART 1: Average Views by Category
# ============================================================

cat_views = (df.groupby('category_name')['views']
               .mean().sort_values(ascending=False).head(10))

fig, ax = plt.subplots(figsize=(13, 6))
colors = ['#534AB7','#6B62C4','#837AD0','#9B92DD',
          '#1D9E75','#2DB889','#3ED29D','#D85A30',
          '#E06B44','#E87D58']
bars = ax.bar(range(len(cat_views)),
              cat_views.values / 1e6,
              color=colors[:len(cat_views)],
              width=0.65, edgecolor='white', linewidth=0.5)

ax.set_xticks(range(len(cat_views)))
ax.set_xticklabels(cat_views.index, rotation=30, ha='right', fontsize=11)
ax.set_ylabel('Average Views (Millions)', fontsize=12)
ax.set_title('Average Views by Category — Music Leads at 5.82M',
             fontsize=14, fontweight='bold', pad=16)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:.1f}M'))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('chart1_category_views.png', dpi=150)
plt.show()
print("Chart 1 saved.")

# ============================================================
# CHART 2: Engagement Rate by Category
# ============================================================

eng_rate = (df.groupby('category_name')['engagement_rate']
              .mean().sort_values(ascending=False).head(10))

fig, ax = plt.subplots(figsize=(13, 6))
ax.barh(eng_rate.index, eng_rate.values, color='#534AB7', edgecolor='white')
ax.set_xlabel('Average Engagement Rate', fontsize=12)
ax.set_title('Engagement Rate by Category', fontsize=14, fontweight='bold', pad=16)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('chart2_engagement_rate.png', dpi=150)
plt.show()
print("Chart 2 saved.")

# ============================================================
# CHART 3: Views vs Likes Scatter Plot
# ============================================================

sample = df.sample(3000, random_state=42)
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(sample['views'] / 1e6, sample['likes'] / 1e3,
           alpha=0.4, color='#534AB7', s=15)
m, b = np.polyfit(sample['views'] / 1e6, sample['likes'] / 1e3, 1)
x_line = np.linspace(0, sample['views'].max() / 1e6, 100)
ax.plot(x_line, m * x_line + b, color='#E87D58', linewidth=2, label='Trend line')
ax.set_xlabel('Views (Millions)', fontsize=12)
ax.set_ylabel('Likes (Thousands)', fontsize=12)
ax.set_title('Views vs Likes — Strong Positive Correlation', fontsize=14, fontweight='bold', pad=16)
ax.legend()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('chart3_views_vs_likes.png', dpi=150)
plt.show()
print("Chart 3 saved.")

# ============================================================
# CHART 4: Heatmap — Average Views by Publish Hour and Day
# ============================================================

day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
pivot = df.pivot_table(values='views', index='publish_day',
                       columns='publish_hour', aggfunc='mean') / 1e6
pivot = pivot.reindex(day_order)

fig, ax = plt.subplots(figsize=(16, 6))
sns.heatmap(pivot, cmap='YlOrRd', linewidths=0.3,
            fmt='.1f', annot=True, annot_kws={"size": 7}, ax=ax)
ax.set_title('Average Views (M) by Publish Day and Hour', fontsize=14, fontweight='bold', pad=16)
ax.set_xlabel('Publish Hour (UTC)', fontsize=12)
ax.set_ylabel('Publish Day', fontsize=12)
plt.tight_layout()
plt.savefig('chart4_heatmap.png', dpi=150)
plt.show()
print("Chart 4 saved.")

# ============================================================
# CHART 5: Word Cloud from Video Titles
# ============================================================

all_titles = ' '.join(df['title'].dropna().values)
stopwords_extra = {'Official','Video','ft','Feat','New','2017','2018','|','#'}

wc = WordCloud(width=1400, height=700,
               background_color='white',
               colormap='plasma',
               max_words=150,
               stopwords=stopwords_extra).generate(all_titles)

fig, ax = plt.subplots(figsize=(14, 7))
ax.imshow(wc, interpolation='bilinear')
ax.axis('off')
ax.set_title('Most Common Words in Trending YouTube Video Titles', fontsize=14, fontweight='bold', pad=16)
plt.tight_layout()
plt.savefig('chart5_wordcloud.png', dpi=150)
plt.show()
print("Chart 5 saved.")

# ============================================================
# STEP 5: SQL ANALYSIS — Load into SQLite
# ============================================================

conn = sqlite3.connect(':memory:')
df.to_sql('videos', conn, if_exists='replace', index=False)

def run_query(title, sql):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)
    result = pd.read_sql_query(sql, conn)
    print(result.to_string(index=False))
    return result

# Query 1: Top 10 channels by total views
run_query("Q1 — Top 10 Channels by Total Views", """
    SELECT channel_title,
           SUM(views) AS total_views,
           COUNT(DISTINCT video_id) AS video_count
    FROM videos
    GROUP BY channel_title
    ORDER BY total_views DESC
    LIMIT 10
""")

# Query 2: Average views per category
run_query("Q2 — Average Views per Category", """
    SELECT category_name,
           ROUND(AVG(views), 0) AS avg_views,
           COUNT(*) AS video_count
    FROM videos
    GROUP BY category_name
    ORDER BY avg_views DESC
""")

# Query 3: Videos with highest like_ratio
run_query("Q3 — Top 10 Videos by Like Ratio", """
    SELECT title, channel_title,
           ROUND(like_ratio, 4) AS like_ratio,
           views
    FROM videos
    ORDER BY like_ratio DESC
    LIMIT 10
""")

# Query 4: Average days_to_trend by category
run_query("Q4 — Average Days to Trend by Category", """
    SELECT category_name,
           ROUND(AVG(days_to_trend), 1) AS avg_days_to_trend
    FROM videos
    GROUP BY category_name
    ORDER BY avg_days_to_trend ASC
""")

# Query 5: Best publish hour by average views
run_query("Q5 — Best Publish Hour by Average Views", """
    SELECT publish_hour,
           ROUND(AVG(views), 0) AS avg_views,
           COUNT(*) AS video_count
    FROM videos
    GROUP BY publish_hour
    ORDER BY avg_views DESC
    LIMIT 10
""")

# Query 6: Best publish day
run_query("Q6 — Best Publish Day by Average Views", """
    SELECT publish_day,
           ROUND(AVG(views), 0) AS avg_views,
           COUNT(*) AS video_count
    FROM videos
    GROUP BY publish_day
    ORDER BY avg_views DESC
""")

# Query 7: RANK channels by average engagement rate
run_query("Q7 — Channel Rankings by Engagement Rate (Window Function)", """
    SELECT channel_title,
           ROUND(AVG(engagement_rate), 5) AS avg_eng,
           RANK() OVER (ORDER BY AVG(engagement_rate) DESC) AS eng_rank
    FROM videos
    GROUP BY channel_title
    HAVING COUNT(*) >= 5
    ORDER BY eng_rank
    LIMIT 10
""")

# Query 8: CTE — Categories above platform average views
run_query("Q8 — Categories Above Platform Average Views (CTE)", """
    WITH platform_avg AS (
        SELECT AVG(views) AS avg_views FROM videos
    )
    SELECT category_name,
           ROUND(AVG(views), 0) AS cat_avg_views,
           ROUND((SELECT avg_views FROM platform_avg), 0) AS platform_avg
    FROM videos
    GROUP BY category_name
    HAVING AVG(views) > (SELECT avg_views FROM platform_avg)
    ORDER BY cat_avg_views DESC
""")

# Query 9: CASE WHEN — Classify videos by virality tier
run_query("Q9 — Virality Tier Classification (CASE WHEN)", """
    SELECT
        CASE
            WHEN views >= 10000000 THEN 'Viral (10M+)'
            WHEN views >= 1000000  THEN 'High (1M–10M)'
            WHEN views >= 100000   THEN 'Medium (100K–1M)'
            ELSE 'Low (<100K)'
        END AS tier,
        COUNT(*) AS video_count,
        ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM videos), 2) AS pct
    FROM videos
    GROUP BY tier
    ORDER BY video_count DESC
""")

# Query 10: LAG — Month-over-month trending video count
run_query("Q10 — Month-over-Month Trending Count (LAG Window Function)", """
    WITH monthly AS (
        SELECT strftime('%Y-%m', trending_date) AS month,
               COUNT(*) AS video_count
        FROM videos
        GROUP BY month
    )
    SELECT month, video_count,
           LAG(video_count) OVER (ORDER BY month) AS prev_month,
           video_count - LAG(video_count) OVER (ORDER BY month) AS change
    FROM monthly
    ORDER BY month
""")

print("\n✅ All 10 SQL queries completed successfully!")
conn.close()

print("\n🎉 YouTube Trending Video Analysis — Complete!")
print("Files saved: youtube_clean.csv, chart1–5 PNG files")
