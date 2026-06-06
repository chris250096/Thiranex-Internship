"""
Data Cleaning & Visualization Project
Thiranex Internship — Data Science Track
Intern: Christopher

Dataset: Synthetic E-Commerce Sales Dataset (500 records)
Tools: Pandas, Matplotlib, Seaborn, NumPy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# STEP 1: GENERATE SYNTHETIC DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
n = 500

categories    = ['Electronics', 'Clothing', 'Books', 'Home & Kitchen', 'Sports']
regions       = ['North', 'South', 'East', 'West', 'Central']
payment_modes = ['Credit Card', 'UPI', 'Net Banking', 'COD', 'Wallet']

dates = pd.date_range(start='2024-01-01', end='2024-12-31', periods=n)

df_raw = pd.DataFrame({
    'Order_ID'      : [f'ORD{str(i).zfill(4)}' for i in range(1, n + 1)],
    'Date'          : dates,
    'Category'      : np.random.choice(categories, n),
    'Region'        : np.random.choice(regions, n),
    'Units_Sold'    : np.random.randint(1, 50, n).astype(float),
    'Price_Per_Unit': np.round(np.random.uniform(50, 5000, n), 2),
    'Discount_Pct'  : np.random.choice([0, 5, 10, 15, 20, 25], n).astype(float),
    'Payment_Mode'  : np.random.choice(payment_modes, n),
    'Customer_Rating': np.random.uniform(1, 5, n).round(1),
    'Return_Flag'   : np.random.choice([0, 1], n, p=[0.85, 0.15]),
})

# Inject realistic dirty data
dirty_idx = np.random.choice(n, 40, replace=False)
df_raw.loc[dirty_idx[:10], 'Units_Sold']     = np.nan
df_raw.loc[dirty_idx[10:20], 'Price_Per_Unit']= np.nan
df_raw.loc[dirty_idx[20:28], 'Customer_Rating']= -1      # invalid
df_raw.loc[dirty_idx[28:34], 'Discount_Pct'] = 110       # outlier
df_raw.loc[dirty_idx[34:], 'Category']       = np.nan

dup_idx = np.random.choice(n, 12, replace=False)
df_raw = pd.concat([df_raw, df_raw.iloc[dup_idx]], ignore_index=True)

print("=" * 55)
print("  THIRANEX DATA SCIENCE INTERNSHIP PROJECT")
print("  Intern: Christopher  |  Track: Data Science")
print("=" * 55)

# ─────────────────────────────────────────────
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
print(f"\n📦 RAW DATASET SHAPE : {df_raw.shape}")
print(f"   Duplicates Found  : {df_raw.duplicated().sum()}")
print(f"   Missing Values    :\n{df_raw.isnull().sum()[df_raw.isnull().sum()>0]}")
print(f"   Invalid Ratings   : {(df_raw['Customer_Rating'] < 1).sum()} rows")
print(f"   Outlier Discounts : {(df_raw['Discount_Pct'] > 100).sum()} rows")

# ─────────────────────────────────────────────
# STEP 3: DATA CLEANING
# ─────────────────────────────────────────────
df = df_raw.copy()

# 3a. Remove duplicates
df.drop_duplicates(inplace=True)

# 3b. Fill missing numerics with median
df['Units_Sold'].fillna(df['Units_Sold'].median(), inplace=True)
df['Price_Per_Unit'].fillna(df['Price_Per_Unit'].median(), inplace=True)

# 3c. Fill missing categoricals with mode
df['Category'].fillna(df['Category'].mode()[0], inplace=True)

# 3d. Fix invalid ratings (clamp 1–5)
df['Customer_Rating'] = df['Customer_Rating'].clip(lower=1.0, upper=5.0)

# 3e. Fix outlier discounts (cap at 50%)
df['Discount_Pct'] = df['Discount_Pct'].clip(upper=50)

# 3f. Feature engineering
df['Revenue']         = df['Units_Sold'] * df['Price_Per_Unit'] * (1 - df['Discount_Pct'] / 100)
df['Month']           = df['Date'].dt.month
df['Month_Name']      = df['Date'].dt.strftime('%b')
df['Quarter']         = df['Date'].dt.quarter.map({1:'Q1',2:'Q2',3:'Q3',4:'Q4'})
df['Revenue']         = df['Revenue'].round(2)

print(f"\n✅ CLEANED DATASET SHAPE : {df.shape}")
print(f"   Remaining Nulls       : {df.isnull().sum().sum()}")
print(f"\n📊 REVENUE SUMMARY (₹):")
print(df['Revenue'].describe().round(2))

# ─────────────────────────────────────────────
# STEP 4: VISUALIZATIONS  (6-panel dashboard)
# ─────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0D1117',
    'axes.facecolor'  : '#161B22',
    'text.color'      : '#E6EDF3',
    'axes.labelcolor' : '#E6EDF3',
    'xtick.color'     : '#8B949E',
    'ytick.color'     : '#8B949E',
    'axes.edgecolor'  : '#30363D',
    'grid.color'      : '#21262D',
    'font.family'     : 'monospace',
})

ACCENT  = ['#58A6FF','#3FB950','#FF7B72','#FFA657','#D2A8FF','#79C0FF']
fig = plt.figure(figsize=(20, 14), facecolor='#0D1117')
fig.suptitle('E-Commerce Sales Analysis Dashboard  |  Intern: Christopher  |  Thiranex 2024',
             fontsize=15, color='#58A6FF', fontweight='bold', y=0.98)

# ── Plot 1: Monthly Revenue Trend ──────────────────────
ax1 = fig.add_subplot(3, 3, 1)
monthly = df.groupby('Month')['Revenue'].sum().reset_index()
month_labels = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
ax1.plot(monthly['Month'], monthly['Revenue']/1e6, color='#58A6FF', lw=2.5, marker='o',
         markersize=5, markerfacecolor='#FF7B72')
ax1.fill_between(monthly['Month'], monthly['Revenue']/1e6, alpha=0.15, color='#58A6FF')
ax1.set_title('Monthly Revenue (₹M)', color='#E6EDF3', fontsize=10, pad=8)
ax1.set_xticks(range(1,13)); ax1.set_xticklabels(month_labels, fontsize=7)
ax1.grid(True, alpha=0.3)

# ── Plot 2: Revenue by Category ────────────────────────
ax2 = fig.add_subplot(3, 3, 2)
cat_rev = df.groupby('Category')['Revenue'].sum().sort_values()
bars = ax2.barh(cat_rev.index, cat_rev.values/1e6, color=ACCENT[:len(cat_rev)], height=0.6)
ax2.set_title('Revenue by Category (₹M)', color='#E6EDF3', fontsize=10, pad=8)
for bar, val in zip(bars, cat_rev.values/1e6):
    ax2.text(val+0.02, bar.get_y()+bar.get_height()/2, f'₹{val:.1f}M',
             va='center', fontsize=7, color='#8B949E')
ax2.grid(True, alpha=0.3, axis='x')

# ── Plot 3: Units Sold Distribution ────────────────────
ax3 = fig.add_subplot(3, 3, 3)
ax3.hist(df['Units_Sold'], bins=25, color='#3FB950', edgecolor='#0D1117', alpha=0.85)
ax3.axvline(df['Units_Sold'].median(), color='#FF7B72', lw=2, linestyle='--', label=f"Median={df['Units_Sold'].median():.0f}")
ax3.set_title('Units Sold Distribution', color='#E6EDF3', fontsize=10, pad=8)
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# ── Plot 4: Region-wise Revenue (Pie) ──────────────────
ax4 = fig.add_subplot(3, 3, 4)
reg_rev = df.groupby('Region')['Revenue'].sum()
wedges, texts, autotexts = ax4.pie(reg_rev, labels=reg_rev.index,
    colors=ACCENT, autopct='%1.1f%%', pctdistance=0.8,
    wedgeprops=dict(edgecolor='#0D1117', linewidth=1.5))
for t in texts:    t.set_color('#E6EDF3'); t.set_fontsize(8)
for a in autotexts: a.set_color('#0D1117'); a.set_fontsize(7); a.set_fontweight('bold')
ax4.set_title('Region-wise Revenue Share', color='#E6EDF3', fontsize=10, pad=8)

# ── Plot 5: Discount vs Revenue (Scatter) ──────────────
ax5 = fig.add_subplot(3, 3, 5)
sc = ax5.scatter(df['Discount_Pct'], df['Revenue']/1e3,
                 c=df['Customer_Rating'], cmap='RdYlGn',
                 alpha=0.5, s=18, edgecolors='none')
plt.colorbar(sc, ax=ax5, label='Rating').ax.yaxis.label.set_color('#8B949E')
ax5.set_title('Discount % vs Revenue (₹K)', color='#E6EDF3', fontsize=10, pad=8)
ax5.set_xlabel('Discount %', fontsize=8); ax5.set_ylabel('Revenue (₹K)', fontsize=8)
ax5.grid(True, alpha=0.3)

# ── Plot 6: Payment Mode Share ──────────────────────────
ax6 = fig.add_subplot(3, 3, 6)
pay = df['Payment_Mode'].value_counts()
bars6 = ax6.bar(pay.index, pay.values, color=ACCENT[:len(pay)], width=0.6)
ax6.set_title('Orders by Payment Mode', color='#E6EDF3', fontsize=10, pad=8)
ax6.tick_params(axis='x', labelsize=7, rotation=15)
for b in bars6:
    ax6.text(b.get_x()+b.get_width()/2, b.get_height()+2, str(int(b.get_height())),
             ha='center', fontsize=7, color='#8B949E')
ax6.grid(True, alpha=0.3, axis='y')

# ── Plot 7: Quarterly Revenue Bar ──────────────────────
ax7 = fig.add_subplot(3, 3, 7)
qtr = df.groupby('Quarter')['Revenue'].sum()
bars7 = ax7.bar(qtr.index, qtr.values/1e6, color=['#58A6FF','#3FB950','#FFA657','#FF7B72'], width=0.5)
ax7.set_title('Quarterly Revenue (₹M)', color='#E6EDF3', fontsize=10, pad=8)
for b, v in zip(bars7, qtr.values/1e6):
    ax7.text(b.get_x()+b.get_width()/2, v+0.05, f'₹{v:.1f}M',
             ha='center', fontsize=8, color='#E6EDF3', fontweight='bold')
ax7.grid(True, alpha=0.3, axis='y')

# ── Plot 8: Return Rate by Category ────────────────────
ax8 = fig.add_subplot(3, 3, 8)
ret = df.groupby('Category')['Return_Flag'].mean() * 100
ret_sorted = ret.sort_values(ascending=True)
ax8.barh(ret_sorted.index, ret_sorted.values,
         color=[ACCENT[i % len(ACCENT)] for i in range(len(ret_sorted))], height=0.6)
ax8.axvline(ret.mean(), color='#FF7B72', lw=1.5, linestyle='--', label=f'Avg {ret.mean():.1f}%')
ax8.set_title('Return Rate by Category (%)', color='#E6EDF3', fontsize=10, pad=8)
ax8.legend(fontsize=7); ax8.grid(True, alpha=0.3, axis='x')

# ── Plot 9: Avg Rating by Category (Seaborn) ───────────
ax9 = fig.add_subplot(3, 3, 9)
sns.boxplot(data=df, x='Category', y='Customer_Rating', ax=ax9,
            palette=ACCENT[:5], width=0.5, linewidth=0.8,
            flierprops=dict(markerfacecolor='#FF7B72', markersize=3))
ax9.set_title('Customer Rating by Category', color='#E6EDF3', fontsize=10, pad=8)
ax9.tick_params(axis='x', labelsize=6, rotation=10)
ax9.set_xlabel(''); ax9.set_ylabel('Rating', fontsize=8)
ax9.grid(True, alpha=0.3, axis='y')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/mnt/user-data/outputs/dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='#0D1117')
print("\n✅ Dashboard saved → dashboard.png")

# ─────────────────────────────────────────────
# STEP 5: INSIGHTS SUMMARY
# ─────────────────────────────────────────────
top_cat    = df.groupby('Category')['Revenue'].sum().idxmax()
top_region = df.groupby('Region')['Revenue'].sum().idxmax()
top_qtr    = df.groupby('Quarter')['Revenue'].sum().idxmax()
avg_rating = df['Customer_Rating'].mean()
return_rate= df['Return_Flag'].mean()*100
total_rev  = df['Revenue'].sum()

print("\n" + "=" * 55)
print("  KEY INSIGHTS")
print("=" * 55)
print(f"  💰 Total Revenue         : ₹{total_rev:,.0f}")
print(f"  🏆 Top Category          : {top_cat}")
print(f"  📍 Top Region            : {top_region}")
print(f"  📅 Best Quarter          : {top_qtr}")
print(f"  ⭐ Avg Customer Rating   : {avg_rating:.2f} / 5.0")
print(f"  🔄 Overall Return Rate   : {return_rate:.1f}%")
print("=" * 55)
print("  Project Complete ✅  |  Thiranex Data Science")
print("=" * 55)
