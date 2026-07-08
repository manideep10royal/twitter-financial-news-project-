import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
from collections import Counter
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ==================== SETUP ====================
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("TWITTER FINANCIAL NEWS DASHBOARD - GENERATING PNG VISUALIZATION")
print("="*80)

# ==================== LABEL MAPPING ====================
LABEL_MAP = {
    "LABEL_0": "Analyst Update",
    "LABEL_1": "Fed | Central Banks",
    "LABEL_2": "Company | Product News",
    "LABEL_3": "Treasuries | Corporate Debt",
    "LABEL_4": "Dividend",
    "LABEL_5": "Earnings",
    "LABEL_6": "Energy | Oil",
    "LABEL_7": "Financials",
    "LABEL_8": "Currencies",
    "LABEL_9": "General News | Opinion",
    "LABEL_10": "Gold | Metals | Materials",
    "LABEL_11": "IPO",
    "LABEL_12": "Legal | Regulation",
    "LABEL_13": "M&A | Investments",
    "LABEL_14": "Macro",
    "LABEL_15": "Markets",
    "LABEL_16": "Politics",
    "LABEL_17": "Personnel Change",
    "LABEL_18": "Stock Commentary",
    "LABEL_19": "Stock Movement"
}

# ==================== LOAD DATA ====================
data_dir = os.path.dirname(__file__) if os.path.dirname(__file__) else "."
print("\n📂 Loading datasets...")

train_df = pd.read_csv(os.path.join(data_dir, 'train_data.csv'))
valid_df = pd.read_csv(os.path.join(data_dir, 'valid_data.csv'))

print(f"✓ Train data: {train_df.shape[0]} samples")
print(f"✓ Valid data: {valid_df.shape[0]} samples")

# ==================== TEXT PROCESSING ====================
def clean_text(text):
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'&\w+;', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()

# Prepare data
train_df['clean_text'] = train_df['text'].apply(clean_text)
valid_df['clean_text'] = valid_df['text'].apply(clean_text)
train_df['text_length'] = train_df['text'].str.len()
valid_df['text_length'] = valid_df['text'].str.len()

# ==================== TRAIN MODEL ====================
print("\n🤖 Training classification model...")

vectorizer = TfidfVectorizer(max_features=5000, lowercase=True, stop_words='english')
X_train = vectorizer.fit_transform([str(t) for t in train_df['clean_text']])
# Handle both string (LABEL_0) and integer label formats
if isinstance(train_df['label'].iloc[0], str):
    y_train = train_df['label'].apply(lambda x: int(x.split('_')[1])).values
else:
    y_train = train_df['label'].values

X_valid = vectorizer.transform([str(t) for t in valid_df['clean_text']])
if isinstance(valid_df['label'].iloc[0], str):
    y_valid = valid_df['label'].apply(lambda x: int(x.split('_')[1])).values
else:
    y_valid = valid_df['label'].values

classes = np.unique(y_train)
weights = compute_class_weight('balanced', classes=classes, y=y_train)
class_weight = {c: w for c, w in zip(classes, weights)}

model = LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_valid)
accuracy = accuracy_score(y_valid, y_pred)
print(f"✓ Model trained | Accuracy: {accuracy*100:.2f}%")

# ==================== GENERATE MAIN DASHBOARD ====================
print("\n🎨 Creating main dashboard visualization...")

fig = plt.figure(figsize=(20, 14))
fig.suptitle('📰 Twitter Financial News Classification Dashboard', fontsize=24, fontweight='bold', y=0.995)

# 1. Label Distribution
ax1 = plt.subplot(3, 3, 1)
label_counts = train_df['label'].value_counts().sort_values(ascending=True)
# Convert numeric labels to names
label_names = []
for label in label_counts.index:
    if isinstance(label, str):
        label_names.append(LABEL_MAP.get(label, label))
    else:
        label_names.append(LABEL_MAP.get(f"LABEL_{label}", f"Label {label}"))
colors = plt.cm.Set3(np.linspace(0, 1, len(label_counts)))
ax1.barh(label_names, label_counts.values, color=colors)
ax1.set_title('Label Distribution (Training Data)', fontweight='bold', fontsize=11)
ax1.set_xlabel('Number of Samples')
ax1.grid(True, alpha=0.3, axis='x')

# 2. Class Imbalance Visualization
ax2 = plt.subplot(3, 3, 2)
top_labels = label_counts.sort_values(ascending=False).head(10)
bottom_labels = label_counts.sort_values(ascending=True).head(5)
top_names = []
for label in top_labels.index:
    if isinstance(label, str):
        top_names.append(LABEL_MAP.get(label, label))
    else:
        top_names.append(LABEL_MAP.get(f"LABEL_{label}", f"Label {label}"))
ax2.bar(range(len(top_labels)), top_labels.values, alpha=0.7, label='Top 10', color='green')
ax2.set_title('Top 10 Categories (Class Imbalance)', fontweight='bold', fontsize=11)
ax2.set_xticks(range(len(top_labels)))
ax2.set_xticklabels(top_names, rotation=45, ha='right', fontsize=9)
ax2.set_ylabel('Sample Count')
ax2.grid(True, alpha=0.3, axis='y')

# 3. Imbalance Ratio
ax3 = plt.subplot(3, 3, 3)
max_count = label_counts.max()
min_count = label_counts.min()
imbalance_ratio = max_count / min_count
max_label_key = label_counts.idxmax()
min_label_key = label_counts.idxmin()
if isinstance(max_label_key, str):
    max_label_name = LABEL_MAP.get(max_label_key, max_label_key)
else:
    max_label_name = LABEL_MAP.get(f"LABEL_{max_label_key}", f"Label {max_label_key}")
if isinstance(min_label_key, str):
    min_label_name = LABEL_MAP.get(min_label_key, min_label_key)
else:
    min_label_name = LABEL_MAP.get(f"LABEL_{min_label_key}", f"Label {min_label_key}")
ax3.axis('off')
stats_text = f"""
⚖️ CLASS IMBALANCE ANALYSIS

Total Samples: {len(train_df):,}
Total Categories: {len(label_counts)}

Most Common: {max_label_name}
  Samples: {label_counts.max():,}

Least Common: {min_label_name}
  Samples: {label_counts.min():,}

Imbalance Ratio: {imbalance_ratio:.1f}x

Solution: Balanced class weights
applied in Logistic Regression
"""
ax3.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center',
         family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 4. Text Length Distribution
ax4 = plt.subplot(3, 3, 4)
ax4.hist(train_df['text_length'], bins=50, color='#2ca02c', alpha=0.7, edgecolor='black')
ax4.axvline(train_df['text_length'].mean(), color='red', linestyle='--', linewidth=2, 
           label=f'Mean: {train_df["text_length"].mean():.0f}')
ax4.set_title('Tweet Length Distribution', fontweight='bold', fontsize=11)
ax4.set_xlabel('Character Count')
ax4.set_ylabel('Frequency')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3, axis='y')

# 5. Model Performance
ax5 = plt.subplot(3, 3, 5)
y_true_names = [LABEL_MAP.get(f"LABEL_{y}", "Unknown") for y in y_valid]
y_pred_names = [LABEL_MAP.get(f"LABEL_{y}", "Unknown") for y in y_pred]

correct = (y_pred == y_valid).sum()
total = len(y_valid)
ax5.axis('off')
perf_text = f"""
📊 MODEL PERFORMANCE

Dataset:
  Training: {len(train_df):,} samples
  Validation: {len(y_valid):,} samples
  Total: {len(train_df) + len(y_valid):,}

Features:
  Vectorization: TF-IDF
  Max Features: 5,000
  Stop Words: English

Model:
  Algorithm: Logistic Regression
  Class Weight: Balanced
  Max Iterations: 1,000

Accuracy: {accuracy*100:.2f}%
Correct: {correct:,}/{total:,}
"""
ax5.text(0.1, 0.5, perf_text, fontsize=9.5, verticalalignment='center',
         family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

# 6. Per-Category Accuracy
ax6 = plt.subplot(3, 3, 6)
category_acc = {}
for label_id in range(20):
    mask = y_valid == label_id
    if mask.sum() > 0:
        cat_acc = (y_pred[mask] == y_valid[mask]).mean() * 100
        cat_name = LABEL_MAP.get(f"LABEL_{label_id}", f"Label {label_id}")
        category_acc[cat_name] = cat_acc

sorted_cats = sorted(category_acc.items(), key=lambda x: x[1], reverse=True)
cats, accs = zip(*sorted_cats[:10])
colors_bar = ['green' if a > 80 else 'orange' if a > 60 else 'red' for a in accs]
ax6.barh(cats, accs, color=colors_bar, alpha=0.7)
ax6.set_title('Top 10 Categories by Accuracy', fontweight='bold', fontsize=11)
ax6.set_xlabel('Accuracy (%)')
ax6.set_xlim(0, 100)
ax6.grid(True, alpha=0.3, axis='x')

# 7. Word Cloud - All Data
ax7 = plt.subplot(3, 3, 7)
all_text = ' '.join([str(t) for t in train_df['text']])
wordcloud = WordCloud(width=400, height=300, background_color='white', 
                     colormap='viridis', max_words=100).generate(all_text)
ax7.imshow(wordcloud, interpolation='bilinear')
ax7.axis('off')
ax7.set_title('Word Cloud - All Tweets', fontweight='bold', fontsize=11)

# 8. Confusion Matrix (Simplified - Top Categories)
ax8 = plt.subplot(3, 3, 8)
top_5_labels = label_counts.head(5).index.tolist()
top_5_indices = []
top_5_names = []
for label in top_5_labels:
    if isinstance(label, str):
        idx = int(label.split('_')[1])
        top_5_indices.append(idx)
        top_5_names.append(LABEL_MAP.get(label, label))
    else:
        top_5_indices.append(label)
        top_5_names.append(LABEL_MAP.get(f"LABEL_{label}", f"Label {label}"))

y_valid_top = np.array([y if y in top_5_indices else -1 for y in y_valid])
y_pred_top = np.array([y if y in top_5_indices else -1 for y in y_pred])

mask = (y_valid_top != -1) & (y_pred_top != -1)
cm = confusion_matrix(y_valid_top[mask], y_pred_top[mask])

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=top_5_names[:len(cm)],
           yticklabels=top_5_names[:len(cm)], ax=ax8, cbar_kws={'label': 'Count'})
ax8.set_title('Confusion Matrix (Top 5 Categories)', fontweight='bold', fontsize=11)
ax8.set_ylabel('Actual')
ax8.set_xlabel('Predicted')

# 9. Dataset Summary
ax9 = plt.subplot(3, 3, 9)
ax9.axis('off')
summary_text = f"""
📈 DATASET SUMMARY

Split:
  Training: {len(train_df):,} (80%)
  Validation: {len(valid_df):,} (20%)
  Total: {len(train_df) + len(valid_df):,}

Categories: 20 types

Text Length:
  Mean: {train_df['text_length'].mean():.0f} chars
  Min: {train_df['text_length'].min()} chars
  Max: {train_df['text_length'].max()} chars

Label Distribution:
  Most Common: {label_counts.max():,}
  Least Common: {label_counts.min():,}
  Ratio: {imbalance_ratio:.1f}x

Training:
  Vectorization: TF-IDF
  Features: 5,000
  Method: Logistic Regression
  Status: ✅ Complete
"""
ax9.text(0.05, 0.5, summary_text, fontsize=9, verticalalignment='center',
         family='monospace', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

plt.tight_layout()
output_path = os.path.join(data_dir, 'twitter_dashboard.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n✅ Dashboard saved: {output_path}")
print(f"📸 Resolution: 300 DPI")
print(f"📊 Panels: 9 (Distribution, Imbalance, Text Length, Performance, Accuracy, WordCloud, CM, Summary)")

# ==================== DETAILED ANALYSIS DASHBOARD ====================
print("\n🎨 Creating detailed analysis dashboard...")

fig2 = plt.figure(figsize=(18, 12))
fig2.suptitle('📰 Twitter Financial News - Detailed Analysis', fontsize=22, fontweight='bold', y=0.995)

# 1. All Categories with Samples
ax1 = plt.subplot(2, 3, 1)
all_labels = train_df['label'].value_counts().sort_values()
all_names = []
for label in all_labels.index:
    if isinstance(label, str):
        all_names.append(LABEL_MAP.get(label, label))
    else:
        all_names.append(LABEL_MAP.get(f"LABEL_{label}", f"Label {label}"))
colors_all = plt.cm.tab20(np.linspace(0, 1, len(all_labels)))
ax1.barh(all_names, all_labels.values, color=colors_all)
ax1.set_title('All 20 Categories (Full Distribution)', fontweight='bold', fontsize=12)
ax1.set_xlabel('Sample Count')
ax1.grid(True, alpha=0.3, axis='x')

# 2. Log Scale Distribution (to see rare classes)
ax2 = plt.subplot(2, 3, 2)
ax2.barh(all_names, all_labels.values, color=colors_all)
ax2.set_xscale('log')
ax2.set_title('Distribution (Log Scale - See Rare Classes)', fontweight='bold', fontsize=12)
ax2.set_xlabel('Sample Count (Log Scale)')
ax2.grid(True, alpha=0.3, axis='x')

# 3. Accuracy by Category (all 20)
ax3 = plt.subplot(2, 3, 3)
cat_accs = {}
for label_id in range(20):
    mask = y_valid == label_id
    if mask.sum() > 0:
        cat_acc = (y_pred[mask] == y_valid[mask]).mean() * 100
        cat_accs[LABEL_MAP.get(f"LABEL_{label_id}", "Unknown")] = cat_acc
    else:
        cat_accs[LABEL_MAP.get(f"LABEL_{label_id}", "Unknown")] = 0

sorted_accs = sorted(cat_accs.items(), key=lambda x: x[1], reverse=True)
cats_all, accs_all = zip(*sorted_accs)
ax3.bar(range(len(cats_all)), accs_all, color=plt.cm.RdYlGn(np.array(accs_all)/100))
ax3.set_xticks(range(len(cats_all)))
ax3.set_xticklabels(cats_all, rotation=90, fontsize=8)
ax3.set_title('Accuracy by Category (All 20)', fontweight='bold', fontsize=12)
ax3.set_ylabel('Accuracy (%)')
ax3.set_ylim(0, 100)
ax3.axhline(accuracy*100, color='red', linestyle='--', linewidth=2, label=f'Overall: {accuracy*100:.1f}%')
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3, axis='y')

# 4. Text Length by Category (Top 10)
ax4 = plt.subplot(2, 3, 4)
top_10_cats = label_counts.head(10).index.tolist()
top_10_names = []
for label in top_10_cats:
    if isinstance(label, str):
        top_10_names.append(LABEL_MAP.get(label, label))
    else:
        top_10_names.append(LABEL_MAP.get(f"LABEL_{label}", f"Label {label}"))
top_10_lengths = [train_df[train_df['label'] == l]['text_length'].mean() for l in top_10_cats]
ax4.bar(range(len(top_10_names)), top_10_lengths, color=plt.cm.Set3(np.linspace(0, 1, len(top_10_names))))
ax4.set_xticks(range(len(top_10_names)))
ax4.set_xticklabels(top_10_names, rotation=45, ha='right', fontsize=9)
ax4.set_title('Average Tweet Length (Top 10 Categories)', fontweight='bold', fontsize=12)
ax4.set_ylabel('Average Characters')
ax4.grid(True, alpha=0.3, axis='y')

# 5. Class Weight Visualization
ax5 = plt.subplot(2, 3, 5)
class_weights = [class_weight.get(i, 1) for i in range(20)]
cat_names_all = [LABEL_MAP.get(f"LABEL_{i}", "Unknown") for i in range(20)]
colors_weight = plt.cm.RdYlGn_r(np.array(class_weights) / max(class_weights))
ax5.bar(range(20), class_weights, color=colors_weight)
ax5.set_xticks(range(20))
ax5.set_xticklabels(cat_names_all, rotation=90, fontsize=8)
ax5.set_title('Class Weights (Balancing Rare Classes)', fontweight='bold', fontsize=12)
ax5.set_ylabel('Weight')
ax5.grid(True, alpha=0.3, axis='y')

# 6. Preprocessing Pipeline
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')
pipeline_text = """
🔧 TEXT PREPROCESSING PIPELINE

1. URL Removal
   Remove: http://, https://, www.
   
2. HTML Entities
   Remove: &amp;, &lt;, etc.
   
3. Mentions
   Remove: @username references
   
4. Hashtags
   Convert: #topic → topic
   
5. Normalization
   Normalize whitespace, lowercase
   
6. Stop Words
   Remove: the, a, is, are, etc.
   
7. TF-IDF Vectorization
   Features: 5,000 most important
   Weight: Term frequency × IDF
   
Result: Numerical vectors for ML
"""
ax6.text(0.05, 0.5, pipeline_text, fontsize=9, verticalalignment='center',
         family='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.6))

plt.tight_layout()
output_path2 = os.path.join(data_dir, 'twitter_detailed_dashboard.png')
plt.savefig(output_path2, dpi=300, bbox_inches='tight')
print(f"✅ Detailed dashboard saved: {output_path2}")

print("\n" + "="*80)
print("✅ DASHBOARD GENERATION COMPLETE!")
print("="*80)
plt.close('all')
