import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os
from collections import Counter
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')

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

# ==================== 1. DATA LOADING ====================
print("="*80)
print("TWITTER FINANCIAL NEWS MULTI-LABEL CLASSIFICATION ANALYSIS")
print("="*80)

data_dir = os.path.dirname(__file__)
print("\n📂 Loading datasets...")

train_df = pd.read_csv(os.path.join(data_dir, 'train_data.csv'))
valid_df = pd.read_csv(os.path.join(data_dir, 'valid_data.csv'))

print(f"✓ Train data: {train_df.shape[0]} samples")
print(f"✓ Valid data: {valid_df.shape[0]} samples")
print(f"✓ Total: {train_df.shape[0] + valid_df.shape[0]} samples")

# ==================== 2. TEXT PROCESSING FUNCTIONS ====================
def extract_urls(text):
    """Extract all URLs from text"""
    url_pattern = r'https?://[^\s]+'
    urls = re.findall(url_pattern, text)
    return urls

def clean_text(text):
    """Clean and preprocess text"""
    # Remove URLs but keep count
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # Remove HTML entities
    text = re.sub(r'&\w+;', '', text)
    
    # Remove mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Remove hashtags but keep the word
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Convert to lowercase
    text = text.lower().strip()
    
    return text

# ==================== 3. DATA PREPARATION ====================
print("\n🔧 DATA PREPARATION")
print("-" * 80)

# Extract URLs before cleaning
train_df['urls'] = train_df['text'].apply(lambda x: extract_urls(x))
train_df['url_count'] = train_df['urls'].apply(len)

valid_df['urls'] = valid_df['text'].apply(lambda x: extract_urls(x))
valid_df['url_count'] = valid_df['urls'].apply(len)

# Clean text
train_df['clean_text'] = train_df['text'].apply(clean_text)
valid_df['clean_text'] = valid_df['text'].apply(clean_text)

# Add text length features
train_df['text_length'] = train_df['clean_text'].apply(len)
train_df['word_count'] = train_df['clean_text'].apply(lambda x: len(x.split()))

valid_df['text_length'] = valid_df['clean_text'].apply(len)
valid_df['word_count'] = valid_df['clean_text'].apply(lambda x: len(x.split()))

# Add label names
train_df['label_name'] = train_df['label'].map(lambda x: LABEL_MAP.get(f'LABEL_{x}', f'LABEL_{x}'))
valid_df['label_name'] = valid_df['label'].map(lambda x: LABEL_MAP.get(f'LABEL_{x}', f'LABEL_{x}'))

print(f"✓ URLs extracted and counted")
print(f"✓ Text cleaned and preprocessed")
print(f"✓ Text length and word count calculated")
print(f"✓ Label names mapped")

# ==================== 4. EXPLORATORY DATA ANALYSIS ====================
print("\n📊 EXPLORATORY DATA ANALYSIS")
print("-" * 80)

print("\n1️⃣ OVERALL STATISTICS:")
print(f"  Train set - Mean text length: {train_df['text_length'].mean():.0f} characters")
print(f"  Train set - Mean word count: {train_df['word_count'].mean():.0f} words")
print(f"  Train set - URLs present: {(train_df['url_count'] > 0).sum()} ({(train_df['url_count'] > 0).sum()/len(train_df)*100:.1f}%)")
print(f"\n  Valid set - Mean text length: {valid_df['text_length'].mean():.0f} characters")
print(f"  Valid set - Mean word count: {valid_df['word_count'].mean():.0f} words")
print(f"  Valid set - URLs present: {(valid_df['url_count'] > 0).sum()} ({(valid_df['url_count'] > 0).sum()/len(valid_df)*100:.1f}%)")

print("\n2️⃣ CLASS DISTRIBUTION ANALYSIS:")
print("\nTrain Data:")
train_label_dist = train_df['label'].value_counts().sort_index()
imbalance_ratio = train_label_dist.max() / train_label_dist.min()
print(f"  Total unique labels: {len(train_label_dist)}")
print(f"  Imbalance ratio (max/min): {imbalance_ratio:.1f}x")
print(f"\n  Top 5 labels:")
for label in train_df['label'].value_counts().head(5).index:
    count = train_label_dist[label]
    pct = count / len(train_df) * 100
    label_name = LABEL_MAP.get(f'LABEL_{label}', f'LABEL_{label}')
    print(f"    Label {label} ({label_name}): {count:4d} ({pct:5.1f}%)")

print(f"\n  Bottom 5 labels (rare):")
for label in train_df['label'].value_counts().tail(5).index:
    count = train_label_dist[label]
    pct = count / len(train_df) * 100
    label_name = LABEL_MAP.get(f'LABEL_{label}', f'LABEL_{label}')
    print(f"    Label {label} ({label_name}): {count:4d} ({pct:5.1f}%)")

print("\n3️⃣ SAMPLE TEXTS:")
print("\nSample from each top category:")
for label in train_df['label'].value_counts().head(3).index:
    sample = train_df[train_df['label'] == label].iloc[0]
    label_name = LABEL_MAP.get(f'LABEL_{label}', f'LABEL_{label}')
    print(f"\n  Label {label} ({label_name}):")
    print(f"  Original: {sample['text'][:70]}...")
    print(f"  Cleaned: {sample['clean_text'][:70]}...")

# ==================== 5. FEATURE ENGINEERING ====================
print("\n\n🔨 FEATURE ENGINEERING")
print("-" * 80)

# Combine train and valid for vectorization
print("\nTF-IDF Vectorization:")
vectorizer = TfidfVectorizer(max_features=5000, min_df=2, max_df=0.8)

# Fit on train data
X_train_tfidf = vectorizer.fit_transform(train_df['clean_text'])
X_valid_tfidf = vectorizer.transform(valid_df['clean_text'])

print(f"✓ Vocabulary size: {len(vectorizer.get_feature_names_out())}")
print(f"✓ Train TF-IDF matrix shape: {X_train_tfidf.shape}")
print(f"✓ Valid TF-IDF matrix shape: {X_valid_tfidf.shape}")

# Get top features
feature_names = vectorizer.get_feature_names_out()
top_indices = np.argsort(X_train_tfidf.sum(axis=0).A1)[-10:]
print(f"\nTop 10 important features (words):")
for idx in reversed(top_indices):
    print(f"  - {feature_names[idx]}")

# ==================== 6. MODEL TRAINING ====================
print("\n\n🤖 MODEL TRAINING")
print("-" * 80)

y_train = train_df['label'].values
y_valid = valid_df['label'].values

# Handle class imbalance
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(class_weights))

print(f"Training Logistic Regression with balanced class weights...")

# Train model
model = LogisticRegression(
    max_iter=1000,
    class_weight=class_weight_dict,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_tfidf, y_train)

# Predictions
y_train_pred = model.predict(X_train_tfidf)
y_valid_pred = model.predict(X_valid_tfidf)

print(f"✓ Model trained successfully")

# ==================== 7. MODEL EVALUATION ====================
print("\n\n📈 MODEL EVALUATION")
print("-" * 80)

train_accuracy = accuracy_score(y_train, y_train_pred)
valid_accuracy = accuracy_score(y_valid, y_valid_pred)
train_f1 = f1_score(y_train, y_train_pred, average='weighted')
valid_f1 = f1_score(y_valid, y_valid_pred, average='weighted')

print(f"\nPerformance Metrics:")
print(f"  Train Accuracy: {train_accuracy:.4f}")
print(f"  Valid Accuracy: {valid_accuracy:.4f}")
print(f"  Train F1 (weighted): {train_f1:.4f}")
print(f"  Valid F1 (weighted): {valid_f1:.4f}")

print(f"\nClassification Report (Validation Set):")
print(classification_report(y_valid, y_valid_pred, 
                          target_names=[LABEL_MAP.get(f'LABEL_{i}', f'LABEL_{i}') for i in range(20)]))

# ==================== 8. DATA VISUALIZATION ====================
print("\n\n📊 GENERATING VISUALIZATIONS")
print("-" * 80)

fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# Plot 1: Label Distribution (Train)
ax1 = fig.add_subplot(gs[0, 0])
label_counts_train = train_df['label'].value_counts().sort_index()
colors = plt.cm.tab20(np.linspace(0, 1, 20))
ax1.bar(label_counts_train.index, label_counts_train.values, color=colors)
ax1.set_title('Train Set - Label Distribution', fontweight='bold')
ax1.set_xlabel('Label ID')
ax1.set_ylabel('Count')
ax1.tick_params(axis='x', rotation=45)

# Plot 2: Label Distribution (Valid)
ax2 = fig.add_subplot(gs[0, 1])
label_counts_valid = valid_df['label'].value_counts().sort_index()
ax2.bar(label_counts_valid.index, label_counts_valid.values, color=colors)
ax2.set_title('Valid Set - Label Distribution', fontweight='bold')
ax2.set_xlabel('Label ID')
ax2.set_ylabel('Count')
ax2.tick_params(axis='x', rotation=45)

# Plot 3: Class Imbalance
ax3 = fig.add_subplot(gs[0, 2])
imbalance_data = label_counts_train.sort_values()
ax3.barh(imbalance_data.index, imbalance_data.values, color=colors[imbalance_data.index])
ax3.set_title('Class Imbalance Analysis', fontweight='bold')
ax3.set_xlabel('Number of Samples')
ax3.set_ylabel('Label ID')

# Plot 4: Text Length Distribution
ax4 = fig.add_subplot(gs[1, 0])
ax4.hist([train_df['text_length'], valid_df['text_length']], 
         bins=50, label=['Train', 'Valid'], alpha=0.7, color=['#2E86DE', '#A23B72'])
ax4.set_title('Text Length Distribution', fontweight='bold')
ax4.set_xlabel('Text Length (characters)')
ax4.set_ylabel('Frequency')
ax4.legend()

# Plot 5: Word Count Distribution
ax5 = fig.add_subplot(gs[1, 1])
ax5.hist([train_df['word_count'], valid_df['word_count']], 
         bins=50, label=['Train', 'Valid'], alpha=0.7, color=['#F18F01', '#C73E1D'])
ax5.set_title('Word Count Distribution', fontweight='bold')
ax5.set_xlabel('Word Count')
ax5.set_ylabel('Frequency')
ax5.legend()

# Plot 6: URL Presence
ax6 = fig.add_subplot(gs[1, 2])
url_data = pd.DataFrame({
    'Train': [(train_df['url_count'] > 0).sum(), (train_df['url_count'] == 0).sum()],
    'Valid': [(valid_df['url_count'] > 0).sum(), (valid_df['url_count'] == 0).sum()]
}, index=['With URLs', 'Without URLs'])
url_data.T.plot(kind='bar', ax=ax6, color=['#F72585', '#7209B7'])
ax6.set_title('URL Presence in Tweets', fontweight='bold')
ax6.set_xlabel('Dataset')
ax6.set_ylabel('Count')
ax6.legend(title='Status')
ax6.tick_params(axis='x', rotation=0)

# Plot 7: Confusion Matrix (smaller, top predictions)
ax7 = fig.add_subplot(gs[2, 0])
cm = confusion_matrix(y_valid, y_valid_pred)
# Show only confusion for top 10 labels
top_labels = train_df['label'].value_counts().head(10).index.tolist()
cm_subset = cm[np.ix_(top_labels, top_labels)]
sns.heatmap(cm_subset, annot=True, fmt='d', cmap='Blues', ax=ax7, cbar=False)
ax7.set_title('Confusion Matrix (Top 10 Labels)', fontweight='bold')
ax7.set_xlabel('Predicted')
ax7.set_ylabel('Actual')

# Plot 8: Model Accuracy by Label
ax8 = fig.add_subplot(gs[2, 1])
label_accuracy = []
for label in range(20):
    mask = y_valid == label
    if mask.sum() > 0:
        acc = accuracy_score(y_valid[mask], y_valid_pred[mask])
        label_accuracy.append(acc)
    else:
        label_accuracy.append(0)

colors_acc = plt.cm.RdYlGn(np.array(label_accuracy))
ax8.barh(range(20), label_accuracy, color=colors_acc)
ax8.set_title('Per-Label Accuracy', fontweight='bold')
ax8.set_xlabel('Accuracy')
ax8.set_ylabel('Label ID')
ax8.set_xlim([0, 1])

# Plot 9: Feature Importance (Top 20)
ax9 = fig.add_subplot(gs[2, 2])
feature_importance = np.abs(model.coef_).mean(axis=0)
top_features_idx = np.argsort(feature_importance)[-15:]
top_features_names = feature_names[top_features_idx]
top_features_importance = feature_importance[top_features_idx]

ax9.barh(range(len(top_features_names)), top_features_importance, color=plt.cm.viridis(np.linspace(0, 1, len(top_features_names))))
ax9.set_yticks(range(len(top_features_names)))
ax9.set_yticklabels(top_features_names)
ax9.set_title('Top 15 Important Features', fontweight='bold')
ax9.set_xlabel('Mean Absolute Coefficient')

plt.suptitle('Twitter Financial News Classification Analysis', fontsize=18, fontweight='bold', y=0.995)
output_path = os.path.join(data_dir, 'twitter_analysis.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Main dashboard saved to: {output_path}")

# Generate Word Cloud
print("\nGenerating Word Cloud...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Overall word cloud
ax_wc1 = axes[0, 0]
all_text = ' '.join(train_df['clean_text'])
wordcloud = WordCloud(width=400, height=300, background_color='white', 
                      colormap='viridis', max_words=100).generate(all_text)
ax_wc1.imshow(wordcloud, interpolation='bilinear')
ax_wc1.set_title('Word Cloud - All Texts', fontweight='bold')
ax_wc1.axis('off')

# Top label word cloud
ax_wc2 = axes[0, 1]
top_label_idx = train_df['label'].value_counts().index[0]
top_label_text = ' '.join(train_df[train_df['label'] == top_label_idx]['clean_text'])
top_label_name = LABEL_MAP.get(f'LABEL_{top_label_idx}', f'LABEL_{top_label_idx}')
wordcloud2 = WordCloud(width=400, height=300, background_color='white',
                       colormap='plasma', max_words=100).generate(top_label_text)
ax_wc2.imshow(wordcloud2, interpolation='bilinear')
ax_wc2.set_title(f'Word Cloud - Label {top_label_idx} ({top_label_name})', fontweight='bold')
ax_wc2.axis('off')

# Second top label word cloud
ax_wc3 = axes[1, 0]
second_label_idx = train_df['label'].value_counts().index[1]
second_label_text = ' '.join(train_df[train_df['label'] == second_label_idx]['clean_text'])
second_label_name = LABEL_MAP.get(f'LABEL_{second_label_idx}', f'LABEL_{second_label_idx}')
wordcloud3 = WordCloud(width=400, height=300, background_color='white',
                       colormap='coolwarm', max_words=100).generate(second_label_text)
ax_wc3.imshow(wordcloud3, interpolation='bilinear')
ax_wc3.set_title(f'Word Cloud - Label {second_label_idx} ({second_label_name})', fontweight='bold')
ax_wc3.axis('off')

# Third top label word cloud
ax_wc4 = axes[1, 1]
third_label_idx = train_df['label'].value_counts().index[2]
third_label_text = ' '.join(train_df[train_df['label'] == third_label_idx]['clean_text'])
third_label_name = LABEL_MAP.get(f'LABEL_{third_label_idx}', f'LABEL_{third_label_idx}')
wordcloud4 = WordCloud(width=400, height=300, background_color='white',
                       colormap='Spectral', max_words=100).generate(third_label_text)
ax_wc4.imshow(wordcloud4, interpolation='bilinear')
ax_wc4.set_title(f'Word Cloud - Label {third_label_idx} ({third_label_name})', fontweight='bold')
ax_wc4.axis('off')

plt.tight_layout()
wordcloud_path = os.path.join(data_dir, 'wordclouds.png')
plt.savefig(wordcloud_path, dpi=300, bbox_inches='tight')
print(f"✓ Word clouds saved to: {wordcloud_path}")

# ==================== 9. SUMMARY ====================
print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\n📊 Dataset Summary:")
print(f"  Total samples: {len(train_df) + len(valid_df):,}")
print(f"  Train: {len(train_df):,} | Valid: {len(valid_df):,}")
print(f"  Unique labels: 20")
print(f"  Class imbalance ratio: {imbalance_ratio:.1f}x")

print(f"\n📈 Model Performance:")
print(f"  Validation Accuracy: {valid_accuracy:.4f}")
print(f"  Weighted F1 Score: {valid_f1:.4f}")
print(f"  Feature count: {X_train_tfidf.shape[1]}")

print(f"\n📁 Output Files:")
print(f"  - twitter_analysis.png")
print(f"  - wordclouds.png")

print("\n" + "="*80)
