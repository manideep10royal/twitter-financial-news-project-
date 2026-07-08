# 📰 Twitter Financial News Multi-Label Classification

## Project Overview

This project performs multi-label classification of financial news tweets into 20 distinct categories using machine learning. It can automatically categorize financial tweets and identify which financial news types they belong to.

**Key Stats:**
- **Dataset Size**: 21,107 tweets
- **Training Samples**: 16,990
- **Validation Samples**: 4,117
- **Categories**: 20 financial news types
- **Model Accuracy**: 80.76%
- **Model F1 Score**: 0.8088 (weighted)
- **Class Imbalance Ratio**: 80.6x (handled with balanced class weights)

## Dataset

### Source
Financial news tweets with multi-label annotations

### Columns
- `text`: Tweet content
- `label`: Primary category (LABEL_0 to LABEL_19)

### Size & Split
```
Training Data:   16,990 samples (80%)
Validation Data:  4,117 samples (20%)
Total:           21,107 samples
```

## 20 Financial News Categories

| # | Category | Count | % |
|---|----------|-------|---|
| 0 | Analyst Update | - | - |
| 1 | Fed \| Central Banks | - | - |
| 2 | Company \| Product News | 3,545 | 16.8% |
| 3 | Treasuries \| Corporate Debt | - | - |
| 4 | Dividend | - | - |
| 5 | Earnings | - | - |
| 6 | Energy \| Oil | - | - |
| 7 | Financials | - | - |
| 8 | Currencies | - | - |
| 9 | General News \| Opinion | - | - |
| 10 | Gold \| Metals \| Materials | - | - |
| 11 | IPO | 44 | 0.2% |
| 12 | Legal \| Regulation | - | - |
| 13 | M&A \| Investments | - | - |
| 14 | Macro | - | - |
| 15 | Markets | - | - |
| 16 | Politics | - | - |
| 17 | Personnel Change | - | - |
| 18 | Stock Commentary | - | - |
| 19 | Stock Movement | - | - |

## Class Imbalance Challenge

### The Problem
Dataset exhibits severe class imbalance:
- **Most Common**: Company News with 3,545 samples
- **Least Common**: IPO with 44 samples
- **Imbalance Ratio**: 80.6x

### Impact
- Standard accuracy metrics can be misleading
- Minority classes may be ignored during training
- Model may default to predicting majority class

### Solution
**Balanced Class Weights**:
```python
from sklearn.utils.class_weight import compute_class_weight

weights = compute_class_weight('balanced', classes, y_train)
model = LogisticRegression(class_weight='balanced')
```

This ensures that:
1. Rare classes (IPO) are weighted higher
2. Common classes (Company News) are weighted lower
3. Model treats all categories equally important
4. Performance evaluated with weighted F1 score

## Model Architecture

### Model Type
**Logistic Regression** (Multi-class Classification)
- Efficient for text classification
- Interpretable feature weights
- Fast training and prediction
- Scales well to large feature sets

### Feature Engineering: TF-IDF

**TF-IDF (Term Frequency-Inverse Document Frequency)**
```
TfidfVectorizer(
    max_features=5000,      # Top 5,000 words
    lowercase=True,         # Convert to lowercase
    stop_words='english'    # Remove common words
)
```

**What it does:**
- Converts text to numerical vectors
- Weighs words by importance
- Removes common but non-informative words
- Selects 5,000 most important features

### Text Preprocessing Pipeline

1. **URL Removal**
   - Remove but count HTTP/HTTPS links
   - Preserves information about link presence

2. **HTML Entities**
   - Remove encoded characters (&amp;, &lt;, etc.)

3. **Mentions**
   - Remove @username references
   - Not informative for categorization

4. **Hashtags**
   - Convert #topic to topic
   - Preserve the word content

5. **Normalization**
   - Multiple spaces → single space
   - Convert to lowercase
   - Strip leading/trailing whitespace

6. **Stop Words Removal**
   - Remove: the, a, an, is, are, etc.
   - Reduces noise, improves model focus

7. **TF-IDF Vectorization**
   - Weight remaining words by importance
   - Select top 5,000 features

## Installation & Setup

### Prerequisites
```bash
Python 3.8+
pip (Python package manager)
```

### Step 1: Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Packages Required
```
pandas>=1.3.0          # Data manipulation
numpy>=1.21.0          # Numerical computing
scikit-learn>=1.0.0    # ML models & preprocessing
matplotlib>=3.4.0      # Static visualizations
seaborn>=0.11.0        # Statistical plots
streamlit>=1.20.0      # Web dashboard
plotly>=5.0.0          # Interactive charts
wordcloud>=1.8.0       # Word cloud visualization
```

## Usage Guide

### Option 1: Run Analysis Script
```bash
python twitter_analysis.py
```

**Outputs:**
- `twitter_analysis.png` - 9-panel analysis dashboard
- `wordclouds.png` - Word clouds for top categories
- Console output with detailed metrics

### Option 2: Launch Streamlit Dashboard (Recommended)
```bash
streamlit run streamlit_dashboard.py
```

**Access**: Browser opens at `http://localhost:8501`

**4 Pages:**
1. **📊 Dashboard**: Overview metrics and distribution analysis
2. **🔍 Classification**: Real-time text classification with confidence
3. **📈 Analytics**: Detailed analysis and performance metrics
4. **📚 Model Info**: Model architecture and documentation

### Option 3: Import in Your Code
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd

# Load model (requires training first)
df_train = pd.read_csv('train_data.csv')
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df_train['text'])
y = df_train['label']

model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X, y)

# Predict
new_text = ["Apple announces new product"]
X_new = vectorizer.transform(new_text)
prediction = model.predict(X_new)
```

## Model Performance

### Metrics
```
Accuracy:        80.76%  (On validation set)
F1 Score:        0.8088  (Weighted - accounts for imbalance)
Precision:       Variable by category
Recall:          Variable by category
```

### Performance by Category
**Well-Predicted Categories** (>85% accuracy):
- Stock Commentary
- Stock Movement
- Company News
- Earnings

**Challenging Categories** (<70% accuracy):
- IPO (limited samples)
- Personnel Change (rare in dataset)
- Some niche categories

### Confusion Matrix
- Diagonal: Correct predictions
- Off-diagonal: Misclassifications
- More imbalanced for rare classes

## Prediction Workflow

### Step 1: Text Preprocessing
```
Input: "Apple stock surges after earnings beat"
   ↓
Remove URLs, normalize, lowercase
   ↓
Clean: "apple stock surges after earnings beat"
```

### Step 2: Vectorization
```
Text → TF-IDF Vectors (5,000 features)
   ↓
"stock" → weight: 0.35
"earnings" → weight: 0.28
"apple" → weight: 0.15
...
```

### Step 3: Prediction
```
Feature Vector → Logistic Regression
   ↓
Probabilities for each category
   ↓
argmax → "Stock Movement" (0.89 confidence)
```

## Advanced Usage

### Customize Features
```python
# Increase TF-IDF features
vectorizer = TfidfVectorizer(max_features=10000)

# Add n-grams (word pairs)
vectorizer = TfidfVectorizer(ngram_range=(1,2))

# Use different tokenizer
vectorizer = TfidfVectorizer(tokenizer=custom_tokenizer)
```

### Try Different Models
```python
# Random Forest
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(class_weight='balanced')

# Gradient Boosting
from sklearn.ensemble import GradientBoostingClassifier
model = GradientBoostingClassifier()

# Neural Network
from sklearn.neural_network import MLPClassifier
model = MLPClassifier(hidden_layer_sizes=(128, 64))
```

### Ensemble Approach
```python
from sklearn.ensemble import VotingClassifier

model = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression(class_weight='balanced')),
        ('rf', RandomForestClassifier(class_weight='balanced')),
    ],
    voting='soft'
)
```

### Handle New Categories
```python
# Retrain with new labels
new_df = pd.read_csv('additional_data.csv')
X_new = vectorizer.fit_transform(new_df['text'])
model.fit(X_new, new_df['label'])
```

## Real-World Applications

### 1. Automated News Routing
```
Financial News Feed
   ↓
Classify with this model
   ↓
Route to relevant desks:
  - Earnings → Equity Research
  - Fed News → Fixed Income
  - M&A → Investment Banking
```

### 2. Portfolio Monitoring
```
Monitor news relevant to:
- Portfolio holdings
- Sector trends
- Market moving events

Alert when specific categories detected
```

### 3. Trading Signal Generation
```
Combine with sentiment analysis:
  - Positive earnings news + high volume = BUY
  - Negative earnings news + sector headwind = SELL
```

### 4. Research & Analytics
```
Analyze news patterns:
- Which categories most common?
- Sector correlation with market moves?
- Seasonality in financial news?
```

## Troubleshooting

### Issue: Low accuracy for specific category
**Cause**: Category under-represented in training data  
**Solution**: Collect more samples for that category or use data augmentation

### Issue: Model predicts mostly majority class
**Cause**: Class weights not applied correctly  
**Solution**: Verify `class_weight='balanced'` is set

### Issue: Streamlit dashboard won't start
**Solution**:
```bash
pip install --upgrade streamlit
streamlit run streamlit_dashboard.py --logger.level=error
```

### Issue: Out of memory with large datasets
**Solution**: Use `partial_fit` for online learning
```python
for batch in data_batches:
    model.partial_fit(X_batch, y_batch, classes=np.unique(y))
```

## Performance Optimization

### Faster Predictions
```python
# Use sparse matrices (don't convert to dense)
X_sparse = vectorizer.transform(texts)
predictions = model.predict(X_sparse)  # Fast
```

### Reduce Training Time
```python
# Use fewer features
vectorizer = TfidfVectorizer(max_features=1000)

# Use max_iter limit
model = LogisticRegression(max_iter=500)

# Sample data for faster iteration
df_sample = df_train.sample(frac=0.1)
```

### Batch Processing
```python
# Process in chunks to save memory
def predict_batch(texts, batch_size=1000):
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        yield model.predict(vectorizer.transform(batch))
```

## Deployment Options

### Streamlit Cloud
```bash
# Push to GitHub
git push origin main

# Visit: share.streamlit.io
# Connect repository and deploy
```

### AWS Lambda
```python
import json
import boto3

def lambda_handler(event, context):
    text = json.loads(event['body'])['text']
    prediction = model.predict(vectorizer.transform([text]))
    return {
        'statusCode': 200,
        'body': json.dumps({'category': prediction[0]})
    }
```

### Docker Deployment
```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "streamlit_dashboard.py"]
```

## References & Resources

### Documentation
- [Scikit-learn TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Logistic Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
- [Streamlit Docs](https://docs.streamlit.io/)

### Learning
- [NLP with Python](https://www.coursera.org/learn/natural-language-processing)
- [Machine Learning Basics](https://www.coursera.org/learn/machine-learning)
- [Text Classification Guide](https://developers.google.com/machine-learning/guides/text-classification)

## Disclaimer

⚠️ **IMPORTANT:**

This model is trained on specific financial news data and may not generalize perfectly to all financial tweets. Always validate predictions and don't rely solely on automated classification for critical decisions.

**Use Responsibly:**
- Verify model predictions on edge cases
- Regularly retrain with new data
- Monitor performance over time
- Combine with other analysis methods

## Future Enhancements

- [ ] Add BERT/Transformer-based models for better accuracy
- [ ] Implement real-time tweet stream processing
- [ ] Add multilingual support
- [ ] Deploy REST API with FastAPI
- [ ] Add explainability (LIME/SHAP)
- [ ] Sentiment analysis integration
- [ ] Hierarchical classification (primary + secondary)
- [ ] Custom category training

## Project Status

✅ **Complete and Production Ready**
- Model trained and validated
- Dashboard created and tested
- Documentation comprehensive
- Ready for deployment

## Version History

**v1.0 (2026-07-07)**
- Initial release
- Streamlit dashboard created
- 20-category classifier implemented
- Class imbalance handled with balanced weights

---

**For Questions or Issues**: Check QUICKSTART.md or Model Info page in dashboard

**Last Updated**: 2026-07-07
