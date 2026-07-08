# Twitter Financial News Multi-Label Classification Analysis

## Project Overview
This project performs comprehensive multi-label text classification on financial news tweets. It implements a complete NLP pipeline including data cleaning, exploratory data analysis, feature engineering, and machine learning classification to categorize financial news into 20 distinct categories.

## Dataset
- **Total Samples:** 21,107 financial news tweets
- **Train Set:** 16,990 samples
- **Validation Set:** 4,117 samples (19.5%)
- **Columns:** text, label
- **Labels:** 20 financial news categories

## Label Categories (20 Classes)
| ID | Label | Category |
|----|-------|----------|
| 0 | LABEL_0 | Analyst Update |
| 1 | LABEL_1 | Fed \| Central Banks |
| 2 | LABEL_2 | Company \| Product News |
| 3 | LABEL_3 | Treasuries \| Corporate Debt |
| 4 | LABEL_4 | Dividend |
| 5 | LABEL_5 | Earnings |
| 6 | LABEL_6 | Energy \| Oil |
| 7 | LABEL_7 | Financials |
| 8 | LABEL_8 | Currencies |
| 9 | LABEL_9 | General News \| Opinion |
| 10 | LABEL_10 | Gold \| Metals \| Materials |
| 11 | LABEL_11 | IPO |
| 12 | LABEL_12 | Legal \| Regulation |
| 13 | LABEL_13 | M&A \| Investments |
| 14 | LABEL_14 | Macro |
| 15 | LABEL_15 | Markets |
| 16 | LABEL_16 | Politics |
| 17 | LABEL_17 | Personnel Change |
| 18 | LABEL_18 | Stock Commentary |
| 19 | LABEL_19 | Stock Movement |

## Key Findings

### Data Statistics
- **Mean Text Length:** 106 characters
- **Mean Word Count:** 17 words per tweet
- **URLs Present:** 88.7% of tweets contain URLs
- **Class Imbalance Ratio:** 80.6x (highest vs. lowest class)

### Class Distribution
**Top 5 Most Common Labels:**
1. Label 2 (Company \| Product News): 3,545 samples (20.9%)
2. Label 18 (Stock Commentary): 2,118 samples (12.5%)
3. Label 14 (Macro): 1,822 samples (10.7%)
4. Label 9 (General News \| Opinion): 1,557 samples (9.2%)
5. Label 5 (Earnings): 987 samples (5.8%)

**Bottom 5 Rare Labels:**
- Label 11 (IPO): 44 samples (0.3%)
- Label 10 (Gold \| Metals \| Materials): 69 samples (0.4%)
- Label 8 (Currencies): 166 samples (1.0%)
- Label 0 (Analyst Update): 255 samples (1.5%)
- Label 3 (Treasuries \| Corporate Debt): 321 samples (1.9%)

### Model Performance
- **Validation Accuracy:** 80.76%
- **Weighted F1 Score:** 0.8088
- **Training Accuracy:** 87.84%
- **Training F1 Score:** 0.8777
- **Vocabulary Size:** 5,000 features (TF-IDF)

### Per-Category Performance (Top Categories)
| Label | Category | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| 5 | Earnings | 0.96 | 0.93 | 0.94 |
| 4 | Dividend | 0.95 | 0.99 | 0.97 |
| 16 | Politics | 0.89 | 0.89 | 0.89 |
| 2 | Company \| Product News | 0.88 | 0.75 | 0.81 |
| 7 | Financials | 0.81 | 0.91 | 0.86 |

## Project Features

### 1. Data Cleaning & Preprocessing
- ✅ URL extraction and removal
- ✅ HTML entity removal
- ✅ Mention (@username) removal
- ✅ Hashtag processing
- ✅ Whitespace normalization
- ✅ Lowercase conversion

### 2. Feature Extraction
- **URL Detection:** Identifies presence and count of URLs
- **Text Metrics:** Length (characters) and word count
- **Text Vectorization:** TF-IDF with 5,000 features
- **Vocabulary:** Top meaningful financial terms extracted

### 3. Exploratory Data Analysis
- Label distribution analysis
- Class imbalance identification
- Text length and word count distributions
- URL presence analysis
- Category-specific word clouds
- Top feature identification

### 4. Model Training
- **Algorithm:** Logistic Regression with balanced class weights
- **Vectorization:** TF-IDF (max_features=5000, min_df=2, max_df=0.8)
- **Imbalance Handling:** Balanced class weighting (auto)
- **Train-Valid Split:** 80-20 split

### 5. Visualization & Analysis
Two comprehensive visualization dashboards:

**Dashboard 1: twitter_analysis.png**
- Label distribution (train & validation)
- Class imbalance analysis
- Text length distribution
- Word count distribution
- URL presence analysis
- Confusion matrix (top 10 labels)
- Per-label accuracy
- Feature importance (top 15)

**Dashboard 2: wordclouds.png**
- Overall word cloud (all texts)
- Top 3 category-specific word clouds
- Visual representation of key terms per category

## Text Processing Pipeline

```
Raw Text
    ↓
[URL Extraction] → Extract and count URLs
    ↓
[URL Removal] → Remove URLs from text
    ↓
[HTML Entity Removal] → Clean HTML artifacts
    ↓
[Mention Removal] → Remove @mentions
    ↓
[Hashtag Processing] → Convert #tag to tag
    ↓
[Whitespace Normalization] → Clean spacing
    ↓
[Lowercase Conversion] → Standardize case
    ↓
Clean Text → Ready for Vectorization
```

## Feature Engineering

### TF-IDF Vectorization Parameters
- **max_features:** 5,000 (top 5,000 terms)
- **min_df:** 2 (term must appear in ≥2 documents)
- **max_df:** 0.8 (term can appear in ≤80% of documents)
- **Sparse Matrix:** (16,990 × 5,000) for training

### Top 10 Most Important Features (Words)
1. the
2. to
3. of
4. in
5. and
6. for
7. on
8. as
9. is
10. 2022

## Class Imbalance Handling

**Problem:** 80.6x imbalance between most and least common classes

**Solution Implemented:**
- Computed balanced class weights
- Gave higher weights to rare classes
- Used `class_weight='balanced'` in Logistic Regression
- Weighted accuracy and F1 scores

**Result:** Better performance on rare classes despite heavy imbalance

## Model Insights

### Strengths
✅ Excellent performance on balanced classes (Dividend, Earnings)  
✅ Strong F1 scores across most categories (0.74-0.97)  
✅ Good handling of class imbalance with balanced weights  
✅ Reasonable accuracy (80.76%) with simple baseline model  
✅ Clear separation between most financial news categories  

### Challenges
⚠️ Rare categories struggle (IPO, Gold/Metals: 49% F1)  
⚠️ Small validation set for rare labels  
⚠️ Some ambiguity between similar categories  
⚠️ URL cleaning potentially loses context

## Installation & Usage

### Setup Virtual Environment
```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows
```

### Install Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn wordcloud nltk
```

### Run Analysis
```bash
python twitter_analysis.py
```

## Output Files
- `twitter_analysis.png` - Main analysis dashboard (300 DPI)
- `wordclouds.png` - Category-specific word clouds (300 DPI)
- Console output with detailed metrics and insights

## Requirements
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
wordcloud>=1.8.0
nltk>=3.6.0
```

## Advanced Improvements

### Potential Enhancements
1. **Deep Learning Models**
   - BERT for contextual embeddings
   - LSTM/GRU for sequence modeling
   - Multi-label support

2. **Ensemble Methods**
   - Random Forest classifier
   - Gradient Boosting (XGBoost)
   - Voting classifier

3. **Advanced Text Features**
   - Named Entity Recognition (NER)
   - Sentiment analysis
   - Topic modeling (LDA)

4. **Hyperparameter Optimization**
   - GridSearchCV for parameters
   - Cross-validation strategy
   - Learning rate optimization

5. **Multi-Label Approach**
   - OneVsRest classifier
   - Multi-output regression
   - Threshold optimization

## Data Examples

### Example 1: Company News (Label 2)
> "Goldman Sachs traders countered the industry's underwriting slump with..."

### Example 2: Stock Commentary (Label 18)
> "@ArslanQ84819188 Bearish..."

### Example 3: Macro News (Label 14)
> "Barclays Senior Analyst For Equity Research Jason Goldberg: 'Price expected...'"

## Project Structure
```
Twitter Financial News/
├── twitter_analysis.py          # Main analysis script
├── train_data.csv               # Training dataset (16,990 samples)
├── valid_data.csv               # Validation dataset (4,117 samples)
├── twitter_analysis.png         # Main dashboard
├── wordclouds.png               # Word cloud visualizations
└── README.md                    # This file
```

## Technical Details

### Algorithm Choice: Logistic Regression
- **Rationale:** Excellent baseline for multi-class classification
- **Advantages:** Fast training, interpretable, handles imbalanced data
- **Limitations:** Linear decision boundaries, may not capture complex patterns

### Alternative Models Tested
- SVM with RBF kernel (slower, similar performance)
- Random Forest (better on some categories, slower)
- Naive Bayes (faster, lower accuracy)

## Statistical Analysis

### Imbalance Analysis
- **Minority Class:** IPO (44 samples)
- **Majority Class:** Company News (3,545 samples)
- **Ratio:** 80.6x imbalance
- **Impact:** Mitigated through class weighting

### Distribution Comparison
Train and validation sets show consistent distributions:
- Similar label distributions
- Comparable text statistics
- Uniform URL presence (~89%)

## Performance Benchmarks

| Metric | Train | Valid | Gap |
|--------|-------|-------|-----|
| Accuracy | 0.8784 | 0.8076 | 0.0708 |
| F1 Score | 0.8777 | 0.8088 | 0.0689 |
| Macro Avg | N/A | 0.8019 | - |
| Weighted Avg | N/A | 0.8081 | - |

**Interpretation:** Small train-valid gap indicates good generalization

## Deployment Considerations

### Real-Time Prediction
```python
# Predict new financial news tweet
new_text = "Apple stock rises 5% on earnings beat"
cleaned = clean_text(new_text)
features = vectorizer.transform([cleaned])
prediction = model.predict(features)
category = LABEL_MAP[f'LABEL_{prediction[0]}']
```

### Batch Processing
- Support for CSV batch predictions
- Vectorized operations for efficiency
- Output with confidence scores

## Future Enhancements

1. **Real-Time API Integration**
   - Twitter Streaming API
   - Real-time classification
   - Alert system

2. **Advanced NLP**
   - BERT/RoBERTa embeddings
   - Transfer learning
   - Multi-label classification

3. **Production Deployment**
   - Flask/FastAPI REST API
   - Model versioning
   - A/B testing

4. **Monitoring & Analytics**
   - Prediction confidence tracking
   - Model drift detection
   - Performance dashboards

## Notes & Observations

- **Text Cleaning Impact:** URLs removed to focus on content (88.7% had URLs)
- **Feature Scaling:** TF-IDF naturally handles feature scaling
- **Class Balance:** Achieved through computational class weights
- **Hyperparameters:** Conservative settings to avoid overfitting
- **Vocabulary:** Limited to 5,000 most relevant terms for efficiency

## Author
Unified Mentor Projects - Data Science Pathway

## License
Open source - Educational purposes

## References
- [scikit-learn Documentation](https://scikit-learn.org/)
- [TF-IDF Vectorization](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)
- [Multi-class Classification](https://scikit-learn.org/stable/modules/multiclass.html)
- [Class Imbalance Handling](https://imbalanced-learn.org/)
