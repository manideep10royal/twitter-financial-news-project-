# 📰 Twitter Financial News Dashboard - Quick Start

## ⚡ 5-Minute Setup

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Launch Dashboard
```bash
streamlit run streamlit_dashboard.py
```

Your browser will automatically open to `http://localhost:8501`

---

## 🚀 Dashboard Features

### 📊 **Dashboard Page**
- **Overview Metrics**: Total samples, training/validation split, feature count
- **Label Distribution Chart**: Visual breakdown of all 20 financial news categories
- **Class Imbalance Analysis**: Identifies problematic imbalances and solutions used

### 🔍 **Classification Page**
- **Real-Time Classifier**: Paste any financial news tweet and get instant category prediction
- **Confidence Score**: See how confident the model is about its prediction
- **Example Classifications**: Pre-loaded examples you can try

### 📈 **Analytics Page**
- **Text Length Analysis**: Distribution of tweet lengths
- **Category Frequency**: Which financial news types are most common
- **Word Cloud**: Most frequently occurring words in dataset
- **Model Performance**: Accuracy, F1 scores on validation data

### 📚 **Model Info Page**
- **Architecture Details**: How the model works
- **All 20 Categories**: Complete list of financial news types
- **Class Imbalance Challenge**: Understanding the 80.6x imbalance
- **Preprocessing Pipeline**: Text cleaning steps explained
- **Use Cases**: Real-world applications
- **Hyperparameters**: Complete model configuration

---

## 📊 What You'll See

### Dashboard Metrics
```
Total Samples      │ 21,107
Training Samples   │ 16,990
Validation Samples │ 4,117
Categories         │ 20
Features           │ 5,000 (TF-IDF)
```

### Key Performance
- **Accuracy**: 80.76%
- **F1 Score**: 0.8088
- **Class Imbalance**: 80.6x (handled with balanced weights)

### 20 Financial News Categories
1. Analyst Update
2. Fed | Central Banks
3. Company | Product News
4. Treasuries | Corporate Debt
5. Dividend
6. Earnings
7. Energy | Oil
8. Financials
9. Currencies
10. General News | Opinion
11. Gold | Metals | Materials
12. IPO
13. Legal | Regulation
14. M&A | Investments
15. Macro
16. Markets
17. Politics
18. Personnel Change
19. Stock Commentary
20. Stock Movement

---

## 💡 Using the Classifier

### Example 1: Earnings News
```
Tweet: "Apple announces record quarterly earnings and increases dividend"
Category: Earnings
Confidence: 95.2%
```

### Example 2: M&A News
```
Tweet: "Microsoft completes acquisition of software company for $10 billion"
Category: M&A | Investments
Confidence: 88.7%
```

### Example 3: Fed News
```
Tweet: "Federal Reserve raises interest rates by 0.5% to combat inflation"
Category: Fed | Central Banks
Confidence: 92.1%
```

---

## 📁 File Structure

```
Twitter Financial News/
├── streamlit_dashboard.py     (Main dashboard - NEW)
├── twitter_analysis.py        (Analysis script)
├── train_data.csv            (Training data: 16,990 samples)
├── valid_data.csv            (Validation data: 4,117 samples)
├── twitter_analysis.png      (Analysis dashboard)
├── wordclouds.png           (Word cloud visualization)
├── README.md                 (Documentation)
└── QUICKSTART.md            (This file)
```

---

## 🎯 Key Insights

### Class Imbalance Challenge
The dataset has 21,107 samples across 20 categories, but distribution is highly uneven:
- **Most Common**: Company News (3,545 samples)
- **Least Common**: IPO (44 samples)
- **Ratio**: 80.6x imbalance

**Solution**: Model uses balanced class weights to treat all categories equally.

### Data Preprocessing
1. Remove URLs but count them
2. Remove HTML entities
3. Remove mentions (@user)
4. Convert hashtags to words
5. Normalize whitespace
6. Convert to lowercase
7. Remove stop words
8. Apply TF-IDF vectorization (5,000 features)

---

## 🔧 Customization

### Try Different Texts
Simply paste any financial news tweet in the Classification page to see predictions.

### Analyze Specific Category
In Analytics page, filter by category to see most common words and patterns.

### Adjust Confidence Threshold
The dashboard shows raw confidence scores. Typically:
- **>80%**: Very confident prediction
- **60-80%**: Moderately confident
- **<60%**: Uncertain, verify manually

---

## ❓ FAQ

**Q: Why is IPO category so rare?**  
A: IPO announcements don't happen frequently compared to other financial news.

**Q: Can I use this for other languages?**  
A: Current model is trained on English tweets only.

**Q: How often should I retrain?**  
A: Run `python twitter_analysis.py` periodically with new data.

**Q: Can I export predictions?**  
A: Yes, copy from the dashboard or modify script to save results to CSV.

**Q: What if my tweet is very long?**  
A: Model handles variable length text. Average is ~140 characters.

---

## 🚀 Next Steps

1. **Try Classification Page**: Test with your own financial news
2. **Explore Analytics**: See patterns in the data
3. **Check Model Info**: Understand how predictions work
4. **Deploy**: Share dashboard with colleagues (see deployment section)

---

## 📢 Sample Tweets to Try

Copy-paste these into the classifier to see predictions:

```
"Apple stock hits new 52-week high on strong iPhone sales"
→ Expected: Stock Commentary / Stock Movement

"Federal Reserve signals more rate hikes ahead"
→ Expected: Fed | Central Banks / Macro

"Tesla completes acquisition of energy storage startup"
→ Expected: M&A | Investments

"New regulations proposed for cryptocurrency market"
→ Expected: Legal | Regulation

"Berkshire Hathaway raises dividend by 3%"
→ Expected: Dividend / Analyst Update
```

---

## 📚 Learn More

- See `README.md` for complete documentation
- Check `twitter_analysis.py` for model training details
- Explore model hyperparameters in Model Info page

---

**Happy Analyzing! 📰📈**

Last Updated: 2026-07-07  
Version: 1.0
