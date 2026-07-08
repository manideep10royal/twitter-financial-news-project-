import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os
import re
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')

# ==================== STREAMLIT CONFIGURATION ====================
st.set_page_config(
    page_title="Financial News Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    .label-box {
        background-color: #e8f4f8;
        padding: 10px;
        border-radius: 5px;
        margin: 5px;
        display: inline-block;
    }
    </style>
""", unsafe_allow_html=True)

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

LABEL_COLORS = {
    "Analyst Update": "#1f77b4",
    "Fed | Central Banks": "#ff7f0e",
    "Company | Product News": "#2ca02c",
    "Treasuries | Corporate Debt": "#d62728",
    "Dividend": "#9467bd",
    "Earnings": "#8c564b",
    "Energy | Oil": "#e377c2",
    "Financials": "#7f7f7f",
    "Currencies": "#bcbd22",
    "General News | Opinion": "#17becf",
    "Gold | Metals | Materials": "#aec7e8",
    "IPO": "#ffbb78",
    "Legal | Regulation": "#98df8a",
    "M&A | Investments": "#ff9896",
    "Macro": "#c5b0d5",
    "Markets": "#c49c94",
    "Politics": "#f7b6d2",
    "Personnel Change": "#c7c7c7",
    "Stock Commentary": "#dbbd2f",
    "Stock Movement": "#9edae5"
}

# ==================== HELPER FUNCTIONS ====================

def clean_text(text):
    """Clean and preprocess text"""
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'&\w+;', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()

@st.cache_data
def load_data():
    """Load training and validation data"""
    data_dir = os.path.dirname(__file__) if os.path.dirname(__file__) else "."
    try:
        train_df = pd.read_csv(os.path.join(data_dir, 'train_data.csv'))
        valid_df = pd.read_csv(os.path.join(data_dir, 'valid_data.csv'))
        return train_df, valid_df
    except:
        return None, None

@st.cache_resource
def train_model(train_df):
    """Train the classification model"""
    if train_df is None:
        return None, None, None, None
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=5000, lowercase=True, stop_words='english')
    X_train = vectorizer.fit_transform([clean_text(str(t)) for t in train_df['text']])
    
    # Extract labels (convert LABEL_X to numeric)
    y_train = train_df['label'].apply(lambda x: int(x.split('_')[1])).values
    
    # Compute class weights for imbalanced data
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight = {c: w for c, w in zip(classes, weights)}
    
    # Train model
    model = LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=42)
    model.fit(X_train, y_train)
    
    return model, vectorizer, y_train, X_train

def predict_label(text, model, vectorizer):
    """Predict label for given text"""
    if model is None:
        return None, None
    
    clean = clean_text(text)
    X = vectorizer.transform([clean])
    pred = model.predict(X)[0]
    pred_proba = model.predict_proba(X)[0]
    
    label_key = f"LABEL_{pred}"
    label_name = LABEL_MAP.get(label_key, "Unknown")
    confidence = pred_proba[pred] * 100
    
    return label_name, confidence

# ==================== SIDEBAR NAVIGATION ====================
st.sidebar.title("📰 Financial News Classifier")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Select Page:",
    ["📊 Dashboard", "🔍 Classification", "📈 Analytics", "📚 Model Info"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Multi-label classification of financial news tweets into 20 categories. "
    "Model: Logistic Regression with TF-IDF vectorization."
)

# Load data
train_df, valid_df = load_data()

# ==================== PAGE 1: DASHBOARD ====================
if page == "📊 Dashboard":
    st.title("📰 Financial News Classification Dashboard")
    
    if train_df is not None:
        # Key Metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Total Samples", f"{len(train_df) + len(valid_df):,}")
        with col2:
            st.metric("Training Samples", f"{len(train_df):,}")
        with col3:
            st.metric("Validation Samples", f"{len(valid_df):,}")
        with col4:
            st.metric("Categories", "20")
        with col5:
            st.metric("Features", "5,000 (TF-IDF)")
        
        st.markdown("---")
        
        # Label Distribution
        st.subheader("📊 Label Distribution (Training Data)")
        
        # Convert labels to numeric and then to label names
        label_counts = train_df['label'].value_counts().sort_values(ascending=True)
        label_names = [LABEL_MAP.get(label, label) for label in label_counts.index]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=label_names,
            x=label_counts.values,
            orientation='h',
            marker=dict(color=[LABEL_COLORS.get(name, '#1f77b4') for name in label_names])
        ))
        
        fig.update_layout(
            title="News Categories Distribution",
            xaxis_title="Number of Samples",
            yaxis_title="Category",
            height=600,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Class Imbalance Analysis
        st.subheader("⚖️ Class Imbalance Analysis")
        
        label_stats = train_df['label'].value_counts().sort_values(ascending=False)
        max_count = label_stats.max()
        min_count = label_stats.min()
        imbalance_ratio = max_count / min_count
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Most Common", 
                     LABEL_MAP.get(label_stats.index[0], "Unknown"),
                     f"{label_stats.iloc[0]} samples")
        
        with col2:
            st.metric("Least Common",
                     LABEL_MAP.get(label_stats.index[-1], "Unknown"),
                     f"{label_stats.iloc[-1]} samples")
        
        with col3:
            st.metric("Imbalance Ratio", f"{imbalance_ratio:.1f}x")
        
        with col4:
            st.metric("Categories", len(label_stats))
        
        st.info(
            f"⚠️ **Class Imbalance Alert:** The dataset has a {imbalance_ratio:.1f}x imbalance ratio. "
            f"The model uses balanced class weights to handle this. "
            f"(Most common: {label_stats.max()} samples, Least common: {label_stats.min()} samples)"
        )
    else:
        st.error("❌ Unable to load data.")

# ==================== PAGE 2: CLASSIFICATION ====================
elif page == "🔍 Classification":
    st.title("🔍 Text Classification")
    
    if train_df is not None:
        # Train model
        model, vectorizer, y_train, X_train = train_model(train_df)
        
        # User Input
        st.subheader("📝 Enter Financial News Tweet")
        
        user_text = st.text_area(
            "Paste your financial news tweet here:",
            height=100,
            placeholder="E.g., Apple stock surges after announcing new product..."
        )
        
        col1, col2 = st.columns([3, 1])
        
        with col2:
            classify_btn = st.button("🔍 Classify", use_container_width=True)
        
        if classify_btn and user_text.strip():
            with st.spinner("Classifying..."):
                label, confidence = predict_label(user_text, model, vectorizer)
            
            if label:
                st.success("✅ Classification Complete!")
                
                # Display Result
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Predicted Category", label)
                with col2:
                    st.metric("Confidence Score", f"{confidence:.2f}%")
                
                # Confidence Bar
                fig = go.Figure(go.Bar(
                    x=[confidence],
                    y=['Confidence'],
                    orientation='h',
                    marker=dict(
                        color='green' if confidence > 70 else 'orange' if confidence > 50 else 'red'
                    )
                ))
                fig.update_layout(xaxis_range=[0, 100], showlegend=False, height=150)
                st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Example Classifications
        st.subheader("💡 Example Classifications")
        
        examples = [
            "Apple announces record quarterly earnings and increases dividend",
            "Federal Reserve raises interest rates by 0.5% to combat inflation",
            "Tesla completes acquisition of energy storage company",
            "Oil prices surge following geopolitical tensions",
            "New regulation proposed for cryptocurrency trading"
        ]
        
        for i, example in enumerate(examples):
            with st.expander(f"Example {i+1}: {example[:50]}..."):
                label, conf = predict_label(example, model, vectorizer)
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"**Tweet:** {example}")
                    st.write(f"**Category:** {label}")
                with col2:
                    st.metric("Confidence", f"{conf:.1f}%")
    else:
        st.error("❌ Unable to load model.")

# ==================== PAGE 3: ANALYTICS ====================
elif page == "📈 Analytics":
    st.title("📈 Model Analytics")
    
    if train_df is not None and valid_df is not None:
        model, vectorizer, y_train, X_train = train_model(train_df)
        
        # Tabs for different analyses
        tab1, tab2, tab3, tab4 = st.tabs(["Text Length", "Label Frequency", "Top Words", "Performance"])
        
        with tab1:
            st.subheader("📏 Text Length Distribution")
            
            train_df_copy = train_df.copy()
            train_df_copy['text_length'] = train_df_copy['text'].str.len()
            
            fig = px.histogram(
                train_df_copy,
                x='text_length',
                nbins=50,
                title="Distribution of Tweet Lengths",
                labels={'text_length': 'Character Count', 'count': 'Frequency'}
            )
            fig.update_traces(marker_color='#2ca02c')
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Average Length", f"{train_df_copy['text_length'].mean():.0f} chars")
            with col2:
                st.metric("Max Length", f"{train_df_copy['text_length'].max():.0f} chars")
            with col3:
                st.metric("Min Length", f"{train_df_copy['text_length'].min():.0f} chars")
        
        with tab2:
            st.subheader("🏷️ Label Frequency by Category")
            
            label_counts = train_df['label'].value_counts().sort_values(ascending=False)
            label_names = [LABEL_MAP.get(label, label) for label in label_counts.index]
            
            fig = px.bar(
                x=label_counts.values,
                y=label_names,
                orientation='h',
                title="Sample Count by Category",
                labels={'x': 'Number of Samples', 'y': 'Category'},
                color=label_counts.values,
                color_continuous_scale='viridis'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("📚 Top Words in Dataset")
            
            all_text = ' '.join(train_df['text'].astype(str))
            all_text_clean = clean_text(all_text)
            
            # Generate word cloud
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color='white',
                colormap='viridis'
            ).generate(all_text_clean)
            
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        
        with tab4:
            st.subheader("📊 Model Performance Metrics")
            
            # Get predictions on validation set
            valid_df_copy = valid_df.copy()
            valid_texts_clean = [clean_text(str(t)) for t in valid_df_copy['text']]
            X_valid = vectorizer.transform(valid_texts_clean)
            y_valid = valid_df_copy['label'].apply(lambda x: int(x.split('_')[1])).values
            
            predictions = model.predict(X_valid)
            accuracy = (predictions == y_valid).mean() * 100
            
            from sklearn.metrics import f1_score
            f1 = f1_score(y_valid, predictions, average='weighted') * 100
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Accuracy", f"{accuracy:.2f}%")
            with col2:
                st.metric("F1 Score (Weighted)", f"{f1:.2f}%")
            with col3:
                st.metric("Validation Samples", f"{len(y_valid):,}")
            
            st.info(
                f"✅ **Model Performance:** Achieves {accuracy:.2f}% accuracy on {len(y_valid):,} validation samples "
                f"with {f1:.2f}% weighted F1 score, accounting for class imbalance."
            )
    else:
        st.error("❌ Unable to load data for analysis.")

# ==================== PAGE 4: MODEL INFO ====================
elif page == "📚 Model Info":
    st.title("📚 Model Information")
    
    st.subheader("🤖 Model Architecture")
    
    st.markdown("""
    **Model Type:** Logistic Regression (Multi-class Classification)
    
    **Input Processing:**
    - Text Vectorization: TF-IDF (Term Frequency-Inverse Document Frequency)
    - Features: 5,000 most important words
    - Case: Lowercase
    - Stopwords: Removed
    
    **Training:**
    - Train Samples: 16,990
    - Validation Samples: 4,117
    - Total Samples: 21,107
    - Categories: 20 financial news types
    - Class Imbalance Handling: Balanced class weights
    """)
    
    st.markdown("---")
    st.subheader("📊 Categories (20 Financial News Types)")
    
    # Display all categories in organized grid
    cols = st.columns(2)
    for idx, (key, value) in enumerate(LABEL_MAP.items()):
        with cols[idx % 2]:
            color = LABEL_COLORS.get(value, "#1f77b4")
            st.markdown(
                f"<div style='background-color: {color}; padding: 10px; border-radius: 5px; margin: 5px; color: white;'>"
                f"<b>{value}</b></div>",
                unsafe_allow_html=True
            )
    
    st.markdown("---")
    st.subheader("⚠️ Class Imbalance Challenge")
    
    st.markdown("""
    **Imbalance Ratio:** 80.6x (between most and least common categories)
    
    **Challenge:**
    - IPO category: 44 samples (least common)
    - Company News category: 3,545 samples (most common)
    - Standard accuracy metrics can be misleading
    
    **Solution:**
    - Computed balanced class weights based on inverse class frequency
    - Weighted Logistic Regression ensures rare classes are not ignored
    - F1 score (weighted) used for evaluation to account for imbalance
    """)
    
    st.markdown("---")
    st.subheader("🔧 Text Preprocessing Pipeline")
    
    st.markdown("""
    1. **URL Removal:** Remove but count HTTP/HTTPS links
    2. **HTML Entities:** Remove encoded characters (&amp;, etc.)
    3. **Mentions:** Remove @username references
    4. **Hashtags:** Convert #topic to topic
    5. **Whitespace:** Normalize multiple spaces
    6. **Lowercase:** Convert to lowercase for consistency
    7. **Stop Words:** Remove common English words
    8. **TF-IDF:** Weight terms by importance
    """)
    
    st.markdown("---")
    st.subheader("📈 Performance Metrics Explained")
    
    st.markdown("""
    | Metric | Definition | Good Value |
    |--------|-----------|-----------|
    | **Accuracy** | % correct predictions | 75-90% |
    | **F1 Score** | Harmonic mean of precision & recall | 0.75-0.90 |
    | **Precision** | Correctness of positive predictions | 70-85% |
    | **Recall** | Coverage of positive samples | 70-85% |
    
    *Note: Weighted F1 accounts for class imbalance*
    """)
    
    st.markdown("---")
    st.subheader("💡 Use Cases")
    
    st.markdown("""
    ✅ **Automated News Categorization**
    - Automatically classify financial news from Twitter
    - Route to relevant trading desks
    
    ✅ **Sentiment & News Analysis**
    - Combine with sentiment analysis for market signals
    - Identify news affecting specific sectors
    
    ✅ **Real-Time Monitoring**
    - Stream financial news and classify live
    - Trigger alerts for important categories
    
    ✅ **Portfolio Tracking**
    - Filter news relevant to portfolio holdings
    - Early warning system for portfolio impacts
    """)
    
    st.markdown("---")
    st.subheader("⚙️ Hyperparameters")
    
    st.markdown("""
    ```python
    TfidfVectorizer:
      - max_features: 5,000
      - lowercase: True
      - stop_words: 'english'
    
    LogisticRegression:
      - max_iter: 1,000
      - class_weight: 'balanced'
      - solver: 'lbfgs'
      - random_state: 42
    ```
    """)

# ==================== FOOTER ====================
st.markdown("---")
st.markdown(
    "<div style='text-align: center'>"
    "<p>Financial News Classification Dashboard | "
    f"Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
    "Multi-Label NLP Classification</p>"
    "</div>",
    unsafe_allow_html=True
)
