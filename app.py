
import streamlit as st
import joblib
import re
import pandas as pd
from pathlib import Path

# -------------------------------
# 1. Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Customer Review Sentiment Analyzer",
    page_icon="⭐",
    layout="wide"
)

# -------------------------------
# 2. Load Trained ML Model
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

@st.cache_resource
def load_models():
    model = joblib.load(MODEL_DIR / "linear_svm_model.pkl")
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_models()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()

# -------------------------------
# 3. Text Preprocessing
# -------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r"[^a-z\s']", ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# -------------------------------
# 4. Prediction Function
# -------------------------------
def predict_sentiment(review):
    cleaned_review = clean_text(review)
    transformed_review = vectorizer.transform([cleaned_review])
    prediction = model.predict(transformed_review)[0]

    return "Positive" if prediction == 1 else "Negative"

# -------------------------------
# 5. Application UI
# -------------------------------
st.title("⭐ Customer Review Sentiment Analyzer")

st.markdown(
    "### Understand customer opinions using Machine Learning"
)

st.write(
    "Enter a customer review below and our trained "
    "Linear SVM model will identify its sentiment."
)

st.divider()

# Model performance
st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Test Accuracy", "95.68%")
col2.metric("Macro F1 Score", "0.92")
col3.metric("ROC-AUC", "0.9836")

st.divider()

# Single review prediction
st.subheader("Analyze a Customer Review")

review = st.text_area(
    "Enter your review:",
    placeholder="Example: This product is amazing. I absolutely love it!",
    height=150
)

if st.button("Analyze Sentiment", type="primary"):
    if review.strip():
        sentiment = predict_sentiment(review)

        if sentiment == "Positive":
            st.success("😊 Sentiment: Positive")
        else:
            st.error("😞 Sentiment: Negative")
    else:
        st.warning("Please enter a review first.")

st.divider()

# Batch review analysis
st.subheader("Bulk Review Analysis")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing a 'review' column",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        if "review" not in data.columns:
            st.error("Your CSV must contain a column named 'review'.")
        else:
            data["predicted_sentiment"] = data["review"].fillna("").apply(
                predict_sentiment
            )

            st.success("Reviews analyzed successfully!")

            st.dataframe(data, use_container_width=True)

            csv = data.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Results",
                data=csv,
                file_name="sentiment_results.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"Error processing CSV: {e}")

st.divider()

st.caption(
    "Built using Python, Streamlit, TF-IDF and Linear Support Vector Machine."
)
