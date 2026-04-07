import streamlit as st
import pandas as pd
import re
from PyPDF2 import PdfReader
from textblob import TextBlob
import plotly.express as px

# -----------------------------
# Stage 2 — Page Config
# -----------------------------
st.set_page_config(page_title="Sentiment Analysis App", layout="wide")
st.title("📊 Product Review Sentiment Analysis")

# -----------------------------
# Stage 3 — Extract Text from PDF
# -----------------------------
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# -----------------------------
# Stage 4 — Split Reviews
# -----------------------------
def split_reviews(text):
    reviews = re.split(r'\n\s*\n', text)
    reviews = [r.strip() for r in reviews if r.strip() and len(r.strip()) > 20]
    return reviews

# -----------------------------
# Stage 5 — Sentiment Function
# -----------------------------
def get_sentiment(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity

    if polarity > 0.1:
        return "Positive", polarity
    elif polarity < -0.1:
        return "Negative", polarity
    else:
        return "Neutral", polarity

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    text = extract_text_from_pdf(uploaded_file)
    reviews = split_reviews(text)

    st.success(f"✅ {len(reviews)} reviews extracted")

    # -----------------------------
    # Stage 6 — Create DataFrame
    # -----------------------------
    data = []
    for i, review in enumerate(reviews):
        label, polarity = get_sentiment(review)

        data.append({
            "ID": i + 1,
            "Preview": review[:200],
            "Full Review": review,
            "Sentiment": label,
            "Polarity": round(polarity, 3)
        })

    df = pd.DataFrame(data)

    # -----------------------------
    # Stage 7 — Summary Metrics
    # -----------------------------
    col1, col2, col3 = st.columns(3)

    total = len(df)
    pos = len(df[df["Sentiment"] == "Positive"])
    neg = len(df[df["Sentiment"] == "Negative"])
    neu = len(df[df["Sentiment"] == "Neutral"])

    col1.metric("Positive", f"{pos}", f"{(pos/total)*100:.1f}%")
    col2.metric("Negative", f"{neg}", f"{(neg/total)*100:.1f}%")
    col3.metric("Neutral", f"{neu}", f"{(neu/total)*100:.1f}%")

    # -----------------------------
    # Stage 8 — Visualizations
    # -----------------------------
    st.subheader("📈 Sentiment Analysis Charts")

    col1, col2 = st.columns(2)

    # Pie Chart
    fig_pie = px.pie(df, names="Sentiment", title="Sentiment Distribution")
    col1.plotly_chart(fig_pie, use_container_width=True)

    # Bar Chart
    fig_bar = px.bar(df["Sentiment"].value_counts().reset_index(),
                     x="Sentiment", y="count",
                     title="Sentiment Count")
    col2.plotly_chart(fig_bar, use_container_width=True)

    # Histogram
    st.subheader("Polarity Distribution")
    fig_hist = px.histogram(df, x="Polarity", nbins=30)
    st.plotly_chart(fig_hist, use_container_width=True)

    # -----------------------------
    # Stage 9 — Filter + Inspector
    # -----------------------------
    st.subheader("🔍 Filter Reviews")

    selected = st.multiselect(
        "Select Sentiment",
        options=["Positive", "Negative", "Neutral"],
        default=["Positive", "Negative", "Neutral"]
    )

    filtered_df = df[df["Sentiment"].isin(selected)]
    st.dataframe(filtered_df)

    st.subheader("📄 Review Inspector")

    review_id = st.selectbox("Select Review ID", df["ID"])

    selected_review = df[df["ID"] == review_id].iloc[0]

    st.info(f"""
    **Sentiment:** {selected_review['Sentiment']}  
    **Polarity:** {selected_review['Polarity']}  

    **Review:**  
    {selected_review['Full Review']}
    """)

    # -----------------------------
    # Stage 10 — CSV Download
    # -----------------------------
    csv = df.to_csv(index=False)

    st.download_button(
        label="📥 Download CSV",
        data=csv,
        file_name="sentiment_analysis.csv",
        mime="text/csv"
    )