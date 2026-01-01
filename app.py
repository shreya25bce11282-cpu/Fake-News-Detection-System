import streamlit as st
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from nltk.corpus import stopwords
import kagglehub

# ------------------ PAGE SETUP FIRST ------------------
st.set_page_config(page_title="Fake News Detector", layout="centered")
st.title("📰 Fake News Detection System")
st.write("Detect whether a news article is **REAL** or **FAKE**")

# STOPWORDS = set(stopwords.words("english"))
STOPWORDS = set()


# ------------------ CLEAN FUNCTION ------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    return " ".join(w for w in text.split() if w not in STOPWORDS)

# ------------------ DATA + MODEL (CACHED) ------------------
@st.cache_resource
def load_data_and_train():
    with st.spinner("Downloading dataset (first time only)..."):
        path = kagglehub.dataset_download(
            "clmentbisaillon/fake-and-real-news-dataset"
        )

    true_path, fake_path = None, None
    for root, _, files in os.walk(path):
        for file in files:
            if file == "True.csv":
                true_path = os.path.join(root, file)
            if file == "Fake.csv":
                fake_path = os.path.join(root, file)

    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    true_df["label"] = 1
    fake_df["label"] = 0

    true_df["text"] = true_df["title"] + " " + true_df["text"]
    fake_df["text"] = fake_df["title"] + " " + fake_df["text"]

    data = pd.concat([true_df, fake_df]).sample(frac=1, random_state=42)
    data["clean_text"] = data["text"].apply(clean_text)

    tfidf = TfidfVectorizer(max_features=5000)
    X = tfidf.fit_transform(data["clean_text"])
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    return model, tfidf, X_test, y_test

model, tfidf, X_test, y_test = load_data_and_train()

# ------------------ USER INPUT ------------------
news = st.text_area("Enter News Article", height=250)
st.info("⚠️ This model detects linguistic patterns, not factual accuracy.")

if st.button("Detect"):
    if news.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(news)
        vector = tfidf.transform([cleaned])
        prediction = model.predict(vector)[0]
        prob = model.predict_proba(vector)[0]

        st.write(
            f"🧠 Model confidence → Real: {prob[1]*100:.2f}% | Fake: {prob[0]*100:.2f}%"
        )

        if prediction == 1:
            st.success("✅ This news is REAL")
        else:
            st.error("❌ This news is FAKE")

# ------------------ METRICS ------------------
with st.expander("📊 Model Performance"):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.write(f"Accuracy: **{acc:.2f}**")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
