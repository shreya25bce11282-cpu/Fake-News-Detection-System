# 📰 Fake News Detection System

A Machine Learning–based **Fake News Detection System** that classifies news articles as **REAL** or **FAKE** using **Natural Language Processing (NLP)** and **Logistic Regression**.  
The project includes an interactive **Streamlit web interface** where users can paste any news text and get instant predictions.

---

## 🚀 Features

- Detects **fake vs real news articles**
- Uses **TF-IDF** for text vectorization
- Trained on a **large real-world Kaggle dataset**
- Interactive **Streamlit web app**
- Displays **model accuracy & confusion matrix**
- Simple and beginner-friendly ML pipeline

---

## 🧠 Machine Learning Pipeline

1. **Dataset**
   - Source: Kaggle  
     *Fake and Real News Dataset* by Clément Bisaillon
   - Files used: `True.csv`, `Fake.csv`

2. **Text Preprocessing**
   - Lowercasing
   - Removing punctuation & numbers
   - Stopword removal (NLTK)

3. **Feature Extraction**
   - TF-IDF Vectorization (`max_features = 5000`)

4. **Model**
   - Logistic Regression
   - Class-weight balancing
   - Accuracy ~ **99%**

---

## 🛠 Tech Stack

- **Python 3.10+**
- **Scikit-learn**
- **NLTK**
- **Pandas & NumPy**
- **Matplotlib & Seaborn**
- **Streamlit**
- **KaggleHub**

---

## 📦 Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/shreya25bce11282-cpu/Fake-News-Detection-System.git
cd Fake-News-Detection-System
```
### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```
(or manually install if needed)
```
pip install streamlit scikit-learn nltk pandas numpy matplotlib seaborn kagglehub
```
### 3️⃣ Download NLTK Stopwords
```bash
import nltk
nltk.download('stopwords')
```
### ▶️ Run the Application
```bash
python -m streamlit run app.py
```
Then open the browser link shown in the terminal.

### 🧪 How to Use

1. Paste or type a news article into the text box

2. Click Detect

3. The app will classify the news as:

✅ REAL

❌ FAKE

### 📊 Model Performance

-  Accuracy: ~99%

- Confusion matrix visualization included

- Balanced classification for fake and real news

### ⚠️ Important Note

A very high accuracy may indicate dataset bias.
The model performs best on political and news-style text similar to the training data.
It is not a fact-checker, but a pattern-based ML classifier.

### 📌 Future Improvements

- Add deep learning models (LSTM / BERT)

- Deploy on cloud (Render / HuggingFace Spaces)

- Improve handling of satire and unseen topics

### 👩‍💻 Author

Shreya Adhikary
First-year Engineering Student

### ⭐ Acknowledgements

- Kaggle Dataset by Clément Bisaillon

- Streamlit Community

- Scikit-learn Documentation
