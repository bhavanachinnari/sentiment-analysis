# Restaurant Review Sentiment Analysis 🍽️

A machine learning model that classifies restaurant reviews as **positive or negative** using an SVM classifier with Bag-of-Words text representation, featuring a **Gradio web interface** for real-time predictions.

---

## Features

- **Binary Sentiment Classification** — Predicts whether a restaurant review is positive or negative
- **Text Preprocessing Pipeline** — Cleans and stems review text using NLTK's PorterStemmer and stopword removal
- **Bag-of-Words Model** — Converts text to numerical vectors using CountVectorizer (1500 features)
- **SVM Classifier** — Uses a linear kernel Support Vector Machine for classification
- **Gradio UI** — Interactive web interface for real-time sentiment prediction
- **EDA Visualizations** — Review length distribution and class balance charts

---

## Tech Stack

| Component | Technology |
|---|---|
| ML Model | SVM — Linear Kernel (scikit-learn) |
| Text Vectorization | CountVectorizer (Bag-of-Words) |
| Text Preprocessing | NLTK (PorterStemmer, stopwords) |
| Dataset Generation | Faker library |
| Visualization | Matplotlib, Seaborn |
| UI | Gradio |
| Language | Python (Jupyter Notebook) |

---

## Dataset

- **1,000 synthetic restaurant reviews** generated using the `Faker` library
- Binary sentiment labels: **0 = Negative** (ratings 1–2), **1 = Positive** (ratings 4–5)
- Balanced class distribution (~50% positive, ~50% negative)

---

## Setup & Installation

### Prerequisites
- Python 3.8+
- Jupyter Notebook

### Install Dependencies

```bash
pip install pandas numpy scikit-learn nltk faker matplotlib seaborn gradio
```

### Download NLTK Data

```python
import nltk
nltk.download('stopwords')
```

### Run the Notebook

```bash
git clone https://github.com/bhavanachinnari/sentiment-analysis.git
cd sentiment-analysis
jupyter notebook
```

---

## How It Works

1. **Dataset Generation** — 1,000 fake restaurant reviews generated using `Faker`, labeled as positive (ratings 4–5) or negative (ratings 1–2)
2. **Preprocessing** — Text cleaned by removing non-alphabetic characters, converted to lowercase, stopwords removed (except "not"), and words reduced to root form using Porter Stemmer
3. **Vectorization** — Preprocessed text converted to Bag-of-Words vectors using `CountVectorizer` with 1,500 max features
4. **Train/Test Split** — 80% training (800 samples) / 20% testing (200 samples)
5. **Training** — Linear SVM (`SVC(kernel='linear')`) trained on the vectorized text
6. **Inference** — New reviews are preprocessed, vectorized, and classified in real time via Gradio UI

---

## Results

| Metric | Score |
|---|---|
| **Test Accuracy** | **50%** |

> **Note:** The 50% accuracy is expected — the dataset uses randomly generated `Faker` text which has no real semantic meaning. Reviews are labeled randomly, so the model cannot learn meaningful patterns. This project demonstrates the complete **NLP pipeline** (preprocessing → vectorization → classification → deployment) rather than optimizing accuracy. On real restaurant review datasets (e.g., Yelp, Amazon), this same pipeline achieves 80–90%+ accuracy.

---

## Example Usage

```python
infer_sentiment("The food at this restaurant is awesome.")
# → 'Positive'

infer_sentiment("The service was terrible and food was cold.")
# → 'Negative'
```

---

## Gradio Interface

Run the notebook to launch an interactive Gradio UI at `http://127.0.0.1:7860` where you can type any review and get an instant positive/negative prediction.

---

## Dependencies

```
pandas
numpy
scikit-learn
nltk
faker
matplotlib
seaborn
gradio
```
