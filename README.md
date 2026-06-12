# 💬 RKARI Review Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TextBlob](https://img.shields.io/badge/TextBlob-0.18-4B8BBE)
![WordCloud](https://img.shields.io/badge/WordCloud-1.9-orange)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8-11557C)

NLP sentiment analysis of **100 customer reviews** for a rope access service company in Jakarta. Each review is scored for polarity and subjectivity with TextBlob, labeled positive/neutral/negative, and visualized through word clouds and a sentiment distribution chart — the kind of voice-of-customer analysis a service business uses to prioritize improvements.

## ✨ Features

- 🧠 **TextBlob sentiment scoring** — polarity, subjectivity, and a 3-class label per review
- ☁️ **Dual word clouds** — separate clouds for positive and negative reviews with Indonesian + English stopword filtering
- 🥧 **Sentiment pie chart** — color-coded distribution overview
- 📋 **Console summary report** — sentiment percentages, average rating, average polarity, top 10 keywords
- 💾 **Scored dataset export** — `data/reviews_scored.csv` for downstream use

## 🛠️ Tech Stack

Python · TextBlob · WordCloud · Matplotlib · Pandas · NLTK

## 🚀 How to Run

```bash
cd rkari-review-sentiment
pip install -r requirements.txt
python data/generator.py
python sentiment_analysis.py
```

Outputs: `wordcloud_positive.png`, `wordcloud_negative.png`, `sentiment_pie.png`, plus a console summary.

## 🔑 Key Insights

1. **60% of reviews are positive** with an overall average rating of 3.75/5 — "recommended" appears 21 times across 100 reviews, and professionalism/safety dominate the positive keyword cloud.
2. **The 15% negative reviews cluster around two themes**: schedule delays and communication gaps — both operational issues, not technical skill issues, meaning they are fixable with process changes.
3. **Average polarity is +0.34**, indicating an overall favorable but not euphoric customer base — the 25% neutral reviews represent the biggest conversion opportunity into promoters.

## 👤 Author

**Avatar Putra Sigit**
🔗 [linkedin.com/in/avatarputrasigit](https://linkedin.com/in/avatarputrasigit) · 🐙 [github.com/qurrrrsebastian-prog](https://github.com/qurrrrsebastian-prog)
