# Sentiment Analysis for Customer Feedback (Airline Tweets)

**Author:** Etinosa Egharevba, University of the Cumberlands
**Course:** Case Study Part 1

This project classifies airline customer tweets as **negative, neutral, or positive**. It compares three classical machine learning models (Multinomial Naive Bayes, linear SVM, and logistic regression, all on TF-IDF features) with a pre-trained RoBERTa Transformer.

## Dataset
- **Twitter US Airline Sentiment** (CrowdFlower), available on Kaggle:
  https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
- 14,640 tweets from February 2015 about six U.S. airlines (file: `Tweets.csv`).
- The dataset is not included in this repository. Download it from Kaggle (a free account is needed).

## Files
| File | Description |
|---|---|
| `Sentiment_Analysis_for_Customer_Feedback.ipynb` | Full Colab notebook (Cells 1–8) |
| `README.md` | This file |

## How to Run (Google Colab)
1. Download the dataset zip (`archive.zip`) from the Kaggle link above.
2. Open the notebook in Google Colab (**File → Open notebook → GitHub** and paste this repository's link, or upload the `.ipynb`).
3. Optional but recommended: **Runtime → Change runtime type → T4 GPU**. The RoBERTa cell takes about 10 minutes on a CPU and much less on a GPU.
4. Click the folder icon on the left and upload `archive.zip` (or `Tweets.csv`).
5. Run the cells in order with **Runtime → Run all**. If the runtime disconnects, run all cells again from the top.

## What Each Cell Does
| Cell | Step |
|---|---|
| 1 | Install/import libraries and load `Tweets.csv` from the zip |
| 2 | Exploratory data analysis (class balance, airlines, tweet length, negative reasons) |
| 3 | Text cleaning: remove duplicates, lowercase, remove URLs and @mentions, tokenize, remove stop words (keeping negations), lemmatize |
| 4 | Stratified 80/20 train-test split, TF-IDF (unigrams + bigrams), SVD plot |
| 5 | GridSearchCV tuning (stratified 5-fold, macro F1) for Naive Bayes, linear SVM, logistic regression |
| 6 | Pre-trained Transformer `cardiffnlp/twitter-roberta-base-sentiment-latest` on raw test tweets |
| 7 | Evaluation: accuracy, precision, recall, F1, confusion matrices |
| 8 | Interpretation: top words per class, negative reasons by airline, misclassified tweets |

## Requirements
Python 3.10+ with: `pandas`, `numpy`, `matplotlib`, `seaborn`, `nltk`, `scikit-learn`, `transformers`, `torch`.
All of these are pre-installed in Google Colab. To run locally:
```
pip install pandas numpy matplotlib seaborn nltk scikit-learn transformers torch
```

## Main Results (test set, n = 2,886)
| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes | 0.766 | 0.663 |
| Linear SVM | 0.795 | 0.735 |
| Logistic Regression | 0.774 | 0.726 |
| RoBERTa Transformer | 0.815 | 0.760 |

The Transformer performed best. Neutral tweets were the hardest class for all models.
