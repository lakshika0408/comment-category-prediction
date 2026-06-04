# Comment Category Prediction
**Multiclass Text Classification · Competition Score: 0.818 Macro F1**

Predicting the moderation category (0–3) of 198,000 user-generated comments using classical ML. Built as a competition project with a target score of 0.80.

---

## Results

**Public Leaderboard Score: 0.818 Macro F1** 

> Model generalized well — local validation score was 0.810, public score was higher at 0.818.

---

## Approach

**Exploratory Data Analysis:**
Identified two core problems: severe class imbalance (Label 3 = 2.8% of data) and 73% missing values in identity columns. Used Kruskal-Wallis tests to confirm statistical significance of key features.

**Feature Engineering:**
Created 15+ features from raw text and metadata — character-level text stats (caps ratio, elongated words), datetime signals (hour, day of week, time of day), engagement ratios (vote ratio, reaction intensity), and log transforms on skewed upvote/downvote counts.

**Text Representation:**
Combined word-level and character n-gram TF-IDF. Character n-grams (3–5 char chunks) captured slang, misspellings, and word fragments that word-level TF-IDF missed entirely. Used chi-squared selection to keep the 40,000 most label-predictive features.

**Class Imbalance:**
Applied SMOTE to synthetically oversample Label 3 from 5,469 to 15,000 examples. This was the key fix for the minority class — `class_weight='balanced'` alone wasn't enough.

**Models Trained:**
Dummy Classifier · Logistic Regression · SGD · Naive Bayes · KNN · SVM · Decision Tree · Random Forest · XGBoost · LightGBM · MLP · Stacking Ensemble

**Final Model:**
Tuned LightGBM retrained on full 198k rows with SMOTE. Lower learning rate (0.05) with more trees (500) for more careful learning.

---

## Tech Stack

`Python` `pandas` `scikit-learn` `LightGBM` `XGBoost` `imbalanced-learn` `scipy`

---

## How to Run

```bash
pip install -r requirements.txt
```
Place `train.csv`, `test.csv`, `Sample.csv` in the same folder as the notebook and run all cells top to bottom.

> Stacking cell: ~10–15 min · Final retrain cell: ~20–30 min
