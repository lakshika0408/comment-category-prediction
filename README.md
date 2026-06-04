# Comment Category Prediction
**Multiclass Text Classification · Competition Score: 0.818 Macro F1**

## Overview

This dataset provides insight into how an online platform processes and categorizes user-generated comments. Each record represents a single comment and includes metadata such as interaction feedback, symbolic expressions, topic reference indicators, and internal system signals.

The goal is to explore this dataset and build predictive models that can accurately determine the final category assigned to each comment by uncovering patterns across textual, numerical, and categorical features.

---

## Dataset

**Files**

| File | Description |
|---|---|
| `train.csv` | 198,000 rows with all features + target label |
| `test.csv` | 102,000 rows with all features, no label |
| `sample_submission.csv` | Correct submission format |

**Columns**

| Column | Description |
|---|---|
| `comment` | Raw text content of the comment |
| `created_date` | Date and time the comment was posted |
| `post_id` | Links the comment to a discussion thread |
| `emoticon_1/2/3` | Presence of symbols from internal emoticon groups |
| `upvote` | Number of positive reactions |
| `downvote` | Number of negative reactions |
| `if_1` / `if_2` | Hidden internal platform features |
| `race` | Whether system detected references to group identity |
| `religion` | Whether system detected belief-related references |
| `gender` | Whether system detected gender-related references |
| `disability` | Whether system detected ability-related references |
| `label` | Target variable — four moderation categories (0–3) |

---

## Results

**Public Leaderboard Score: 0.818 Macro F1** 

> Model generalized well - local validation score was 0.810, public score was higher at 0.818.

---

## Approach

**1. Exploratory Data Analysis**

Identified two core problems: severe class imbalance (Label 3 = 2.8% of data) and 73% missing values in identity columns. Used Kruskal-Wallis tests to confirm statistical significance of key features.

**2. Feature Engineering**

Created 15+ features from raw text and metadata - character-level text stats (caps ratio, elongated words), datetime signals (hour, day of week, time of day), engagement ratios (vote ratio, reaction intensity), and log transforms on skewed upvote/downvote counts.

**3. Text Representation**

Combined word-level and character n-gram TF-IDF. Character n-grams (3–5 char chunks) captured slang, misspellings, and word fragments that word-level TF-IDF missed entirely. Used chi-squared selection to keep the 40,000 most label-predictive features.

**4. Class Imbalance**

Applied SMOTE to synthetically oversample Label 3 from 5,469 to 15,000 examples. This was the key fix for the minority class  `class_weight='balanced'` alone wasn't enough.

**5. Models Trained**

- Dummy Classifier 
- Logistic Regression
- SGD 
- Naive Bayes
- KNN
- SVM
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- MLP 
- Stacking Ensemble

**6. Final Model**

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
