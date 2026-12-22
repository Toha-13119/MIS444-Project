# Predicting E-Commerce Purchase Behavior Using Website Analytics Data

A machine learning project that predicts whether an online shopping session ends in a purchase (`Revenue = 1`) or not (`Revenue = 0`), using the **Online Shoppers Purchasing Intention Dataset** ([Kaggle](https://www.kaggle.com/datasets/imakash3011/online-shoppers-purchasing-intention-dataset)).

---

## Project Overview

- **Problem Type:** **Binary Classification** (Yes/No purchase — *not* regression).
- **Dataset:** `online_shoppers_intention.csv` (included in this repository; `12,330` raw rows, `12,205` unique sessions after removing `125` exact non-buyer duplicates, `0` missing values).
- **Class Imbalance:** `1,908` buyers (`15.63%`) vs. `10,297` non-buyers (`84.37%`).
- **Workflow:**
  1. Load and clean the dataset (check missing values, remove exact duplicates, check for negative values, inspect outliers).
  2. Explore the data with charts and Chi-Square significance tests (`Month`, `VisitorType`, `Weekend`).
  3. **Split first** into **80% training (`9,764` rows)** and **20% test (`2,441` rows)** before any transformations to prevent data leakage.
  4. Group rare ID categories (`<1%` in train → `'Other'`), encode categories with `OneHotEncoder`, cap extreme top-1% outliers using training values only, and scale continuous number columns with `StandardScaler`.
  5. Select the **Top 12 features** out of `57` using Random Forest Importance, cross-checked with Mutual Information (both agreed on the exact same Top 4: `PageValues`, `ExitRates`, `ProductRelated_Duration`, `ProductRelated`).
  6. Train and tune **4 algorithms** — Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting (`8` models total: baseline + tuned).
  7. Give **all 8 models** the same fair **Out-of-Fold (OOF) cutoff tuning** using training data only. When models were within `0.005` on OOF F1, the tie was broken using the lowest `OOF LogLoss` (most reliable probabilities) instead of peeking at the test set.

---

## Key Results (Winning Model)

**Winner:** **`Gradient Boosting (Baseline)` at cutoff `t = 0.31`**  
*(Almost tied `Random Forest (Tuned)` at `t = 0.53` on OOF F1: `0.6844` vs. `0.6846`, and won the tie-breaker on `OOF LogLoss`: `0.2401` vs. `0.2751`.)*

| Metric | Unseen Test Set (`n = 2,441`) |
|---|---|
| OOF F1 (5-Fold, Calibrated) | `0.6844 ± 0.0189` |
| OOF LogLoss / Brier | `0.2401` / `0.0718` |
| Overfitting Gap (`Train F1 − OOF F1`) | `0.0414` |
| **Test F1-Score** | **`0.6859`** *(default `t = 0.50`: `0.6750`)* |
| **Test Accuracy** | **`0.8927`** *(guessing "No" every time: `0.8435`)* |
| **Test Precision** | **`0.6327`** |
| **Test Recall** | **`0.7487`** |
| **Test ROC-AUC** | **`0.9299`** |
| **Test PR-AP** | **`0.7464`** |
| **Test Brier / LogLoss** | **`0.0698` / `0.2312`** |
| Confusion Matrix | `TN = 1,893`, `FP = 166`, `FN = 96`, `TP = 286` (**286 / 382** buyers caught) |

### Key Business Insights
- **`PageValues` is the strongest predictor:** Sessions with `PageValues > 0` convert at **56.34%**, compared to just **3.91%** when `PageValues = 0`.
- **Seasonality:** **May** brings the most traffic (`3,329` visits), while **November** has the highest conversion rate (**`25.49%`**, `760` buyers).
- **Important Limitation:** `PageValues` reflects pages close to checkout and past completed orders. Without `PageValues`, calibrated Test F1 drops from **`0.6859` → `0.4156`** and Accuracy falls to **`0.7108`** (below the `0.8435` always-0 baseline). Because of that, the model is best used for **post-visit / checkout follow-up** (such as abandoned-cart emails), not first-minute live pop-ups.
