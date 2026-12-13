# Datheon Machine Learning & NLP Portfolio Tasks

A collection of four end-to-end machine learning and natural language processing (NLP) projects completed as structured portfolio tasks on Datheon, covering multi-class classification, regularized regression, imbalanced classification, and text sentiment analysis.

---

## Overview

| # | Task | Domain / Problem | Core Techniques & Models | Key Evaluation Metrics & Outputs |
| :- | :--- | :--- | :--- | :--- |
| 1 | **Multi-Class Benchmark Classification Pipeline** | Multi-class classification (Iris / Wine dataset)[cite: 25] | `StandardScaler`, 80/20 train/test split, Logistic Regression, Decision Tree Classifier[cite: 25] | Accuracy, Precision, Recall, F1-score, confusion matrix heatmap, decision boundary plot[cite: 25] |
| 2 | **Real Estate Housing Price Prediction** | Continuous regression on California Housing data[cite: 26] | Missing value imputation, correlation heatmap, feature scaling/encoding, OLS, Ridge (L2), Lasso (L1), `GridSearchCV`[cite: 26] | RMSE, MAE, $R^2$, predicted vs. actual plot, residual distribution curves[cite: 26] |
| 3 | **Predictive Customer Churn Classifier** | Telecom customer attrition with class imbalance[cite: 27] | Numeric conversion (`TotalCharges`), `OneHotEncoder`, SMOTE / class weighting, Random Forest, XGBoost[cite: 27] | ROC-AUC curve (target $> 80\%$), confusion matrix, top 10 feature importances[cite: 27] |
| 4 | **NLP Sentiment Classification on Customer Reviews** | Sentiment polarity classification on review text[cite: 28] | Text cleaning & tokenization (lowercasing, punctuation/HTML removal, stopwords, lemmatization), `TfidfVectorizer` (`max_features=5000`), Multinomial Naive Bayes, Logistic Regression[cite: 28] | Classification accuracy benchmarks, custom `predict_sentiment()` helper[cite: 28] |

---

## Project Breakdown

### 1. Multi-Class Benchmark Classification Pipeline (Iris / Wine)
* **Objective:** Build an end-to-end supervised multi-class classification pipeline on the Iris or Wine dataset[cite: 25].
* **Workflow:**
  * Load the dataset with `pandas` and explore feature relationships using Seaborn pairplots[cite: 25].
  * Normalize features using `StandardScaler()` and split the data into an 80/20 train/test set[cite: 25].
  * Train `LogisticRegression` and `DecisionTreeClassifier` models[cite: 25].
  * Evaluate classification accuracy, precision, recall, and F1-score, and visualize a confusion matrix heatmap alongside decision boundaries[cite: 25].
* **Tools:** Python, Scikit-Learn, Pandas, Seaborn / Matplotlib[cite: 25].

### 2. Real Estate Housing Price Prediction (Ridge & Lasso Regression)
* **Objective:** Predict median house values on the California Housing dataset while addressing feature interactions, missing values, and multicollinearity[cite: 26].
* **Workflow:**
  * Impute null values, inspect correlations via a heatmap, standardize continuous features, encode categorical attributes, and engineer interaction features[cite: 26].
  * Compare Ordinary Least Squares (OLS), Ridge ($L_2$), and Lasso ($L_1$) regression models across `alpha` hyperparameters tuned with `GridSearchCV`[cite: 26].
  * Benchmark RMSE, MAE, and $R^2$ scores, and plot predicted vs. actual values along with residual distribution curves[cite: 26].
* **Tools:** Python, Scikit-Learn (`LinearRegression`, `Ridge`, `Lasso`), `GridSearchCV`[cite: 26].

### 3. Predictive Customer Churn Classifier (Random Forest & XGBoost)
* **Objective:** Predict customer churn from telecom subscription records while handling class imbalance and optimizing ROC-AUC ($> 80\%$)[cite: 27].
* **Workflow:**
  * Convert `TotalCharges` to numeric values, handle missing entries, and encode categorical features using `OneHotEncoder`[cite: 27].
  * Address class imbalance using SMOTE or class weighting (`scale_pos_weight`)[cite: 27].
  * Train `RandomForestClassifier` and `XGBClassifier` models with cross-validation, plot ROC-AUC curves and confusion matrices, and extract the top 10 most influential features[cite: 27].
* **Tools:** Python, Scikit-Learn, Random Forest, XGBoost, `imbalanced-learn` (SMOTE), ROC-AUC[cite: 27].

### 4. NLP Sentiment Classification on Customer Reviews (TF-IDF)
* **Objective:** Classify positive and negative sentiment in customer product or movie reviews using NLP preprocessing and TF-IDF features[cite: 28].
* **Workflow:**
  * Clean and tokenize raw review text (removing HTML tags and punctuation, lowercasing, removing stopwords, and lemmatizing) using NLTK/spaCy or regex[cite: 28].
  * Vectorize text into numerical features using `TfidfVectorizer(max_features=5000)`[cite: 28].
  * Train Multinomial Naive Bayes and Logistic Regression classifiers, compare accuracy benchmarks, and build a `predict_sentiment()` helper to test custom input phrases[cite: 28].
* **Tools:** Python, NLTK / spaCy, `TfidfVectorizer`, Naive Bayes, Scikit-Learn[cite: 28].

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone (https://github.com/sethmini-ruwinthi/Datheon_Machine_Learning_and_Data_Science_Internship.git)
   
