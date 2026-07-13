# 📝 Comment Category Prediction using Machine Learning

A complete end-to-end machine learning pipeline for multi-class comment category prediction using Natural Language Processing (NLP), feature engineering, and ensemble learning.

---

## 📌 Project Overview

This project aims to classify user comments into predefined categories by leveraging both textual and structured features.

The complete pipeline includes:

- Exploratory Data Analysis (EDA)
- Data Cleaning & Preprocessing
- Feature Engineering
- TF-IDF Vectorization
- Handling Class Imbalance using SMOTE
- Model Training & Hyperparameter Tuning
- Ensemble Learning
- Performance Evaluation
- Test Set Prediction

The objective is to build a robust classification model that performs well across all classes while maximizing the **Macro F1 Score**.

---

# 📂 Dataset

The dataset consists of textual comments along with several metadata features.

### Input Features

- Comment Text
- Gender
- Race
- Religion
- Disability
- Upvotes
- Downvotes
- Other categorical attributes

### Target

- Comment Category

---

# 🚀 Project Pipeline

```text
Raw Dataset
      │
      ▼
Exploratory Data Analysis
      │
      ▼
Data Cleaning
      │
      ▼
Missing Value Handling
      │
      ▼
Feature Engineering
      │
      ▼
TF-IDF Vectorization
      │
      ▼
Encoding & Scaling
      │
      ▼
SMOTE Oversampling
      │
      ▼
Model Training
      │
      ▼
Hyperparameter Tuning
      │
      ▼
Voting Ensemble
      │
      ▼
Prediction
```

---

# 🔍 Exploratory Data Analysis

The notebook includes:

- Missing value analysis
- Target class distribution
- Numerical feature analysis
- Categorical feature analysis
- Text length analysis
- Correlation analysis
- Feature visualization

---

# ⚙️ Data Preprocessing

The preprocessing pipeline includes:

- Missing value imputation
- Text cleaning
- Feature encoding
- Numerical feature scaling
- TF-IDF vectorization
- Sparse matrix generation

---

# 🧠 Feature Engineering

Additional handcrafted features were generated from the text, including:

- Character Count
- Word Count
- Digit Count
- Uppercase Count
- Exclamation Count
- Text-based statistical features

These engineered features were combined with TF-IDF representations to improve predictive performance.

---

# 🤖 Machine Learning Models

The following models were trained and evaluated:

- Logistic Regression
- LightGBM
- Voting Ensemble Classifier

Hyperparameter tuning was performed to improve model performance.

---

# 📊 Evaluation Metric

The primary evaluation metric is:

**Macro F1 Score**

Macro F1 treats every class equally, making it suitable for imbalanced multi-class classification tasks.

---

# 🛠️ Technologies Used

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Imbalanced-learn
- Matplotlib
- Seaborn

---

# 📁 Repository Structure

```
comment-category-prediction/
│
├── notebook.ipynb
├── README.md
└── requirements.txt
```

---

# 📈 Future Improvements

Potential improvements include:

- Transformer-based models (BERT, RoBERTa)
- Sentence Transformers
- Cross-validation ensemble
- Explainable AI using SHAP
- FastAPI deployment
- Model monitoring pipeline

---

# 🎯 Learning Outcomes

This project demonstrates practical experience with:

- Natural Language Processing
- Feature Engineering
- Text Vectorization
- Handling Imbalanced Data
- Ensemble Learning
- Model Evaluation
- End-to-End Machine Learning Pipeline

---

⭐ If you found this project useful, consider giving it a star!
