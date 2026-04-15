# Titanic Survival Prediction using Machine Learning

## Project Overview
Predicts whether a Titanic passenger survived the shipwreck using machine learning. Follows a complete Data Mining pipeline.

**Submitted by:** Bushra Bakht  
**Course:** Data Mining (Mid-Term Project)  
**Dataset:** Titanic (Kaggle)

---

## Results

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | 80.45% | 0.7287 | 0.8614 |
| Decision Tree | 77.65% | 0.6774 | 0.8053 |
| Random Forest | 79.33% | 0.7132 | 0.8344 |

**Best Model:** Logistic Regression (ROC-AUC = 0.8614)

---

## Top Features Driving Survival (Random Forest)

| Feature | Importance |
|---------|------------|
| Sex (Gender) | Highest |
| Fare | High |
| Age | High |
| Passenger Class | High |
| Family Size | Medium |

---

## Data Mining Pipeline

1. Problem Definition
2. Data Collection
3. Data Preprocessing
4. Exploratory Data Analysis
5. Feature Engineering
6. Model Development
7. Evaluation
8. Interpretation

---

## Dataset

| Attribute | Value |
|-----------|-------|
| Source | [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic/data) |
| Records | 891 |
| Features | 12 |
| Target | Survived (0/1) |

---

## Requirements

- Python 3.8+
- pandas, numpy, scikit-learn
- matplotlib, seaborn

---

## How to Run

```bash
pip install -r requirements.txt
python survival_prediction.py


