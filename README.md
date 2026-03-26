# Word Vectorization Models - NLP

## Objective
To compare Bag of Words and TF-IDF vectorization techniques and analyze performance vs time complexity.

## Dataset
Amazon Review Polarity Dataset  
https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews

Note: Dataset is not included due to large size.

## Methods Used
- Bag of Words (BoW)
- TF-IDF
- Logistic Regression
- Support Vector Machine (SVM)

## Results

| Method | Model | Accuracy | F1 Score | Time |
|--------|------|----------|----------|------|
| BoW | Logistic Regression | 0.8581 | 0.8592 | 3.29 |
| TF-IDF | Logistic Regression | 0.8752 | 0.8754 | 2.38 |
| TF-IDF | SVM | 0.8614 | 0.8620 | 3.36 |

## How to Run
```bash
pip install -r requirements.txt
python main.py
