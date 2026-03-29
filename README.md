# Word Vectorization Models in NLP

## Overview
This project explores word vectorization techniques in Natural Language Processing (NLP), focusing on Bag of Words (BoW) and TF-IDF. The aim is to analyze their impact on classification performance and computational efficiency.

## Objective
To compare Bag of Words and TF-IDF vectorization methods and evaluate their performance using machine learning models.

## Dataset
Amazon Review Polarity Dataset  
https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews  

Note: Dataset is not included due to its large size.

## Methods Used
Vectorization:
- Bag of Words (BoW)
- TF-IDF

Models:
- Logistic Regression
- Support Vector Machine (SVM)

## Project Structure
```
word-vectorization/
├── data/
├── results/
├── report/
├── presentation/
├── src/
├── screenshots/
│   ├── output_summary.png
│   ├── output_detailed.png
├── main.py
├── README.md
└── requirements.txt
```


## Results

| Method | Model | Accuracy | F1 Score | Time (s) |
|--------|------|----------|----------|----------|
| BoW | Logistic Regression | 0.8581 | 0.8592 | 3.29 |
| TF-IDF | Logistic Regression | 0.8752 | 0.8754 | 2.58 |
| TF-IDF | SVM | 0.8614 | 0.8621 | 3.52 |

## Screenshots

### Model Output
![Summary](screenshots/output_summary.png)

### Classification Report
![Detailed](screenshots/output_detailed.png)

## Key Insights
- TF-IDF provides better accuracy and F1-score than BoW
- TF-IDF performs efficiently due to optimized sparse representations
- BoW does not account for word importance
- Logistic Regression performs slightly better than SVM in this case

## How to Run
```bash
pip install -r requirements.txt
python main.py
```
## Conclusion

TF-IDF combined with Logistic Regression provides the best balance between accuracy and computational efficiency for >

# Authors
Boyina Bala Satwik, 
C. Charith Reddy
# Subject
Machine Learning in Cybersecurity (24CYS214)

---
