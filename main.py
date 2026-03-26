import pandas as pd
import time

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, f1_score

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("data/train.csv", header=None)
df.columns = ["label", "title", "review"]

# Convert labels (1,2 → 0,1)
df["label"] = df["label"] - 1

# -----------------------------
# CLEAN DATA
# -----------------------------
df["title"] = df["title"].fillna("")
df["review"] = df["review"].fillna("")

# Combine text
df["text"] = df["title"] + " " + df["review"]

# Lowercase
df["text"] = df["text"].str.lower()

# ⚠️ IMPORTANT: avoid memory issues
df = df.sample(50000, random_state=42)

# -----------------------------
# SPLIT DATA
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

# -----------------------------
# FUNCTION
# -----------------------------
def run_model(vectorizer, model, vec_name, model_name):
    print(f"\n===== {vec_name} + {model_name} =====")

    start = time.time()

    # Vectorization
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Training
    model.fit(X_train_vec, y_train)

    # Prediction
    y_pred = model.predict(X_test_vec)

    end = time.time()

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("Accuracy:", acc)
    print("F1 Score:", f1)
    print("Time Taken:", round(end - start, 2), "seconds")
    print(classification_report(y_test, y_pred))

    # Save results
    with open("results/results.txt", "a") as f:
        f.write(f"\n{vec_name} + {model_name}\n")
        f.write(f"Accuracy: {acc}\n")
        f.write(f"F1 Score: {f1}\n")
        f.write(f"Time: {round(end - start, 2)} sec\n")

# -----------------------------
# VECTORIZERS
# -----------------------------
bow = CountVectorizer(stop_words='english', max_features=10000)
tfidf = TfidfVectorizer(stop_words='english', max_features=10000)

# -----------------------------
# MODELS
# -----------------------------
lr = LogisticRegression(max_iter=200)
svm = LinearSVC()

# -----------------------------
# RUN EXPERIMENTS
# -----------------------------
run_model(bow, lr, "BoW", "Logistic Regression")
run_model(tfidf, lr, "TF-IDF", "Logistic Regression")
run_model(tfidf, svm, "TF-IDF", "SVM")