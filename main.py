import pandas as pd
import time
import os

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, f1_score

# -----------------------------
# CONFIG
# -----------------------------
DATA_PATH = "data/train.csv"
RESULTS_PATH = "results/results.txt"
SAMPLE_SIZE = 50000

# Ensure results folder exists
os.makedirs("results", exist_ok=True)

# Clear old results (important)
open(RESULTS_PATH, "w").close()

# -----------------------------
# LOAD DATASET
# -----------------------------
print("📥 Loading dataset...")
df = pd.read_csv(DATA_PATH, header=None)
df.columns = ["label", "title", "review"]

# Convert labels (1,2 → 0,1)
df["label"] = df["label"] - 1

# -----------------------------
# CLEAN DATA
# -----------------------------
print("🧹 Preprocessing data...")

df["title"] = df["title"].fillna("")
df["review"] = df["review"].fillna("")

# Combine text
df["text"] = df["title"] + " " + df["review"]

# Lowercase
df["text"] = df["text"].str.lower()

# Reduce size (avoid memory issues)
df = df.sample(SAMPLE_SIZE, random_state=42)

print(f"📊 Dataset size used: {len(df)}")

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
    total_time = round(end - start, 2)

    print("Accuracy:", round(acc, 4))
    print("F1 Score:", round(f1, 4))
    print("Time Taken:", total_time, "seconds")
    print(classification_report(y_test, y_pred))

    # Save results
    with open(RESULTS_PATH, "a") as f:
        f.write(f"\n===== {vec_name} + {model_name} =====\n")
        f.write(f"Accuracy: {round(acc,4)}\n")
        f.write(f"F1 Score: {round(f1,4)}\n")
        f.write(f"Time: {total_time} sec\n")
        f.write(classification_report(y_test, y_pred))
        f.write("\n")

# -----------------------------
# VECTORIZERS
# -----------------------------
print("\n⚙️ Initializing vectorizers...")

bow = CountVectorizer(stop_words='english', max_features=10000)
tfidf = TfidfVectorizer(stop_words='english', max_features=10000)

# -----------------------------
# MODELS
# -----------------------------
print("🤖 Initializing models...")

lr = LogisticRegression(max_iter=200)
svm = LinearSVC()

# -----------------------------
# RUN EXPERIMENTS
# -----------------------------
print("\n🚀 Running experiments...")

run_model(bow, lr, "BoW", "Logistic Regression")
run_model(tfidf, lr, "TF-IDF", "Logistic Regression")
run_model(tfidf, svm, "TF-IDF", "SVM")

print("\n✅ All experiments completed. Results saved in results/results.txt")