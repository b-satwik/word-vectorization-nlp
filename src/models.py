from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

def get_logistic():
    return LogisticRegression(max_iter=200)

def get_svm():
    return LinearSVC()
