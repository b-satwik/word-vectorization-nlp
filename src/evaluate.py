from sklearn.metrics import accuracy_score, f1_score

def evaluate(y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    return acc, f1
