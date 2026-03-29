from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

def get_bow():
    return CountVectorizer(stop_words='english', max_features=10000)

def get_tfidf():
    return TfidfVectorizer(stop_words='english', max_features=10000)
