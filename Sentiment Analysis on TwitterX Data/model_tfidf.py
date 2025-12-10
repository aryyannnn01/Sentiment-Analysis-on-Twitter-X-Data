# src/model_tfidf.py

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

class TfidfSentimentModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model = LogisticRegression()

    def train(self, texts, labels):
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)

    def save(self, path="models/tfidf_model.pkl"):
        with open(path, "wb") as f:
            pickle.dump((self.vectorizer, self.model), f)

    def load(self, path="models/tfidf_model.pkl"):
        with open(path, "rb") as f:
            self.vectorizer, self.model = pickle.load(f)

    def predict(self, text):
        X = self.vectorizer.transform([text])
        return self.model.predict(X)[0]
