from preprocess import TextPreprocessor
from model_tfidf import TfidfSentimentModel
import pandas as pd

def train_model():
    df = pd.read_csv("data/tweets.csv")  # path ok
    pre = TextPreprocessor()

    df["cleaned"] = df["tweet"].apply(pre.clean_text)

    model = TfidfSentimentModel()
    model.train(df["cleaned"], df["sentiment"])

    model.save("models/tfidf_model.pkl")   # ✅ important
    print("Model trained & saved successfully!")

if __name__ == "__main__":
    train_model()
