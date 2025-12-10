# main.py

from predict import SentimentPredictor



if __name__ == "__main__":
    sa = SentimentPredictor()

    text = input("Enter tweet: ")

    print("\nTF-IDF Prediction:", sa.predict_tfidf(text))
    print("Transformer Prediction:", sa.predict_transformer(text))
