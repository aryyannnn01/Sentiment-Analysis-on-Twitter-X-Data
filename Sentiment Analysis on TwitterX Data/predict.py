from preprocess import TextPreprocessor
from model_tfidf import TfidfSentimentModel
from model_transformer import TransformerSentimentModel

class SentimentPredictor:
    def __init__(self):
        self.preprocessor = TextPreprocessor()

        # TF-IDF model (make sure models/tfidf_model.pkl exists; you already trained it)
        self.tfidf_model = TfidfSentimentModel()
        self.tfidf_model.load()   # loads models/tfidf_model.pkl

        # Transformer model
        self.transformer_model = TransformerSentimentModel()

    def predict_tfidf(self, text):
        cleaned = self.preprocessor.clean_text(text)
        return self.tfidf_model.predict(cleaned)

    def predict_transformer(self, text):
        return self.transformer_model.predict(text)
