# src/model_transformer.py

from transformers import pipeline

class TransformerSentimentModel:
    def __init__(self):
        self.classifier = pipeline(
            "sentiment-analysis",
            model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
        )

    def predict(self, text):
        result = self.classifier(text)[0]
        return result["label"]
