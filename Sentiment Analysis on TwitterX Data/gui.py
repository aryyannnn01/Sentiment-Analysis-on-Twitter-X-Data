import tkinter as tk
from tkinter import scrolledtext, messagebox

from predict import SentimentPredictor


class SentimentApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Tweet Sentiment Analyzer")
        self.root.geometry("500x400")

        # Create predictor (loads models once)
        self.predictor = SentimentPredictor()

        # Title label
        self.title_label = tk.Label(
            root,
            text="Twitter/X Sentiment Analysis",
            font=("Segoe UI", 14, "bold")
        )
        self.title_label.pack(pady=10)

        # Input label
        self.input_label = tk.Label(root, text="Enter tweet text:")
        self.input_label.pack(anchor="w", padx=20)

        # Text area for tweet input
        self.text_area = scrolledtext.ScrolledText(root, wrap=tk.WORD, height=6)
        self.text_area.pack(fill="both", expand=False, padx=20, pady=5)

        # Analyze button
        self.analyze_button = tk.Button(
            root,
            text="Analyze Sentiment",
            command=self.analyze_sentiment
        )
        self.analyze_button.pack(pady=10)

        # Result labels
        self.result_frame = tk.Frame(root)
        self.result_frame.pack(fill="x", padx=20, pady=10)

        self.tfidf_label = tk.Label(self.result_frame, text="TF-IDF Sentiment: -")
        self.tfidf_label.pack(anchor="w")

        self.transformer_label = tk.Label(self.result_frame, text="Transformer Sentiment: -")
        self.transformer_label.pack(anchor="w")

    def analyze_sentiment(self):
        tweet = self.text_area.get("1.0", tk.END).strip()

        if not tweet:
            messagebox.showwarning("Input Required", "Please enter a tweet to analyze.")
            return

        # Try TF-IDF prediction (if model exists)
        tfidf_sent = None
        try:
            tfidf_pred = self.predictor.predict_tfidf(tweet)
            if tfidf_pred == 1:
                tfidf_sent = "Positive"
            elif tfidf_pred == 0:
                tfidf_sent = "Negative"
            else:
                tfidf_sent = str(tfidf_pred)
        except Exception as e:
            tfidf_sent = f"Error / Not available"

        # Transformer prediction
        try:
            transformer_pred = self.predictor.predict_transformer(tweet)
        except Exception as e:
            transformer_pred = f"Error: {e}"

        self.tfidf_label.config(text=f"TF-IDF Sentiment: {tfidf_sent}")
        self.transformer_label.config(text=f"Transformer Sentiment: {transformer_pred}")


if __name__ == "__main__":
    root = tk.Tk()
    app = SentimentApp(root)
    root.mainloop()
