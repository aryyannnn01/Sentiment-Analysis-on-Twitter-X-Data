# src/preprocess.py

import re
import string
import nltk

try:
    from nltk.corpus import stopwords
    _ = stopwords.words('english')
except LookupError:
    import nltk
    nltk.download('stopwords')
    from nltk.corpus import stopwords


class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#", "", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = " ".join([word for word in text.split() if word not in self.stop_words])
        return text
