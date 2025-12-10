# src/utils.py

def label_to_text(label):
    mapping = {0: "Negative", 1: "Positive"}
    return mapping.get(label, "Unknown")
