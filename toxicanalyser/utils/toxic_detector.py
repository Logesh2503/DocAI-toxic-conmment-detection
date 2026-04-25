"""
Toxic Comment Detector using HuggingFace transformers.
Uses a fine-tuned model for multi-label toxicity classification.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np

# Using unitary/toxic-bert which is fine-tuned for toxicity detection
MODEL_NAME = "unitary/toxic-bert"

# Labels from the Jigsaw Toxic Comment dataset
TOXIC_LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]

LABEL_DISPLAY = {
    "toxic": "Toxic",
    "severe_toxic": "Severely Toxic",
    "obscene": "Obscene",
    "threat": "Threatening",
    "insult": "Insulting",
    "identity_hate": "Identity Hate"
}

LABEL_COLORS = {
    "toxic": "#FF4B4B",
    "severe_toxic": "#8B0000",
    "obscene": "#FF6B35",
    "threat": "#CC0000",
    "insult": "#FF8C00",
    "identity_hate": "#9B1C31"
}

_tokenizer = None
_model = None


def load_model():
    """Load the toxic-bert model (cached after first load)."""
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()
    return _tokenizer, _model


def analyze_toxicity(text: str, threshold: float = 0.5) -> dict:
    """
    Analyze a text for toxicity.

    Returns:
        dict with keys:
          - is_toxic (bool)
          - overall_score (float 0-1)
          - labels (dict label->score)
          - active_labels (list of triggered labels)
          - severity (str: clean/mild/moderate/severe)
    """
    if not text or not text.strip():
        return {
            "is_toxic": False,
            "overall_score": 0.0,
            "labels": {l: 0.0 for l in TOXIC_LABELS},
            "active_labels": [],
            "severity": "clean",
            "error": None
        }

    try:
        tokenizer, model = load_model()
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        with torch.no_grad():
            outputs = model(**inputs)
            scores = torch.sigmoid(outputs.logits).squeeze().numpy()

        # Map scores to labels
        label_scores = {}
        for i, label in enumerate(TOXIC_LABELS):
            label_scores[label] = float(scores[i]) if i < len(scores) else 0.0

        overall = float(np.max(list(label_scores.values())))
        active = [l for l, s in label_scores.items() if s >= threshold]
        is_toxic = len(active) > 0

        # Determine severity
        if not is_toxic:
            severity = "clean"
        elif overall < 0.6:
            severity = "mild"
        elif overall < 0.85:
            severity = "moderate"
        else:
            severity = "severe"

        return {
            "is_toxic": is_toxic,
            "overall_score": overall,
            "labels": label_scores,
            "active_labels": active,
            "severity": severity,
            "error": None
        }

    except Exception as e:
        return {
            "is_toxic": False,
            "overall_score": 0.0,
            "labels": {l: 0.0 for l in TOXIC_LABELS},
            "active_labels": [],
            "severity": "unknown",
            "error": str(e)
        }


def batch_analyze(texts: list[str], threshold: float = 0.5) -> list[dict]:
    """Analyze a list of texts for toxicity."""
    return [analyze_toxicity(t, threshold) for t in texts]


def get_severity_color(severity: str) -> str:
    colors = {
        "clean": "#00C851",
        "mild": "#FFBB33",
        "moderate": "#FF8800",
        "severe": "#FF4444",
        "unknown": "#9E9E9E"
    }
    return colors.get(severity, "#9E9E9E")


def get_severity_emoji(severity: str) -> str:
    emojis = {
        "clean": "✅",
        "mild": "⚠️",
        "moderate": "🔶",
        "severe": "🚨",
        "unknown": "❓"
    }
    return emojis.get(severity, "❓")
