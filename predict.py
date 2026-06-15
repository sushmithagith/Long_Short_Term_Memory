"""
predict.py
-----------
Loads the trained LSTM model and associated artifacts (tokenizer / vocabulary,
label encoder, model config) and exposes a simple `predict_message` function
that returns the predicted label (ham/spam) and class probabilities for a
given SMS message.

All paths are resolved relative to this file's location so the script works
identically on a local machine, GitHub, and Streamlit Cloud.
"""

import os
import sys

import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.model import LSTMClassifier              # noqa: E402
from src.utils import clean_text, load_pickle, get_device  # noqa: E402

ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.pth")
TOKENIZER_PATH = os.path.join(ARTIFACTS_DIR, "tokenizer.pkl")
LABEL_ENCODER_PATH = os.path.join(ARTIFACTS_DIR, "label_encoder.pkl")
CONFIG_PATH = os.path.join(ARTIFACTS_DIR, "config.pkl")


class SpamPredictor:
    """
    Wraps the trained model + preprocessing artifacts for easy inference.

    Usage
    -----
    >>> predictor = SpamPredictor()
    >>> predictor.predict("Congratulations! You won a free prize, call now!")
    {'label': 'spam', 'confidence': 0.97, 'probabilities': {'ham': 0.03, 'spam': 0.97}}
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        tokenizer_path: str = TOKENIZER_PATH,
        label_encoder_path: str = LABEL_ENCODER_PATH,
        config_path: str = CONFIG_PATH,
    ):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.label_encoder_path = label_encoder_path
        self.config_path = config_path

        self.device = get_device()
        self.model = None
        self.vocab = None
        self.label_encoder = None
        self.config = None
        self._error = None

        self._load_artifacts()

    @property
    def is_ready(self) -> bool:
        """True if the model and all preprocessing artifacts were loaded successfully."""
        return self.model is not None and self.vocab is not None and self.label_encoder is not None

    @property
    def error_message(self):
        """Return any error encountered while loading artifacts, or None."""
        return self._error

    def _load_artifacts(self) -> None:
        """Load tokenizer, label encoder, config and model weights. Any failures
        are captured in `self._error` so the caller (e.g. Streamlit app) can
        display a friendly message instead of crashing."""
        try:
            self.vocab = load_pickle(self.tokenizer_path)
            self.label_encoder = load_pickle(self.label_encoder_path)
            self.config = load_pickle(self.config_path)

            self.model = LSTMClassifier(
                vocab_size=self.config["vocab_size"],
                embedding_dim=self.config["embedding_dim"],
                hidden_dim=self.config["hidden_dim"],
                num_layers=self.config["num_layers"],
                num_classes=self.config["num_classes"],
                dropout=self.config["dropout"],
                bidirectional=self.config["bidirectional"],
                pad_idx=self.config["pad_idx"],
            )

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Model weights not found at '{self.model_path}'. "
                    "Please run `python train.py` first."
                )

            state_dict = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()

        except FileNotFoundError as exc:
            self._error = str(exc)
            self.model = None
        except Exception as exc:  # pragma: no cover
            self._error = f"Failed to load model artifacts: {exc}"
            self.model = None

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        """
        Predict whether `text` is spam or ham.

        Returns
        -------
        dict with keys:
          - 'label': 'ham' or 'spam'
          - 'confidence': float, probability of the predicted class
          - 'probabilities': dict mapping each class name to its probability
        Raises
        ------
        RuntimeError if the model/artifacts were not loaded successfully.
        ValueError if the input text is empty after cleaning.
        """
        if not self.is_ready:
            raise RuntimeError(
                self._error or "Model is not ready. Please train the model first."
            )

        if text is None or not str(text).strip():
            raise ValueError("Input message is empty. Please enter some text.")

        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Input message contains no usable text after cleaning.")

        encoded = self.vocab.encode(cleaned)
        tensor = torch.tensor([encoded], dtype=torch.long).to(self.device)

        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx = int(probs.argmax())
        pred_label = self.label_encoder.inverse_transform([pred_idx])[0]

        prob_dict = {
            cls: float(probs[idx])
            for idx, cls in enumerate(self.label_encoder.classes_)
        }

        return {
            "label": pred_label,
            "confidence": float(probs[pred_idx]),
            "probabilities": prob_dict,
        }


def predict_message(text: str) -> dict:
    """Convenience function for one-off predictions (loads artifacts each call).
    For repeated use (e.g. in the Streamlit app), prefer instantiating
    `SpamPredictor` once and reusing it."""
    predictor = SpamPredictor()
    return predictor.predict(text)


if __name__ == "__main__":
    sample_messages = [
        "Congratulations! You've won a FREE iPhone, call 08001234567 now to claim!",
        "Hey, are we still on for lunch today?",
        "URGENT: Your account will be suspended, verify at http://bit.ly/verify now",
        "Don't forget to bring the documents for tomorrow's meeting.",
    ]

    predictor = SpamPredictor()
    if not predictor.is_ready:
        print(f"Predictor not ready: {predictor.error_message}")
        print("Run `python train.py` to generate the required artifacts.")
    else:
        for msg in sample_messages:
            result = predictor.predict(msg)
            print(f"Message : {msg}")
            print(f"Prediction: {result['label'].upper()} (confidence: {result['confidence']:.2%})")
            print(f"Probabilities: {result['probabilities']}")
            print("-" * 60)
