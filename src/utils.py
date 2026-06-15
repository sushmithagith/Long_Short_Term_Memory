"""
src/utils.py
-------------
Generic utility helpers shared across the project:
  - reproducibility (seed setting)
  - device selection (CPU / GPU)
  - pickle save / load helpers
  - text cleaning function used by both training and inference
  - simple logging helper
"""

import os
import re
import pickle
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seed across python, numpy and torch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return the best available torch device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def clean_text(text: str) -> str:
    """
    Basic text cleaning used consistently for both training and inference.

    Steps:
      1. Lowercase the text
      2. Remove URLs
      3. Remove non-alphanumeric characters (keep spaces)
      4. Collapse multiple spaces
      5. Strip leading / trailing whitespace
    """
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # remove URLs
    text = re.sub(r"[^a-z0-9\s]", " ", text)               # keep letters/numbers
    text = re.sub(r"\d+", " <num> ", text)                 # normalize numbers
    text = re.sub(r"\s+", " ", text).strip()               # collapse whitespace
    return text


def save_pickle(obj, path: str) -> None:
    """Save a python object to disk using pickle, creating directories if needed."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(obj, f)
    except Exception as exc:  # pragma: no cover
        raise IOError(f"Failed to save pickle file at '{path}': {exc}") from exc


def load_pickle(path: str):
    """Load a python object from a pickle file. Raises FileNotFoundError if missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required artifact not found: '{path}'")
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as exc:  # pragma: no cover
        raise IOError(f"Failed to load pickle file at '{path}': {exc}") from exc


def ensure_dir(path: str) -> None:
    """Create a directory (and parents) if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def log(message: str) -> None:
    """Simple timestamped console logger."""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")
