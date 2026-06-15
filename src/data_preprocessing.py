"""
src/data_preprocessing.py
--------------------------
Handles:
  - Loading and cleaning the SMS Spam dataset
  - Building a vocabulary (tokenizer) from text
  - Encoding text into padded integer sequences
  - A PyTorch Dataset wrapper for the SMS messages

The "tokenizer" used here is a simple word-level vocabulary (dict mapping
token -> index) saved as a pickle file (artifacts/tokenizer.pkl). This is
intentionally lightweight (no external tokenizer dependency such as
HuggingFace) so the project has minimal dependencies and works reliably
both locally and on Streamlit Cloud.
"""

import os
from collections import Counter
from typing import List, Dict, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils import clean_text


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


class Vocabulary:
    """
    Simple word-level vocabulary / tokenizer.

    Attributes
    ----------
    word2idx : dict
        Mapping from token string -> integer index.
    idx2word : dict
        Mapping from integer index -> token string.
    max_len : int
        Maximum sequence length used for padding / truncation.
    """

    def __init__(self, max_vocab_size: int = 5000, max_len: int = 30):
        self.max_vocab_size = max_vocab_size
        self.max_len = max_len
        self.word2idx: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx2word: Dict[int, str] = {0: PAD_TOKEN, 1: UNK_TOKEN}

    def build(self, texts: List[str]) -> None:
        """Build the vocabulary from a list of (already cleaned) texts."""
        counter = Counter()
        for text in texts:
            counter.update(text.split())

        most_common = counter.most_common(self.max_vocab_size - len(self.word2idx))
        for word, _ in most_common:
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, text: str) -> List[int]:
        """Convert a cleaned text string into a padded/truncated list of integer ids."""
        tokens = text.split()
        ids = [self.word2idx.get(tok, self.word2idx[UNK_TOKEN]) for tok in tokens]

        if len(ids) >= self.max_len:
            ids = ids[: self.max_len]
        else:
            ids = ids + [self.word2idx[PAD_TOKEN]] * (self.max_len - len(ids))

        return ids

    def __len__(self) -> int:
        return len(self.word2idx)


class SMSDataset(Dataset):
    """PyTorch Dataset wrapping encoded SMS messages and their labels."""

    def __init__(self, sequences: List[List[int]], labels: List[int]):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.labels[idx]


def load_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load the SMS spam dataset from a CSV file.

    The function is tolerant of two common column layouts:
      1. ['label', 'message']                 (our generated / cleaned dataset)
      2. ['v1', 'v2', ...]                     (original Kaggle SMS Spam Collection)

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If the required columns cannot be found.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found at '{csv_path}'.")

    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin-1")

    columns = {c.lower(): c for c in df.columns}

    if "label" in columns and "message" in columns:
        df = df[[columns["label"], columns["message"]]]
        df.columns = ["label", "message"]
    elif "v1" in columns and "v2" in columns:
        df = df[[columns["v1"], columns["v2"]]]
        df.columns = ["label", "message"]
    else:
        raise ValueError(
            f"Could not find expected columns in '{csv_path}'. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.dropna(subset=["label", "message"]).reset_index(drop=True)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])].reset_index(drop=True)

    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply text cleaning to the 'message' column and drop empty rows afterwards."""
    df = df.copy()
    df["clean_message"] = df["message"].apply(clean_text)
    df = df[df["clean_message"].str.len() > 0].reset_index(drop=True)
    return df


def prepare_datasets(
    df: pd.DataFrame,
    vocab: Vocabulary,
    label2idx: Dict[str, int],
) -> Tuple[List[List[int]], List[int]]:
    """Encode all messages and labels using the provided vocabulary and label map."""
    sequences = [vocab.encode(text) for text in df["clean_message"]]
    labels = [label2idx[label] for label in df["label"]]
    return sequences, labels
