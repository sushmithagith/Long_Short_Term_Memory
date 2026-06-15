"""
src/model.py
-------------
Defines the PyTorch LSTM model used for SMS Spam classification.
"""

import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    """
    A simple but effective LSTM-based text classifier.

    Architecture
    ------------
    Embedding -> LSTM (optionally bidirectional, multi-layer) -> Dropout
              -> Fully Connected -> Output logits (num_classes)

    Parameters
    ----------
    vocab_size : int
        Size of the vocabulary (number of unique tokens, including
        <pad> and <unk>).
    embedding_dim : int
        Dimensionality of the word embedding vectors.
    hidden_dim : int
        Number of features in the LSTM hidden state.
    num_layers : int
        Number of stacked LSTM layers.
    num_classes : int
        Number of output classes (2 for ham/spam).
    dropout : float
        Dropout probability applied after the LSTM and between
        stacked LSTM layers (if num_layers > 1).
    bidirectional : bool
        Whether to use a bidirectional LSTM.
    pad_idx : int
        Index of the padding token in the vocabulary (used so the
        embedding layer learns a zero/near-zero vector for padding).
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        pad_idx: int = 0,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx,
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_output_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_len) containing token ids.

        Returns
        -------
        torch.Tensor
            Output logits of shape (batch_size, num_classes).
        """
        # x: (batch, seq_len)
        embedded = self.embedding(x)            # (batch, seq_len, embedding_dim)
        lstm_out, (hidden, _) = self.lstm(embedded)  # lstm_out: (batch, seq_len, hidden*dirs)

        if self.lstm.bidirectional:
            # Concatenate the final forward and backward hidden states
            final_hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            final_hidden = hidden[-1]

        out = self.dropout(final_hidden)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        logits = self.fc2(out)
        return logits
