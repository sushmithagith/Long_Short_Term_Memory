"""
train.py
---------
End-to-end training pipeline for the SMS Spam Classification project.

Pipeline stages:
  1. Dataset acquisition  - tries to download the Kaggle "SMS Spam Collection
                             Dataset" automatically; falls back to the bundled
                             data/dataset.csv if Kaggle credentials/network
                             are unavailable.
  2. Data cleaning          - lowercase, remove punctuation/URLs/numbers, etc.
  3. EDA                    - prints class distribution & message length stats,
                             saves a couple of plots to artifacts/.
  4. Preprocessing           - builds vocabulary, encodes text, label encoding.
  5. Train / test split     - via scikit-learn.
  6. Model training          - PyTorch LSTM classifier.
  7. Evaluation              - Accuracy, Precision, Recall, F1-score.
  8. Artifact saving         - model.pth, tokenizer.pkl, label_encoder.pkl

Run with:
    python train.py
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ---------------------------------------------------------------------------
# Path setup (relative paths only -> works on local machine, GitHub & Streamlit Cloud)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)  # allow `from src...` imports when run as a script

from src.data_preprocessing import (   # noqa: E402
    Vocabulary,
    load_dataset,
    clean_dataframe,
    prepare_datasets,
    SMSDataset,
)
from src.model import LSTMClassifier            # noqa: E402
from src.utils import set_seed, get_device, save_pickle, ensure_dir, log  # noqa: E402

DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
DATASET_CSV = os.path.join(DATA_DIR, "dataset.csv")

ensure_dir(DATA_DIR)
ensure_dir(ARTIFACTS_DIR)


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
CONFIG = {
    "max_vocab_size": 5000,
    "max_len": 30,
    "embedding_dim": 100,
    "hidden_dim": 128,
    "num_layers": 2,
    "dropout": 0.3,
    "bidirectional": True,
    "batch_size": 32,
    "epochs": 8,
    "learning_rate": 1e-3,
    "test_size": 0.2,
    "random_state": 42,
}


# ---------------------------------------------------------------------------
# Step 1: Dataset acquisition
# ---------------------------------------------------------------------------
def download_kaggle_dataset() -> bool:
    """
    Attempt to automatically download the Kaggle "SMS Spam Collection Dataset"
    (uciml/sms-spam-collection-dataset) into the data/ directory.

    Returns True if the dataset was successfully downloaded & saved as
    data/dataset.csv, False otherwise (caller should fall back to the
    bundled CSV file).

    Notes
    -----
    This requires a valid Kaggle API token (kaggle.json) to be configured
    on the machine, and an active internet connection. Both `kagglehub`
    and `kaggle` CLI approaches are attempted.
    """
    # --- Attempt 1: kagglehub -------------------------------------------------
    try:
        import kagglehub  # type: ignore

        log("Attempting dataset download via kagglehub ...")
        path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")

        for fname in os.listdir(path):
            if fname.lower().endswith(".csv"):
                src_csv = os.path.join(path, fname)
                df = pd.read_csv(src_csv, encoding="latin-1")
                df = df.rename(columns={"v1": "label", "v2": "message"})
                df = df[["label", "message"]]
                df.to_csv(DATASET_CSV, index=False)
                log(f"Downloaded dataset via kagglehub -> {DATASET_CSV}")
                return True
    except Exception as exc:
        log(f"kagglehub download unavailable ({exc}). Trying kaggle CLI ...")

    # --- Attempt 2: kaggle CLI --------------------------------------------------
    try:
        import subprocess

        result = subprocess.run(
            [
                "kaggle", "datasets", "download",
                "-d", "uciml/sms-spam-collection-dataset",
                "-p", DATA_DIR, "--unzip",
            ],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode == 0:
            for fname in os.listdir(DATA_DIR):
                if fname.lower().endswith(".csv") and fname != "dataset.csv":
                    src_csv = os.path.join(DATA_DIR, fname)
                    df = pd.read_csv(src_csv, encoding="latin-1")
                    df = df.rename(columns={"v1": "label", "v2": "message"})
                    df = df[["label", "message"]]
                    df.to_csv(DATASET_CSV, index=False)
                    log(f"Downloaded dataset via kaggle CLI -> {DATASET_CSV}")
                    return True
        else:
            log(f"kaggle CLI failed: {result.stderr.strip()}")
    except Exception as exc:
        log(f"kaggle CLI unavailable ({exc}).")

    return False


def get_dataset_path() -> str:
    """
    Ensure a usable dataset CSV exists at DATASET_CSV.

    Priority:
      1. If data/dataset.csv already exists -> use it.
      2. Else try to download from Kaggle.
      3. Else raise an error (the project ships with a bundled CSV, so this
         should normally never happen).
    """
    if os.path.exists(DATASET_CSV):
        log(f"Using existing dataset at '{DATASET_CSV}'.")
        return DATASET_CSV

    log("No local dataset found. Attempting automatic Kaggle download ...")
    if download_kaggle_dataset():
        return DATASET_CSV

    raise FileNotFoundError(
        "Could not find or download the dataset. Please place a CSV file "
        f"with columns ['label','message'] (or ['v1','v2']) at '{DATASET_CSV}'."
    )


# ---------------------------------------------------------------------------
# Step 3: EDA
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> dict:
    """Compute basic EDA statistics and save plots to artifacts/. Returns a
    dictionary of summary stats that can also be displayed in the Streamlit app."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = {}
    stats["total_messages"] = len(df)
    stats["class_counts"] = df["label"].value_counts().to_dict()
    stats["class_pct"] = (df["label"].value_counts(normalize=True) * 100).round(2).to_dict()

    df["msg_length"] = df["message"].astype(str).apply(len)
    stats["avg_length_ham"] = round(df.loc[df["label"] == "ham", "msg_length"].mean(), 2)
    stats["avg_length_spam"] = round(df.loc[df["label"] == "spam", "msg_length"].mean(), 2)

    # Plot 1: class distribution
    try:
        fig, ax = plt.subplots(figsize=(5, 4))
        df["label"].value_counts().plot(kind="bar", color=["#4CAF50", "#F44336"], ax=ax)
        ax.set_title("Class Distribution (Ham vs Spam)")
        ax.set_xlabel("Label")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(os.path.join(ARTIFACTS_DIR, "class_distribution.png"), dpi=120)
        plt.close(fig)
    except Exception as exc:
        log(f"Could not save class distribution plot: {exc}")

    # Plot 2: message length distribution
    try:
        fig, ax = plt.subplots(figsize=(5, 4))
        df[df["label"] == "ham"]["msg_length"].plot(
            kind="hist", bins=30, alpha=0.6, label="ham", ax=ax, color="#4CAF50"
        )
        df[df["label"] == "spam"]["msg_length"].plot(
            kind="hist", bins=30, alpha=0.6, label="spam", ax=ax, color="#F44336"
        )
        ax.set_title("Message Length Distribution")
        ax.set_xlabel("Message length (characters)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(ARTIFACTS_DIR, "length_distribution.png"), dpi=120)
        plt.close(fig)
    except Exception as exc:
        log(f"Could not save length distribution plot: {exc}")

    return stats


# ---------------------------------------------------------------------------
# Step 6/7: Training & evaluation loops
# ---------------------------------------------------------------------------
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for sequences, labels in dataloader:
        sequences, labels = sequences.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(sequences)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * sequences.size(0)
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += sequences.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss, total_samples = 0.0, 0
    all_preds, all_labels = [], []

    for sequences, labels in dataloader:
        sequences, labels = sequences.to(device), labels.to(device)
        logits = model(sequences)
        loss = criterion(logits, labels)

        total_loss += loss.item() * sequences.size(0)
        total_samples += sequences.size(0)

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    metrics = {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "classification_report": classification_report(
            all_labels, all_preds, target_names=["ham", "spam"], zero_division=0
        ),
    }
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(epochs: int = None):
    if epochs is not None:
        CONFIG["epochs"] = epochs

    set_seed(CONFIG["random_state"])
    device = get_device()
    log(f"Using device: {device}")

    # 1. Load dataset --------------------------------------------------------
    csv_path = get_dataset_path()
    df_raw = load_dataset(csv_path)
    log(f"Loaded {len(df_raw)} rows from dataset.")

    # 2. Clean -----------------------------------------------------------------
    df = clean_dataframe(df_raw)
    log(f"After cleaning, {len(df)} rows remain.")

    # 3. EDA --------------------------------------------------------------------
    stats = run_eda(df_raw.copy())
    log(f"Class distribution: {stats['class_counts']}")
    log(f"Avg length (ham): {stats['avg_length_ham']} | Avg length (spam): {stats['avg_length_spam']}")
    save_pickle(stats, os.path.join(ARTIFACTS_DIR, "eda_stats.pkl"))

    # 4. Label encoding -----------------------------------------------------------
    label_encoder = LabelEncoder()
    label_encoder.fit(["ham", "spam"])  # ensure consistent ordering: ham=0, spam=1
    label2idx = {cls: idx for idx, cls in enumerate(label_encoder.classes_)}
    log(f"Label mapping: {label2idx}")

    # 5. Train / test split -------------------------------------------------------
    train_df, test_df = train_test_split(
        df,
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"],
        stratify=df["label"],
    )
    log(f"Train size: {len(train_df)} | Test size: {len(test_df)}")

    # 6. Build vocabulary (tokenizer) on TRAIN data only ----------------------------
    vocab = Vocabulary(max_vocab_size=CONFIG["max_vocab_size"], max_len=CONFIG["max_len"])
    vocab.build(train_df["clean_message"].tolist())
    log(f"Vocabulary size: {len(vocab)}")

    # 7. Encode datasets ------------------------------------------------------------
    train_seqs, train_labels = prepare_datasets(train_df, vocab, label2idx)
    test_seqs, test_labels = prepare_datasets(test_df, vocab, label2idx)

    train_dataset = SMSDataset(train_seqs, train_labels)
    test_dataset = SMSDataset(test_seqs, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=CONFIG["batch_size"], shuffle=False)

    # 8. Build model -------------------------------------------------------------------
    model = LSTMClassifier(
        vocab_size=len(vocab),
        embedding_dim=CONFIG["embedding_dim"],
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"],
        num_classes=2,
        dropout=CONFIG["dropout"],
        bidirectional=CONFIG["bidirectional"],
        pad_idx=vocab.word2idx["<pad>"],
    ).to(device)

    # Handle class imbalance with weighted loss
    class_counts = np.bincount(train_labels, minlength=2)
    class_weights = torch.tensor(
        [len(train_labels) / (2 * c) if c > 0 else 1.0 for c in class_counts],
        dtype=torch.float32,
    ).to(device)
    log(f"Class counts (train): {class_counts.tolist()} | Class weights: {class_weights.tolist()}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])

    # 9. Training loop -----------------------------------------------------------------
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_f1 = -1.0
    best_state = None

    log("Starting training ...")
    for epoch in range(1, CONFIG["epochs"] + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, test_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        elapsed = time.time() - start
        log(
            f"Epoch {epoch:02d}/{CONFIG['epochs']} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['f1']:.4f} | {elapsed:.1f}s"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best model weights
    if best_state is not None:
        model.load_state_dict(best_state)

    # 10. Final evaluation ---------------------------------------------------------------
    final_metrics = evaluate(model, test_loader, criterion, device)
    log("=" * 60)
    log("FINAL EVALUATION METRICS")
    log(f"Accuracy : {final_metrics['accuracy']:.4f}")
    log(f"Precision: {final_metrics['precision']:.4f}")
    log(f"Recall   : {final_metrics['recall']:.4f}")
    log(f"F1-score : {final_metrics['f1']:.4f}")
    log("Confusion Matrix:")
    log(str(final_metrics["confusion_matrix"]))
    log("Classification Report:")
    log("\n" + final_metrics["classification_report"])
    log("=" * 60)

    # 11. Save artifacts ------------------------------------------------------------------
    model_path = os.path.join(ARTIFACTS_DIR, "model.pth")
    tokenizer_path = os.path.join(ARTIFACTS_DIR, "tokenizer.pkl")
    label_encoder_path = os.path.join(ARTIFACTS_DIR, "label_encoder.pkl")
    metrics_path = os.path.join(ARTIFACTS_DIR, "metrics.pkl")
    history_path = os.path.join(ARTIFACTS_DIR, "history.pkl")
    config_path = os.path.join(ARTIFACTS_DIR, "config.pkl")

    torch.save(model.state_dict(), model_path)
    save_pickle(vocab, tokenizer_path)
    save_pickle(label_encoder, label_encoder_path)
    save_pickle(
        {
            "accuracy": final_metrics["accuracy"],
            "precision": final_metrics["precision"],
            "recall": final_metrics["recall"],
            "f1": final_metrics["f1"],
            "confusion_matrix": final_metrics["confusion_matrix"],
            "classification_report": final_metrics["classification_report"],
        },
        metrics_path,
    )
    save_pickle(history, history_path)
    save_pickle(
        {
            "vocab_size": len(vocab),
            "embedding_dim": CONFIG["embedding_dim"],
            "hidden_dim": CONFIG["hidden_dim"],
            "num_layers": CONFIG["num_layers"],
            "dropout": CONFIG["dropout"],
            "bidirectional": CONFIG["bidirectional"],
            "max_len": CONFIG["max_len"],
            "pad_idx": vocab.word2idx["<pad>"],
            "num_classes": 2,
        },
        config_path,
    )

    log(f"Saved model weights      -> {model_path}")
    log(f"Saved tokenizer (vocab)  -> {tokenizer_path}")
    log(f"Saved label encoder      -> {label_encoder_path}")
    log(f"Saved metrics            -> {metrics_path}")
    log(f"Saved training history   -> {history_path}")
    log(f"Saved model config       -> {config_path}")
    log("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the LSTM SMS Spam Classifier")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    args = parser.parse_args()
    main(epochs=args.epochs)
