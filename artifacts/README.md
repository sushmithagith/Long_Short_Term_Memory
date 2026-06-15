# artifacts/

This directory is populated automatically by running:

```bash
python train.py
```

After training completes, this folder will contain:

| File | Description |
|---|---|
| `model.pth` | Trained PyTorch LSTM model weights (`state_dict`) |
| `tokenizer.pkl` | Word-level vocabulary used to encode SMS messages |
| `label_encoder.pkl` | scikit-learn `LabelEncoder` mapping `ham`/`spam` to integers |
| `config.pkl` | Model architecture configuration (used to rebuild the model for inference) |
| `metrics.pkl` | Evaluation metrics: Accuracy, Precision, Recall, F1, confusion matrix |
| `history.pkl` | Per-epoch training/validation loss & accuracy history |
| `eda_stats.pkl` | Dataset statistics displayed in the Streamlit "Data & EDA" page |
| `class_distribution.png` | Bar chart of ham vs spam message counts |
| `length_distribution.png` | Histogram of message lengths by class |

If these files are missing, `app.py` and `predict.py` will display a
friendly message asking you to run `python train.py` first — they will
**not** crash.

> 💡 For deployment (e.g. Streamlit Cloud), it's recommended to train the
> model locally first and commit the generated files in this folder so the
> deployed app can make predictions immediately without retraining.
