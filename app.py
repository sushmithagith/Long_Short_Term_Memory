"""
app.py
-------
Streamlit dashboard for the LSTM SMS Spam Classifier.

Pages:
  - Home              : project overview & quick stats
  - Data & EDA        : dataset preview, class distribution, message length plots
  - Model Performance : evaluation metrics (Accuracy, Precision, Recall, F1, Confusion Matrix)
  - Predict           : interactive spam/ham classifier
  - About             : project & tech stack information

All file paths are resolved relative to this file using BASE_DIR so the
app runs correctly on a local machine, GitHub, and Streamlit Cloud.
"""

import os
import sys
import base64

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.utils import load_pickle  # noqa: E402
from predict import SpamPredictor  # noqa: E402

ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DATA_DIR = os.path.join(BASE_DIR, "data")

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.pth")
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "metrics.pkl")
EDA_STATS_PATH = os.path.join(ARTIFACTS_DIR, "eda_stats.pkl")
HISTORY_PATH = os.path.join(ARTIFACTS_DIR, "history.pkl")
CLASS_DIST_PLOT = os.path.join(ARTIFACTS_DIR, "class_distribution.png")
LENGTH_DIST_PLOT = os.path.join(ARTIFACTS_DIR, "length_distribution.png")
DATASET_CSV = os.path.join(DATA_DIR, "dataset.csv")
LOGO_PATH = os.path.join(ASSETS_DIR, "logo.png")
BACKGROUND_PATH = os.path.join(ASSETS_DIR, "background.png")


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SMS Spam Classifier | LSTM",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helper: load image as base64 (for CSS background)
# ---------------------------------------------------------------------------
def get_base64(path: str):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return None


bg_base64 = get_base64(BACKGROUND_PATH)


# ---------------------------------------------------------------------------
# Custom CSS - gradient background, cards, metrics, sidebar, footer
# ---------------------------------------------------------------------------
bg_css = (
    f"background-image: linear-gradient(135deg, rgba(102,126,234,0.92) 0%, "
    f"rgba(118,75,162,0.92) 100%), url('data:image/png;base64,{bg_base64}');"
    if bg_base64
    else "background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);"
)

CUSTOM_CSS = f"""
<style>
/* ---------- App background ---------- */
.stApp {{
    {bg_css}
    background-size: cover;
    background-attachment: fixed;
}}

/* ---------- Main content container ---------- */
.main .block-container {{
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}}

/* ---------- Headings ---------- */
h1, h2, h3 {{
    color: #ffffff !important;
    font-family: 'Segoe UI', sans-serif;
    text-shadow: 1px 1px 4px rgba(0,0,0,0.25);
}}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #1f1c2c 0%, #928dab 100%);
}}
section[data-testid="stSidebar"] * {{
    color: #ffffff !important;
}}

/* ---------- Generic card ---------- */
.glass-card {{
    background: rgba(255, 255, 255, 0.92);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 8px 32px rgba(31, 38, 135, 0.25);
    backdrop-filter: blur(6px);
    border: 1px solid rgba(255, 255, 255, 0.3);
    color: #1f1c2c;
}}
.glass-card h3, .glass-card h4 {{
    color: #1f1c2c !important;
    text-shadow: none;
}}

/* ---------- Metric cards ---------- */
div[data-testid="stMetric"] {{
    background: rgba(255, 255, 255, 0.92);
    border-radius: 14px;
    padding: 1rem;
    box-shadow: 0 6px 20px rgba(31, 38, 135, 0.2);
    border: 1px solid rgba(255,255,255,0.35);
}}
div[data-testid="stMetricLabel"] {{
    color: #555 !important;
}}
div[data-testid="stMetricValue"] {{
    color: #1f1c2c !important;
}}

/* ---------- Result banners ---------- */
.spam-banner {{
    background: linear-gradient(135deg, #ff5f6d 0%, #ffc371 100%);
    color: #fff;
    padding: 1.2rem;
    border-radius: 14px;
    text-align: center;
    font-size: 1.4rem;
    font-weight: 700;
    box-shadow: 0 6px 20px rgba(255, 95, 109, 0.4);
}}
.ham-banner {{
    background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
    color: #003c2c;
    padding: 1.2rem;
    border-radius: 14px;
    text-align: center;
    font-size: 1.4rem;
    font-weight: 700;
    box-shadow: 0 6px 20px rgba(67, 233, 123, 0.4);
}}

/* ---------- Buttons ---------- */
.stButton>button {{
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.4rem;
    font-weight: 600;
    transition: transform 0.15s ease-in-out;
}}
.stButton>button:hover {{
    transform: scale(1.03);
    box-shadow: 0 4px 14px rgba(0,0,0,0.25);
}}

/* ---------- Footer ---------- */
.footer {{
    text-align: center;
    padding: 1.2rem 0 0.5rem 0;
    color: rgba(255,255,255,0.85);
    font-size: 0.9rem;
}}
.footer a {{
    color: #ffe8a1;
    text-decoration: none;
}}

/* ---------- Text area ---------- */
textarea {{
    border-radius: 10px !important;
}}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_predictor():
    return SpamPredictor()


@st.cache_data(show_spinner=False)
def load_metrics():
    try:
        return load_pickle(METRICS_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_eda_stats():
    try:
        return load_pickle(EDA_STATS_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_history():
    try:
        return load_pickle(HISTORY_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_dataset_preview(n_rows: int = 10):
    try:
        if os.path.exists(DATASET_CSV):
            return pd.read_csv(DATASET_CSV, encoding="latin-1").head(n_rows)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=110)
    st.markdown("## 📩 SMS Spam Classifier")
    st.markdown("LSTM-based text classification powered by **PyTorch**")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🏠 Home", "📊 Data & EDA", "🧠 Model Performance", "🔮 Predict", "ℹ️ About"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### ⚙️ Status")
    if os.path.exists(MODEL_PATH):
        st.success("Model artifacts found ✅")
    else:
        st.warning("Model not trained yet ⚠️")
        st.caption("Run `python train.py` to train the model and generate artifacts.")


# ---------------------------------------------------------------------------
# Page: HOME
# ---------------------------------------------------------------------------
if page == "🏠 Home":
    st.markdown("# 📩 SMS Spam Classifier Dashboard")
    st.markdown(
        "### Detect spam messages in real time using a Deep Learning "
        "**LSTM (Long Short-Term Memory)** model built with PyTorch."
    )

    col1, col2, col3 = st.columns(3)
    metrics = load_metrics()

    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 🧠 Model")
        st.write("Bidirectional LSTM text classifier trained on SMS messages.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 📚 Dataset")
        st.write("SMS Spam Collection Dataset (Kaggle) — ham vs. spam messages.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### ⚡ Framework")
        st.write("PyTorch for modeling, scikit-learn for metrics & preprocessing.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### 📈 Quick Metrics")
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{metrics['precision']*100:.2f}%")
        m3.metric("Recall", f"{metrics['recall']*100:.2f}%")
        m4.metric("F1 Score", f"{metrics['f1']*100:.2f}%")
    else:
        st.info(
            "📌 No trained model found yet. Run `python train.py` from the project "
            "root to train the LSTM model and populate these metrics."
        )

    st.markdown("### 🚀 How it works")
    st.markdown(
        """
        <div class="glass-card">
        1. <b>Data Cleaning</b> — lowercase, remove punctuation/URLs/numbers.<br>
        2. <b>Tokenization</b> — build a word-level vocabulary (tokenizer).<br>
        3. <b>Modeling</b> — Bidirectional LSTM with embedding & dropout layers.<br>
        4. <b>Evaluation</b> — Accuracy, Precision, Recall, F1-score via scikit-learn.<br>
        5. <b>Prediction</b> — classify any new SMS message as <b>Spam</b> or <b>Ham</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page: DATA & EDA
# ---------------------------------------------------------------------------
elif page == "📊 Data & EDA":
    st.markdown("# 📊 Data & Exploratory Data Analysis")

    df_preview = load_dataset_preview()
    if df_preview is not None:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### 🔍 Dataset Preview")
        st.dataframe(df_preview, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("Dataset file not found at `data/dataset.csv`.")

    eda_stats = load_eda_stats()
    if eda_stats:
        st.markdown("#### 📈 Dataset Statistics")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Messages", eda_stats.get("total_messages", "N/A"))
        class_counts = eda_stats.get("class_counts", {})
        c2.metric("Ham Messages", class_counts.get("ham", "N/A"))
        c3.metric("Spam Messages", class_counts.get("spam", "N/A"))

        c4, c5 = st.columns(2)
        c4.metric("Avg. Length (Ham)", f"{eda_stats.get('avg_length_ham', 'N/A')} chars")
        c5.metric("Avg. Length (Spam)", f"{eda_stats.get('avg_length_spam', 'N/A')} chars")
    else:
        st.info("EDA statistics not available yet. Run `python train.py` to generate them.")

    st.markdown("#### 📊 Visualizations")
    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists(CLASS_DIST_PLOT):
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.image(CLASS_DIST_PLOT, caption="Class Distribution (Ham vs Spam)", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("Class distribution plot not available yet.")

    with col2:
        if os.path.exists(LENGTH_DIST_PLOT):
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.image(LENGTH_DIST_PLOT, caption="Message Length Distribution", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("Message length distribution plot not available yet.")


# ---------------------------------------------------------------------------
# Page: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "🧠 Model Performance":
    st.markdown("# 🧠 Model Performance")

    metrics = load_metrics()
    history = load_history()

    if metrics is None:
        st.warning(
            "⚠️ No evaluation metrics found. Please run `python train.py` "
            "from the project root to train the model first."
        )
    else:
        st.markdown("#### 📌 Evaluation Metrics on Test Set")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
        m2.metric("Precision", f"{metrics['precision']*100:.2f}%")
        m3.metric("Recall", f"{metrics['recall']*100:.2f}%")
        m4.metric("F1 Score", f"{metrics['f1']*100:.2f}%")

        st.markdown("#### 🧮 Confusion Matrix")
        cm = metrics.get("confusion_matrix")
        if cm:
            cm_df = pd.DataFrame(cm, index=["Actual: Ham", "Actual: Spam"], columns=["Pred: Ham", "Pred: Spam"])
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.dataframe(cm_df.style.background_gradient(cmap="Purples"), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("#### 📋 Classification Report")
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.code(metrics.get("classification_report", "N/A"))
        st.markdown("</div>", unsafe_allow_html=True)

        if history:
            st.markdown("#### 📉 Training History")
            hist_df = pd.DataFrame(history)
            hist_df.index = [f"Epoch {i+1}" for i in range(len(hist_df))]
            col1, col2 = st.columns(2)
            with col1:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown("**Loss**")
                st.line_chart(hist_df[["train_loss", "val_loss"]])
                st.markdown("</div>", unsafe_allow_html=True)
            with col2:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown("**Accuracy**")
                st.line_chart(hist_df[["train_acc", "val_acc"]])
                st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page: PREDICT
# ---------------------------------------------------------------------------
elif page == "🔮 Predict":
    st.markdown("# 🔮 Spam Detector")
    st.markdown("Enter an SMS message below and let the LSTM model decide whether it's **Spam** or **Ham**.")

    predictor = load_predictor()

    if not predictor.is_ready:
        st.error(
            f"🚫 The model is not ready: {predictor.error_message}\n\n"
            "Please run `python train.py` from the project root to train the model "
            "and generate the required artifacts in the `artifacts/` folder."
        )
    else:
        examples = {
            "-- Select an example --": "",
            "Spam example": "Congratulations! You've won a FREE iPhone, call 08001234567 now to claim your prize!",
            "Ham example": "Hey, are we still meeting for lunch today around 1 pm?",
        }
        choice = st.selectbox("Try an example message (optional):", list(examples.keys()))

        default_text = examples[choice] if choice != "-- Select an example --" else ""
        user_input = st.text_area(
            "✉️ SMS Message",
            value=default_text,
            height=140,
            placeholder="Type or paste an SMS message here...",
        )

        if st.button("🔍 Classify Message"):
            try:
                result = predictor.predict(user_input)
                label = result["label"]
                confidence = result["confidence"]
                probs = result["probabilities"]

                if label == "spam":
                    st.markdown(
                        f'<div class="spam-banner">🚨 SPAM detected! (confidence: {confidence*100:.2f}%)</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="ham-banner">✅ This looks like a normal message (HAM) '
                        f'(confidence: {confidence*100:.2f}%)</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("#### 📊 Prediction Probabilities")
                prob_df = pd.DataFrame(
                    {"Class": list(probs.keys()), "Probability": list(probs.values())}
                ).set_index("Class")
                st.bar_chart(prob_df)

            except ValueError as ve:
                st.warning(f"⚠️ {ve}")
            except Exception as exc:
                st.error(f"❌ An unexpected error occurred: {exc}")


# ---------------------------------------------------------------------------
# Page: ABOUT
# ---------------------------------------------------------------------------
elif page == "ℹ️ About":
    st.markdown("# ℹ️ About this Project")

    st.markdown(
        """
        <div class="glass-card">
        <h4>📩 LSTM SMS Spam Classifier</h4>
        <p>
        This project is an end-to-end Deep Learning application that classifies
        SMS text messages as <b>Spam</b> or <b>Ham (Not Spam)</b> using a
        Bidirectional LSTM neural network built with <b>PyTorch</b>.
        </p>
        <p><b>Dataset:</b> SMS Spam Collection Dataset (Kaggle: uciml/sms-spam-collection-dataset)</p>
        <p><b>Pipeline:</b></p>
        <ul>
            <li>Data cleaning &amp; preprocessing (regex-based text normalization)</li>
            <li>Custom word-level tokenizer / vocabulary</li>
            <li>Bidirectional LSTM classifier (PyTorch)</li>
            <li>Evaluation via scikit-learn (Accuracy, Precision, Recall, F1)</li>
            <li>Interactive Streamlit dashboard for predictions &amp; EDA</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="glass-card">
        <h4>🛠️ Tech Stack</h4>
        <ul>
            <li><b>PyTorch</b> — model definition &amp; training</li>
            <li><b>scikit-learn</b> — train/test split, label encoding, metrics</li>
            <li><b>pandas / numpy</b> — data manipulation</li>
            <li><b>matplotlib</b> — EDA visualizations</li>
            <li><b>Streamlit</b> — interactive web dashboard</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="glass-card">
        <h4>📂 Project Structure</h4>
        <p>See <code>README.md</code> in the project root for the full folder structure,
        setup instructions and deployment guide (local, GitHub, Streamlit Cloud).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Built with ❤️ using <b>PyTorch</b> &amp; <b>Streamlit</b> |
        <a href="https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset" target="_blank">
            Dataset: SMS Spam Collection (Kaggle)
        </a><br>
        © 2026 SMS Spam Classifier Project — For educational purposes
    </div>
    """,
    unsafe_allow_html=True,
)
