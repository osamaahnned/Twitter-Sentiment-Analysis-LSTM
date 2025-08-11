# Twitter Sentiment Analysis — LSTM ☹️😐😊

A lightweight Streamlit app for classifying tweet sentiment using an LSTM model. It reproduces the exact training-time preprocessing so predictions are consistent and reliable.

- Lowercasing, URL and non‑ASCII removal
- Punctuation and number removal
- Contractions replacement
- Stopword removal + Porter stemming
- Tokenization via saved `tokenizer2.pkl`
- Padding to max length = 100

## 📦 Project Structure

```
.
├─ app/
│  └─ app.py                   # Streamlit app
├─ data/
│  └─ sample_twitter_data.csv  # Sample data for quick testing
├─ models/
│  ├─ model_tf_saved.keras     # Converted model (default)
│  ├─ model.h5                 # Legacy (kept as backup)
│  └─ tokenizer2.pkl           # Saved tokenizer (fit on training data)
├─ notebooks/
│  └─ twitter-sentiment-analysis-lstm.ipynb
├─ requirements.txt
└─ README.md
```

## ⚙️ Setup

Use a virtual environment and install the dependencies.

Windows PowerShell (recommended):

```powershell
# From the project root
python -m venv .annvenv
.\.annvenv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS/Linux (bash/zsh):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Notes:

- TensorFlow 2.15.1 + NumPy 1.26.4 are pinned for Windows CPU compatibility.
- If activation is blocked on Windows, run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try again.

## ▶️ Run the App

```bash
streamlit run app/app.py
```

Then open the URL shown in the terminal (e.g., http://localhost:8501).

## 🧪 Usage

- Single Text tab: paste a tweet and click “Analyze Sentiment” to see the predicted label and class probabilities.
- Batch (CSV) tab: upload a CSV with a `Text` column to get predictions per row and download results.
- You can try the included sample dataset: `data/sample_twitter_data.csv`.

CSV example:

```csv
Text
I love this product, great value!
This is terrible and I want a refund.
It was okay, nothing special.
```

## 🧠 Model & Tokenizer

- Default model: `models/model_tf_saved.keras` (converted from H5 for modern compatibility).
- Tokenizer: `models/tokenizer2.pkl` (fit on training tweets, top 10,000 words).
- Class mapping: `prediction_idx` → 0 = Negative, 1 = Positive, 2 = Neutral.
- `prediction_label` is the human‑readable label; `prob_*` columns show per‑class probabilities.

Switching models:

- Keep both `model_tf_saved.keras` (preferred) and `model.h5` (legacy) as needed.
- To use `model.h5`, change `MODEL_PATH` in `app/app.py` to point to the H5 file (not recommended unless necessary).

## 🛠️ Troubleshooting

- TensorFlow/NumPy errors on Windows:
  - Use the pinned versions in `requirements.txt` (TensorFlow 2.15.1, NumPy 1.26.4).
- Legacy H5 load issues:
  - This repo includes a converted `model_tf_saved.keras`. If you only have `model.h5`, convert once in this environment:
    ```powershell
    python - << 'PY'
    import tensorflow as tf
    m = tf.keras.models.load_model('models/model.h5', compile=False)
    m.save('models/model_tf_saved.keras')
    PY
    ```
- NLTK stopwords:
  - The app auto‑downloads them on first run. If blocked, run:
    ```bash
    python -c "import nltk; nltk.download('stopwords')"
    ```
- Streamlit not using venv:
  - Run via the venv’s Python: `python -m streamlit run app/app.py`

## 📤 Preparing for GitHub

- A `.gitignore` is included (ignores venvs, caches, etc.).
- Large model files can be excluded by uncommenting the lines under “Models” in `.gitignore` if you don’t want to push them.
- Recommended commit structure:
  - `app/`, `notebooks/`, code and configs always in Git.
  - `models/` either kept locally, tracked with Git LFS, or re‑downloadable/reproducible.

---

Questions or improvements? Feel free to open an issue or PR. 🚀

## 📇 Contact

- LinkedIn: [in/osamaahnned](https://www.linkedin.com/in/osamaahnned/)
- GitHub: [github.com/osamaahnned](https://github.com/osamaahnned)
- Email: [osamaahnned@gmail.com](mailto:osamaahnned@gmail.com)
