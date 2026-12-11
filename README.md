# 📚 FAQ-Bot

[![Tests and evaluation](https://github.com/the-y9/FAQ-Bot/actions/workflows/ci.yml/badge.svg)](https://github.com/the-y9/FAQ-Bot/actions/workflows/ci.yml)

FAQ-Bot is a lightweight, semantic search-based chatbot designed to answer frequently asked questions using sentence embeddings. It uses [Sentence-Transformers](https://www.sbert.net/) to find the most relevant answer from a set of predefined FAQs.

**[Live demo](https://the-y9.github.io/FAQ-Bot/)** — runs entirely in your browser with
[Transformers.js](https://huggingface.co/docs/transformers.js): no backend, no cold start. The model (~23 MB, 8-bit
quantized) downloads once and is cached by the browser.

---

## 🚀 Features

* ✅ Semantic similarity matching via `all-MiniLM-L6-v2` transformer
* ✅ Client-side web demo: the same model runs in the browser (Transformers.js), hosted free on GitHub Pages
* ✅ Python CLI and FastAPI REST API for self-hosting
* ✅ Efficient embedding caching using `pickle`
* ✅ Simple CLI-based interaction
* ✅ Easily customizable with your own FAQ data
* ✅ Embedding similarity visualization with optional plotting (cosine similarity)

---

## 🧱 Structure

```bash
FAQ-Bot/
├── main.py                 # CLI entry point
├── fastapi_wrapper.py      # REST API: /ask, /projections, /visualization
├── frontend/               # Web demo, deployed to GitHub Pages
│   ├── index.html          # UI + cosine visualization
│   ├── bot.js              # In-browser matching (Transformers.js) and THRESHOLD
│   └── faq_data.json       # FAQ data for the browser (kept equal to v1/faq_data.py by a test)
├── package.json            # Transformers.js, for the browser evaluation
├── v1/
│   └── faq_data.py         # FAQ dataset (structured Q&A)
├── v2/
│   ├── faq_data.py         # Embedding creation + caching
│   ├── faq_bot.py          # Matching logic and similarity THRESHOLD
│   ├── viz_utils.py        # Visualization for embeddings (optional)
│   └── main.py
├── eval/
│   ├── eval_set.jsonl      # 39 paraphrased + 8 out-of-scope test questions
│   ├── evaluate.py         # Accuracy, fallback rate, threshold sweep (Python bot)
│   └── evaluate_browser.mjs# Same evaluation for the in-browser bot (Node)
├── tests/                  # Behavioural, API and data-sync tests (pytest)
├── embeddings_cache/
│   └── faq_embeddings.pkl  # Cached embeddings
├── requirements.txt        # Runtime dependencies
└── requirements-dev.txt    # Test dependencies
```

---

## 📦 Installation

1. **Clone the repository**:

```bash
git clone https://github.com/the-y9/FAQ-Bot.git
cd FAQ-Bot
```

2. **(Optional) Create a virtual environment**:

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

**Web demo:** open the [live demo](https://the-y9.github.io/FAQ-Bot/). To run it locally, serve the folder
(the page loads `bot.js` as a module, so opening the file directly won't work):

```bash
python -m http.server -d frontend 8000   # then open http://localhost:8000
```

**CLI:** start the chatbot via CLI:

```bash
python main.py
```

Type a question into the terminal. The bot will return the best-matching answer using semantic similarity. Type `exit` or `quit` to end the session.

Or run the API:

```bash
uvicorn fastapi_wrapper:app --reload
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "I forgot my password"}'
```

---

## 🧠 How It Works

1. **Data loading & embedding**:

   * The bot loads FAQ entries from `v1/faq_data.py`
   * Questions are encoded using a SentenceTransformer model
   * Embeddings are cached for performance (`./embeddings_cache/faq_embeddings.pkl`)

2. **Question Matching**:

   * When the user asks a question, it's converted into an embedding
   * The bot computes cosine similarity between the user’s embedding and all cached FAQ embeddings
   * The most similar question is returned if its similarity clears `THRESHOLD` (0.3, in `v2/faq_bot.py`); otherwise the bot falls back

3. **In the browser** (`frontend/bot.js`): the same steps run client-side. Transformers.js loads
   `Xenova/all-MiniLM-L6-v2` (an ONNX export of the same model), embeds the FAQs once when the page opens, then
   matches each question with mean-pooled, normalized embeddings, so cosine similarity is a dot product.

4. **(Optional) Embedding Visualization**:

   * If `viz_utils.py` is configured, the bot can plot the user query and matched question embeddings

---

## 📏 Evaluation

How do we know the matching works? `eval/eval_set.jsonl` holds **39 hand-written paraphrases** of the FAQ questions
(e.g. "I can't log in to my account" → *How do I reset my password?*) and **8 out-of-scope questions**
(e.g. "What is the capital of France?") that the bot should refuse.

```bash
python -m eval.evaluate                 # report at the current threshold + a threshold sweep
python -m eval.evaluate --min-accuracy 0.8   # fail if overall accuracy drops below 80%
```

It reports top-1 accuracy, how many in-scope questions are answered correctly, how many out-of-scope questions
are refused, overall accuracy for thresholds 0.2–0.7, and every error. The same evaluation runs in GitHub Actions on
each push; the results appear in the run's summary.

The browser bot uses an 8-bit quantized model, so its scores can differ slightly. `eval/evaluate_browser.mjs` runs
the same evaluation against `frontend/bot.js` with exactly the model visitors download, and also runs in CI:

```bash
npm install
node eval/evaluate_browser.mjs --min-accuracy 0.7
```

### Results

Model `all-MiniLM-L6-v2`, threshold 0.3, CPU (GitHub Actions run):

| Metric | Value |
|---|---|
| Top-1 accuracy (in-scope) | **97.4%** (38/39) |
| Out-of-scope correctly refused | 75.0% (6/8) |
| Overall accuracy | **93.6%** |
| Mean encode latency per question | 1.4 ms |

Threshold sweep:

| Threshold | In-scope answered correctly | Out-of-scope refused | Overall |
|---|---|---|---|
| 0.2 | 97.4% | 12.5% | 83.0% |
| **0.3** | **97.4%** | **75.0%** | **93.6%** |
| 0.4 | 92.3% | 100.0% | 93.6% |
| 0.5 | 59.0% | 100.0% | 66.0% |
| 0.6 | 23.1% | 100.0% | 36.2% |
| 0.7 | 17.9% | 100.0% | 31.9% |

0.3 and 0.4 tie on overall accuracy. 0.3 is kept because it answers more real questions;
0.4 never answers off-topic questions but misses two more paraphrases. Above 0.5 the bot refuses
most valid questions.

**Errors at 0.3** — all three are near-misses with scores of 0.35–0.37, just above the threshold:

| Question | Expected | Got | Score |
|---|---|---|---|
| Where is my package? | Can I track my order? | Where are you located? | 0.35 |
| What's the weather like today? | (refuse) | What are your working hours? | 0.36 |
| Translate 'hello' into Spanish | (refuse) | Hi | 0.37 |

## 🧪 Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

The tests check that every FAQ answers itself, that a paraphrase reaches the intended FAQ, the fallback path,
the `/ask` API (including input validation), and that the browser's `faq_data.json` matches `v1/faq_data.py`.

## 🛠️ Customize FAQ Data

You can edit or add Q\&A entries in `v1/faq_data.py`, then copy the same entries to `frontend/faq_data.json` for
the web demo (a test fails if the two differ). Each entry is structured like:

```python
faq_data = [
    {
        "q": "How do I reset my password?",
        "a": "Click on 'Forgot Password' at login and follow the instructions."
    },
    ...
]
```

After editing, embeddings will automatically regenerate on next run, as it uses hashing.

---

## 📊 Requirements

* Python 3.9+ (CLI, API, tests); Node 18+ only for the browser evaluation
* See `requirements.txt` (sentence-transformers, FastAPI, matplotlib, …) and `requirements-dev.txt` (pytest, httpx)

---

## 🤝 Contributing

Feel free to fork the repo and submit a pull request!