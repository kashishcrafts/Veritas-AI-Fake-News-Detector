# Veritas AI

Veritas AI classifies news articles, headlines, and social posts as real or fake. It uses a fine-tuned DistilBERT model under a Streamlit dashboard. The app adds explainability, sentiment, a source credibility estimate, batch CSV analysis, and PDF reports.

I built this as a complete path from raw data to a usable product: load a dataset, train a transformer, wrap it in a UI, and make the output explainable.

## What it does

- Classifies text as Real News or Fake News with a confidence score.
- Shows which words most influenced the decision.
- Estimates a risk level and a trust score from the model probabilities.
- Runs a simple lexicon-based sentiment analysis.
- Accepts a URL and extracts the article text.
- Analyzes a CSV of headlines in one run.
- Exports a one-page PDF report for a single analysis.

## How it works

The core is a sequence classifier. Text is tokenized with the DistilBERT tokenizer, truncated or padded to a fixed length, and passed through the model. The output is a probability over two classes: fake (0) and real (1). Everything else in the app is derived from those two numbers.

1. Paste text, pick an example, or give a URL. URL extraction tries newspaper3k first and falls back to a lightweight HTML scrape.
2. Tokenize with DistilBERT.
3. Run inference to get real and fake probabilities.
4. Attach supporting signals: confidence, risk level, sentiment, source tier, and token-level attribution.

The token-level attribution runs a small backward pass on the embedding layer. It scores how much each token moved the predicted class, then highlights the influential words. The model weights are never updated in this step.

## Project layout

The code used to be one large app file. I split it into a package so each concern has a clear home.

```
app.py                    Streamlit entrypoint: layout, styling, session state
veritas/
  classifier.py           Loads the saved tokenizer and model once
  inference.py            Prediction, sentiment, credibility, risk, trust score
  xai.py                  Token attribution and explanation panels
  articles.py             URL extraction and source guessing
  batch.py                CSV column detection and batch analysis
  reporting.py            Hand-built PDF report generator
  charts.py               Plotly figures
train.py                  Fine-tuning script
predict.py                Command line prediction
```

## Dataset

Training uses the Fake and Real News Dataset from Kaggle. I verified the file contents directly.

- data/Fake.csv: 23,481 fake articles.
- data/True.csv: 21,417 real articles.
- Total: 44,898 articles.

The repo splits the data 80/20, giving 35,918 training and 8,980 test samples. The split is stratified by label.

This dataset has two quirks that matter. The real articles all come from Reuters, and the fake articles are collected from various satire and conspiracy sites. Both sets are mostly about US politics from 2016 to 2017, with heavy coverage of one administration. A model trained on this can learn source style as much as truthfulness. Keep that in mind when reading the metrics below.

## Model performance

The metrics below come from the held-out test split of this dataset.

| Metric | Value |
| --- | --- |
| Accuracy | 99.97% |
| Precision | 99.98% |
| Recall | 99.95% |
| F1 Score | 99.96% |

Numbers this high are a warning sign, not a triumph. The classes are nearly perfectly separable in this corpus because the real news is single-source and the topics are narrow. Treat these as in-distribution results, not a statement about how the model would behave on today's news. I would not promise this accuracy on live, out-of-domain articles.

## Training

You need Python 3.13 or newer. Create a virtual environment and install dependencies.

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```

Then train:

```
python train.py
```

The script loads both CSV files, splits them, fine-tunes DistilBERT for two epochs, and evaluates on the test split. It saves the model and tokenizer to `saved_model/`.

Training is heavy. DistilBERT with 35,918 samples for two epochs needs a GPU to finish in reasonable time. On CPU it can take many hours. A smaller sample or fewer epochs is a fine way to test the pipeline first.

## Running the app

```
streamlit run app.py
```

The app loads the model from `saved_model/` at startup. That folder is gitignored, so after cloning you must train first, or the app will fail to start.

## Command line prediction

```
python predict.py
```

Type a headline when prompted. It prints the raw logits, probabilities, and a verdict.

## Known limitations

- The training data is old and topic-heavy. The model is most confident on US political news from 2016 to 2017. It generalizes poorly to other topics and languages.
- Real news in the training set is almost all from Reuters. The model may treat wire-style writing as real even when the claims are false.
- The app truncates input to 64 tokens at inference, while training used 128. Long articles lose context past the first sentence or two. This is a mismatch I want to fix.
- URL extraction depends on newspaper3k or requests. Anti-bot pages and JavaScript-heavy sites will not extract cleanly.
- The sentiment and source credibility modules use small hand-written lexicons and a short list of known outlets. They are rough heuristics, not research-grade models.
- The PDF report is deliberately minimal. It is plain text on one page, built without a PDF library, so formatting options are limited.

## What I would change next

- Use a newer dataset with many sources and recent articles, so the model has to judge claims rather than style.
- Match inference length to training length, or chunk long articles and aggregate predictions.
- Add out-of-domain evaluation to report honest generalization numbers.
- Calibrate probabilities so the confidence score means something on unseen data.
- Replace the hand-written lexicons with a small fine-tuned sentiment model.
- Add automated tests around the inference, batch, and reporting modules.
- Move training configuration into a config file or CLI flags.

## Author

Kashish Kalim Shaikh

GitHub: kashishcrafts

## License

MIT
