# Veritas AI

Live demo (Streamlit Community Cloud): https://veritas-ai-fake-news-detector.streamlit.app/

Veritas AI classifies a news article as real or fake, with a confidence score,
an explanation of which words drove the decision, a rough sentiment and source
credibility estimate, batch CSV analysis, and a one-page PDF report. The core
classifier is a fine-tuned DistilBERT model wrapped in a Streamlit app.

Problem statement: given the text of a news article, decide whether it is real
or fake, and show the reasoning so a reader can weigh the claim instead of
trusting the label blindly.

This repository is a complete path from raw data to a usable product: load a
dataset, train a transformer, wrap it in a UI, and make the output explainable.
The evaluation scripts added later are the honest, reproducible check on how
well that classifier actually generalizes.

## What it does

- Classifies text as Real News or Fake News with a confidence score.
- Shows which words most influenced the decision.
- Estimates a risk level and a trust score from the model probabilities.
- Runs a simple lexicon-based sentiment analysis.
- Accepts a URL and extracts the article text.
- Analyzes a CSV of headlines in one run.
- Exports a one-page PDF report for a single analysis.

## How it works

The core is a sequence classifier. Text is tokenized with the DistilBERT
tokenizer, truncated or padded to a fixed length, and passed through the model.
The output is a probability over two classes: fake (0) and real (1). Everything
else in the app is derived from those two numbers.

1. Paste text, pick an example, or give a URL. URL extraction tries newspaper3k
   first and falls back to a lightweight HTML scrape.
2. Tokenize with DistilBERT.
3. Run inference to get real and fake probabilities.
4. Attach supporting signals: confidence, risk level, sentiment, source tier,
   and token-level attribution.

The token-level attribution runs a small backward pass on the embedding layer.
It scores how much each token moved the predicted class, then highlights the
influential words. The model weights are never updated in this step.

## Dataset

Training uses the Fake and Real News Dataset from Kaggle.

- data/Fake.csv: 23,481 fake articles.
- data/True.csv: 21,417 real articles.
- Total: 44,898 articles.

The repo splits the data 80/20, stratified by label, giving 35,918 training and
8,980 test samples. The split is deterministic (seed 42) and matches the split
used by the original training run.

This dataset has quirks that matter.

- The real articles all come from Reuters; the fake articles come from satire
  and conspiracy sites. Both sets are mostly about US politics from 2016 to
  2017. A model trained on this can learn source style as much as truthfulness.
- The fake class contains many repeated article bodies with different titles.
  The leak check (reports/leak_report.md) finds about 47% of fake rows are
  duplicated bodies, and about 21% of test rows under the naive split have an
  exact text copy in training. This inflates any metric computed on that split.

## Approach

- Transformer: DistilBERT fine-tuned for two epochs by train.py, saved to
  saved_model/. The weights are not in this repo because of their size. app.py loads
  that folder, or the Hugging Face model named in the VERITAS_MODEL variable.
- Baseline: TF-IDF (word and character n-grams) plus logistic regression,
  trained by scripts/evaluate.py. It is a cheap reference point for how easy
  this corpus is to separate with simple features.
- Leak controls: scripts/leak_check.py reports duplicated bodies and quantifies
  train/test overlap. scripts/evaluate.py reports metrics both on the full test
  split and on the non-leaked subset (test rows whose text does not already
  appear in training).

## Results

The table below has two parts. The first row is the accuracy the original
author recorded on the held-out split. It is reproduced here only as history:
it is in-distribution, the split was never deduplicated, and about 21% of test
rows were copies of training rows, so the number is likely inflated. It is not
fresh evidence.

The remaining rows are produced by scripts/evaluate.py on this checkout with a
fixed seed, so anyone can rerun them. The transformer rows use the
saved model scored on a stratified sample of 2,000 test rows (CPU, fast). The
non-leaked rows are the honest generalization estimate.

| Model | Test set | N | Accuracy | P fake | R fake | F1 fake | P real | R real | F1 real | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DistilBERT (original recorded) | full 80/20 holdout | 8,980 | 99.97% | 99.98% | 99.95% | 99.96% | 99.95% | 99.98% | 99.96% | - |
| TF-IDF + Logistic Regression | full test holdout | 8,980 | 98.93% | 99.34% | 98.62% | 98.97% | 98.49% | 99.28% | 98.88% | 98.93% |
| TF-IDF + Logistic Regression | sampled test subset | 2,000 | 98.85% | 99.42% | 98.37% | 98.89% | 98.24% | 99.37% | 98.80% | 98.85% |
| TF-IDF + Logistic Regression | sampled subset, non-leaked | 1,583 | 99.18% | 99.08% | 98.92% | 99.00% | 99.25% | 99.36% | 99.30% | 99.15% |
| DistilBERT (saved model) | sampled test subset | 2,000 | 99.95% | 99.90% | 100.00% | 99.95% | 100.00% | 99.90% | 99.95% | 99.95% |
| DistilBERT (saved model) | sampled subset, non-leaked | 1,583 | 99.94% | 99.85% | 100.00% | 99.92% | 100.00% | 99.89% | 99.95% | 99.93% |

![Confusion matrix for the saved DistilBERT on the sampled test subset](figures/confusion_matrix.png)

![Confusion matrix for the TF-IDF + logistic regression baseline on the full test set](figures/baseline_confusion_matrix.png)

Reading the numbers: the transformer stays at about 99.9% accuracy even on the
non-leaked subset, and the bag-of-words baseline reaches about 99%. That is a
property of this corpus, not proof of real-world readiness. The two classes are
separated by source style (Reuters wire copy versus satire and conspiracy
sites) and by a narrow 2016-2017 US politics topic, so simple features separate
them almost perfectly. The 99.97% figure recorded by the original author is in
line with this, and the leak check explains part of the small gap between the
baseline and the transformer: roughly 21% of test rows are copies of training
rows. Even the non-leaked rows only drop exact normalized duplicates, not
paraphrases or style-matching, so these remain in-corpus results, not a
statement about today's news. The confusion matrices below show both models
misclassify only a handful of the thousands of rows.

## How to run

Prerequisites: Python 3.13 or newer. Create a virtual environment and install
dependencies.

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```

Reproduce the reported metrics (fast, CPU):

```
python scripts/leak_check.py
python scripts/evaluate.py --sample 2000 --seed 42
```

Train from scratch (heavy; needs a GPU for reasonable time, or lower the sample
and epochs in train.py):

```
python train.py
```

The training script loads both CSV files, splits them (stratified 80/20, seed
42), fine-tunes DistilBERT for two epochs, evaluates on the test split, and
saves the model and tokenizer to saved_model/.

Run the app:

```
streamlit run app.py
```

The app loads the model from saved_model/ at startup. That folder is
gitignored; after cloning you must train first, or download a trained model
into saved_model/, or the app will fail to start.

Command line prediction:

```
python predict.py
```

Type a headline when prompted. It prints the raw logits, probabilities, and a
verdict.

## Limitations

- The training data is old and topic-heavy. The model is most confident on US
  political news from 2016 to 2017. It generalizes poorly to other topics and
  languages.
- Real news in the training set is almost all from Reuters. The model may treat
  wire-style writing as real even when the claims are false.
- The data has heavy duplicates inside the fake class, and the original split
  leaks roughly one in five test rows into training. Metrics on that split are
  an upper bound, not a generalization claim. The leak report and the
  non-leaked evaluation exist to make this visible.
- The app truncates input to 64 tokens at inference, while training used 128.
  Long articles lose context past the first sentence or two. This is a
  mismatch I want to fix.
- URL extraction depends on newspaper3k or requests. Anti-bot pages and
  JavaScript-heavy sites will not extract cleanly.
- The sentiment and source credibility modules use small hand-written lexicons
  and a short list of known outlets. They are rough heuristics, not
  research-grade models.
- The PDF report is deliberately minimal. It is plain text on one page, built
  without a PDF library, so formatting options are limited.

## What I would change next

- Use a newer dataset with many sources and recent articles, so the model has
  to judge claims rather than style.
- Deduplicate articles before splitting so train and test never share a body,
  and report metrics on that clean split.
- Match inference length to training length, or chunk long articles and
  aggregate predictions.
- Add out-of-domain evaluation to report honest generalization numbers.
- Calibrate probabilities so the confidence score means something on unseen
  data.
- Replace the hand-written lexicons with a small fine-tuned sentiment model.
- Add automated tests around the inference, batch, and reporting modules.
- Move training configuration into a config file or CLI flags.

## Author

Kashish Kalim Shaikh

GitHub: kashishcrafts

## License

MIT. See the LICENSE file. The training data is from the Fake and Real News
Dataset on Kaggle and is subject to its own terms; it is not covered by this
project's license.
