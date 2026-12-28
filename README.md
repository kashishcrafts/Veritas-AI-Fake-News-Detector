# Veritas

A fake-news classifier that scored 99.95%, an audit that shows why, and a retrained version.

Live demo: https://veritas-ai-fake-news-detector.streamlit.app/

## What happened

I fine-tuned DistilBERT on the ISOT fake-news dataset and it got 1,999 of 2,000 test articles right. That is too good, so I looked for a shortcut.

In that dataset, 99% of the real articles start with a line such as "WASHINGTON (Reuters) -". Almost none of the fake ones do. I took that line out of the test articles and ran the same model again. It recognized 0.1% of the real articles. Then I put the line in front of the fake articles, and it caught 0.0% of them.

The model had learned to look for one word.

## Results

Accuracy, with 95% confidence intervals. Every test has 2,000 articles, half real and half fake.

| Test | Original | Retrained |
| --- | ---: | ---: |
| Same dataset, articles not seen in training | 100.0% (99.8% to 100.0%) | 99.1% (98.6% to 99.4%) |
| The same articles without the Reuters line | 50.0% (47.9% to 52.2%) | 99.1% (98.6% to 99.4%) |
| The same articles, Reuters line added to the fakes | 50.0% (47.8% to 52.2%) | 99.1% (98.6% to 99.4%) |
| Articles from a different dataset | 51.7% (49.6% to 53.9%) | 51.3% (49.1% to 53.5%) |

The retrained model no longer depends on the Reuters line. That part is by design, because cleaning removes the line before the model sees it. On articles from a different dataset it is right 51.3% of the time: it recognizes 60.0% of the real ones and 42.6% of the fake ones. Guessing would give 50%. Even when it is over 90% sure, it is right 50.7% of the time on those articles.

So fixing the shortcut fixed the test on this dataset, and did not produce a general fake-news detector. The real articles in ISOT come from one news agency, so there are other habits of style to learn besides that one line. **Do not use this to decide what to believe.** It compares writing style and checks no facts.

## What the app does

- **Check an article.** Paste text or load a public web page. It shows which words moved the score, found by leaving each word out and scoring again.
- **Fool the original.** Add the Reuters line to a story and watch the two models disagree.
- **The audit.** The results above, with intervals.
- **Check a file.** Score a CSV of up to 500 articles.

## How it works

| Part | What it does |
| --- | --- |
| `veritas/textprep.py` | Removes datelines, agency names, photo credits and links. Training, audit and app all use it |
| `veritas/model.py` | Runs either model with ONNX Runtime |
| `veritas/explain.py` | Leave-one-word-out influence |
| `veritas/articles.py` | Fetches a web page and finds the article text in it. Refuses private and local addresses, checks every redirect, limits the size |
| `veritas/batch.py` | Scores a table, and exports CSV that cannot run formulas in Excel |
| `scripts/train_robust.py` | Continues training on cleaned text and exports both models |
| `scripts/audit.py` | Produces `reports/audit.json` |

Both models are stored as 8-bit ONNX files of 67 MB in `model/`. On the 2,000 articles of the original test, the 8-bit version of the original model gave the same answer as the full version every time.

## Run it

Python 3.12 or newer. The pinned versions were tested on Python 3.14.

```bash
pip install -r requirements.txt
streamlit run app.py
python predict.py "paste at least twenty words of an article here"
```

Repeat the audit (needs `scikit-learn`, about 15 minutes on 2 CPU cores) and the tests:

```bash
pip install -r requirements-train.txt
python scripts/audit.py
pytest
```

To train from the start, run `python train.py` (a GPU helps), then `python scripts/train_robust.py`.

## Limits

- Both datasets are mostly US politics from around 2016. Nothing here says how the models do on current news or in other languages.
- "Fake" and "real" are labels for whole sources in ISOT. Nobody checked each article.
- The model reads the first 128 tokens, about 90 words.
- The retrained model started from the original one and saw 11,200 articles once. It was trained with one random seed, so small differences mean little.
- Exact repeats were removed between training and test, near repeats were not.
- Some news sites refuse automated readers. The text has to be pasted for those.
- The web page reader checks an address before opening it. A hostile site could still change its address between the check and the request.

## Earlier numbers

Earlier versions of this README and the app reported 99.97% accuracy. About 21% of the rows in that test were copies of training rows (`reports/leak_report.md`), and all of it relied on the Reuters line. The older evaluation is still in `scripts/evaluate_original.py` and `reports/results.md`.

The app also used to show a sentiment score and a credibility score per publisher. Those came from short word lists and numbers I had typed in, not from data, so I removed them.

## Sources

- ISOT Fake News Dataset, University of Victoria, through Kaggle. Subject to its own terms.
- Other-sources test: the "fake or real news" collection by George McIntire, downloaded at run time from [lutzhamel/fake-news](https://github.com/lutzhamel/fake-news).

## License

MIT for the code. See `LICENSE`.

Kashish Kalim Shaikh, [github.com/kashishcrafts](https://github.com/kashishcrafts)
