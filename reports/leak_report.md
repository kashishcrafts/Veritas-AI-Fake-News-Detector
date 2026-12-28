# Leak and duplicate report

Run by scripts/leak_check.py on the committed data files. Dates: data/Fake.csv and data/True.csv from the Fake and Real News Dataset (Kaggle).

## 1. Data overview

| Source | Rows | Label |
| --- | --- | --- |
| data/Fake.csv | 23481 | Fake (0) |
| data/True.csv | 21417 | Real (1) |
| Total | 44898 | |

## 2. Duplicated article bodies

Exact duplicate means the text field is byte-identical. Normalized means lowercased, accent-stripped, punctuation removed, whitespace collapsed.

### 2a. Within a label

| Label | Text form | Duplicated rows | Unique duplicated texts | Share of class rows |
| --- | --- | --- | --- | --- |
| Fake | text | 10954 | 4928 | 46.7% |
| Fake | norm | 10960 | 4925 | 46.7% |
| Real | text | 437 | 212 | 2.0% |
| Real | norm | 479 | 233 | 2.2% |

### 2b. Across labels (same body appears as both fake and real)

Exact text shared by both labels: 1 article(s).
Normalized text shared by both labels: 1 article(s).

## 3. Train/test leakage under the standard split

train.py splits 80/20, stratified by label, with random_state=42. If the same body lands in both halves, the test half is no longer independent and accuracy is inflated. The numbers below count test rows whose text already appears in the training half.

| Split | Train rows | Test rows |
| --- | --- | --- |
| Stratified 80/20 (seed 42) | 35918 | 8980 |

Test rows with an exact text copy in train: 1897 (21.12%).
Test rows with a normalized text copy in train: 1903 (21.19%).

## 4. Deduplicated view

Fake: 23481 rows collapse to 17446 unique normalized articles (6035 redundant rows).
Real: 21417 rows collapse to 21171 unique normalized articles (246 redundant rows).

## 5. Interpretation

- There is almost no cross-label duplication: distinct texts are almost never labeled both fake and real in this corpus.
- Within the fake class, nearly half the rows are repeated bodies with different titles. Within the real class, repeats are rare.
- Because train.py splits rows without deduplication, roughly one in five test rows is a copy of a training row. Any metric computed on that split overstates generalization. Treat reported accuracy as an upper bound on in-corpus performance, not a statement about unseen news.
- A fairer evaluation would drop test rows whose content already appears in training before scoring. See scripts/evaluate_original.py.
