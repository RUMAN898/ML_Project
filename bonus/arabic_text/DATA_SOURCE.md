# Bonus — Arabic text: Data Source

## Dataset

**Name:** KALIMAT — a multipurpose Arabic corpus
(El-Haj, M., & Koulali, R. (2013). *Kalimat: a multipurpose
Arabic corpus*. Second Workshop on Arabic Corpus Linguistics
(WACL-2), pp. 22–25.)

**Source (GitHub, cleaned edition):**
https://github.com/ArabicNLP-UK/KALIMAT

**Download:** `python download_data.py` — downloads the 95 MB
`kalimat.csv` from the Git LFS mirror
`https://media.githubusercontent.com/media/ArabicNLP-UK/KALIMAT/main/kalimat.csv`
(no login, no API key). The plain `raw.githubusercontent.com`
URL returns only a 133-byte Git LFS pointer, so the media mirror
must be used — this is documented in `download_data.py`.

**Paper (original corpus):**
https://elhaj.uk/docs/KALIMAT_ELHAJ_KOULALI.pdf

**Licence / citation:** cite El-Haj & Koulali (2013) as above.
The corpus is a cleaned, consolidated edition of the original
Kalimat corpus (Omani newspaper articles, Alwatan).

## What the file contains

One row per article, 18,256 rows, columns:
`id, filename, category, year_month, text`.
`id` is NOT unique (it repeats per month — e.g. `culturecapr1`,
`culturecmay1` both have id 1), so it is ignored.
`year_month` is extracted from the filename where possible.
`text` is the reconstructed article (mean 2,872 characters,
median 2,002, range 317–28,001). No texts are missing.

## The "*co" labels — a labelling artefact, not new topics

The release derives `category` from the original filename, and
October articles are named like `culturecoct1.txt`:
`culture` + `c` (separator) + `oct` (October). The release
therefore lists spurious categories `cultureco`, `sportsco`,
`economyco`, `localco`, `religionco`, `internationalco`.
Those are the same topics, in October — not different topics.

We merge them back in `train.py` (`CO_MERGE`):
`sportsco→sports`, `religionco→religion`,
`economyco→economy`, `localco→local`,
`cultureco→culture`, `internationalco→international`.
This is stated openly here, in the notebook and in the README.
Dropping the 1,311 "*co" rows instead would have thrown away
real October articles for no reason.

## Classes used (6, after the merge)

| Label (English) | Arabic name | Articles | Share |
|---|---|---|---|
| sports | رياضة | 4,095 | 22.4% |
| religion | دين | 3,475 | 19.0% |
| economy | اقتصاد | 3,265 | 17.9% |
| local | محليات | 3,237 | 17.7% |
| culture | ثقافة | 2,495 | 13.7% |
| international | دولي / عالمي | 1,689 | 9.3% |
| **Total** | | **18,256** | 100% |

Raw counts before the merge: sports 3,998, religion 3,179,
economy 3,026, local 2,977, culture 2,266, international 1,499,
plus sportsco 97, religionco 296, economyco 239, localco 260,
cultureco 229, internationalco 190.

Largest / smallest class = 4,095 / 1,689 ≈ 2.4 — the classes are
imbalanced but every class is far above the 100-article minimum,
and the split is stratified, so every split keeps these shares.
`sports` is the class the user cares about most (football news
is inside it, as in BBC `sport`).

## Split (stratified, random_state=42)

70% train / 15% validation / 15% test — exact counts are in
`results_arabic.json` (train 12,779 / val 2,738 / test 2,739
before the handful of empty-after-cleaning drops; see the
results file for the exact final numbers).

## Why KALIMAT and not SANAD?

SANAD (arbml/SANAD, ~194,797 articles, 7 classes) is the
best-known Arabic news dataset, but its only Hugging Face
release is a single 3.5 GB parquet file, and the `datasets`
library needs pyarrow ≥ NumPy 2, which conflicts with this
project's pinned NumPy 1.26.4 / scikit-learn 1.5.2 environment.
KALIMAT is the same kind of data (Arabic newspaper articles,
topic labels), a manageable 95 MB single CSV, downloadable
with no login, and — unlike SANAD — it is already in plain
CSV form, which fits the project's "use the raw data" rule.
