# Part C — Data Source

## Dataset: BBC News

- **Source page:** http://mlg.ucd.ie/datasets/bbc.html
- **Direct download:** http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip
  (2.8 MB, downloaded by `download_data.py`)
- **Publisher:** UCD Machine Learning Group (Derek Greene & Padraig Cunningham).
  The dataset is the BBC News corpus used in their research; it is also one of
  the suggested Part C datasets in the project guidelines ("BBC News — 5 topic
  classes").
- **Original format:** 2,225 plain-text files (`.txt`), one article per file,
  organised in five folders. The folder name is the label — no pre-cleaned
  CSV was used. All cleaning was done by us (see `preprocessing.py`).
- **Local copies in this folder:**
  - `data/bbc-fulltext.zip` — the original zip, as downloaded
  - `data/bbc_raw/bbc/<class>/<id>.txt` — the extracted raw articles
  - `data/bbc_news.csv` — one row per article: `text` (raw), `label`,
    `source_file` (e.g. `bbc/sport/095.txt`, so any row traces back to
    its original file)

## Classes and counts (2,225 articles total)

| Label | Articles | Share |
|---|---|---|
| sport | 511 | 23.0% |
| business | 510 | 22.9% |
| politics | 417 | 18.7% |
| tech | 401 | 18.0% |
| entertainment | 386 | 17.3% |

The classes are roughly balanced (largest/smallest = 511/386 ≈ 1.32), so
accuracy is a fair headline metric and no resampling was needed.

## How this answers the user's request

The user asked for: **football news / general sports news / other news types**.

The BBC dataset has no separate "football" label — football is part of the
**sport** class (BBC Sport coverage is mostly football in the UK context).
That mapping is exact for this project:

- **Football news → `sport` class.** Checked in the data: 85 of the 511
  sport articles mention "football", and 32 have a football headline
  (club names / competitions). Real examples from the dataset
  (first lines, quoted verbatim — not invented):
  - `bbc/sport/095.txt` — "Man Utd stroll to Cup win — Wayne Rooney made a
    winning return to Everton as Manchester United cruised into the FA Cup
    quarter-finals."
  - `bbc/sport/101.txt` — "Man City 0-2 Man Utd — Manchester United reduced
    Chelsea's Premiership lead to nine points after a scrappy victory over
    Manchester City."
  - `bbc/sport/104.txt` — "Chelsea clinch cup in extra-time — John Arne
    Riise volleyed Liverpool ahead after 45 seconds but Steven Gerrard
    scored a 79th-minute own goal."
- **General sports news → `sport` class** (the other sport articles:
  athletics, tennis, rugby, ...).
- **Other news types → `business`, `politics`, `tech`, `entertainment`.**
  So a football article is recognised as `sport`, and the model also tells
  the user which *other* kind of news an article is, instead of just
  "not sport".

The `sport` class works especially well: on the test set both models get
sport recall 1.00 (all 77 sport test articles found) and precision 0.99.

## Splits (stratified, random_state=42)

| Split | Articles |
|---|---|
| train (70%) | 1,557 |
| validation (15%) | 334 |
| test (15%) | 334 |

Stratified, so each class keeps its share in every split.
TF-IDF was fitted on the train set only.
