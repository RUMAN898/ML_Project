# Part C — Text Classification (BBC News)

Classify a news article into **business / entertainment / politics / sport /
tech**. Football news is the `sport` class (see `DATA_SOURCE.md` for the
mapping and real football examples from the dataset).

## Files

| File | What it is |
|---|---|
| `download_data.py` | Downloads the BBC News zip from UCD and builds `data/bbc_news.csv` |
| `preprocessing.py` | `clean_text()` — lowercasing, HTML/punctuation/number removal, stopwords |
| `train.py` | Trains + tunes both models, evaluates on the test set, saves models & figures |
| `part_c.ipynb` | The same work as a commented notebook (EDA, tuning, results, discussion) |
| `DATA_SOURCE.md` | Dataset source, class counts, splits, football mapping |
| `results_c.json` | All numbers: tuning table, test accuracy, per-class P/R/F1 |
| `data/bbc_news.csv` | 2,225 raw articles + labels |
| `figures/confusion_matrix_logreg.png`, `figures/confusion_matrix_svm.png` | Test-set confusion matrices |

Saved models (used by the GUI, no retraining there):

- `../models/part_c_logreg.pkl` — Pipeline(TF-IDF + Logistic Regression, C=1.0)
- `../models/part_c_svm.pkl` — Pipeline(TF-IDF + Linear SVM, C=0.1)

Both are plain scikit-learn Pipelines, so the GUI only needs:

```python
import joblib
model = joblib.load("../models/part_c_logreg.pkl")
model.predict(["Manchester United beat Chelsea 2-0 at Old Trafford..."])
# -> array(['sport'])
```

Raw text can be passed straight in — the vectorizer lowercases, drops
stopwords and ignores numbers/punctuation itself.

## How to run

```bash
cd part_c_text
python download_data.py   # only needed once (data/ is already included)
python train.py           # ~25 seconds; rewrites models, results_c.json, figures
```

Or open `part_c.ipynb` and run it top to bottom.

## Method (short version)

- **Split:** stratified 70% train / 15% validation / 15% test, `random_state=42`
  (1,557 / 334 / 334 articles).
- **Cleaning:** lowercase, strip HTML tags, remove punctuation & numbers,
  remove English stopwords (`preprocessing.clean_text`).
- **Features:** TF-IDF, `max_features=5000`, `ngram_range=(1, 2)` (words +
  two-word phrases). Fitted vocabulary size = **5,000**. Fitted on the
  train set only.
- **Tuning (validation set only):** `C` in {0.1, 1, 10} for both models.

## Results (test set, 334 articles)

| Model | Best C | Val. accuracy | Test accuracy |
|---|---|---|---|
| Logistic Regression | 1.0 | 0.9790 | **0.9850** |
| Linear SVM | 0.1 | 0.9760 | 0.9820 |

Logistic Regression wins by 1 article (329 vs 328 correct). The gap is
tiny — both models separate the topics almost perfectly — and Logistic
Regression also returns probabilities, which is more useful for the GUI
("sport, 92% confident"). The most confused pair is
business ↔ politics (shared vocabulary: government, economy, tax);
entertainment and sport are essentially never confused. Full per-class
precision/recall/F1 are in `results_c.json`.

## Environment

Python 3.12, scikit-learn 1.5.2, pandas 2.1.4, numpy 1.26.4,
scipy 1.11.4, matplotlib 3.6.3. (These are the versions the results
above were produced with; any recent scikit-learn ≥ 1.3 should
reproduce them to within an article or two, because `random_state=42`
fixes the split.)
