# Bonus 3 — Arabic text classification

An **additional bonus experiment only**. It does NOT replace Part C.
The official Part C is still the English BBC News experiment
(`part_c_text/`, Logistic Regression 98.5% / Linear SVM 98.2%).
This folder is a separate Arabic experiment using the same models
and the same method, so the two can be compared.

## Dataset

**KALIMAT** — El-Haj & Koulali (2013), cleaned edition:
https://github.com/ArabicNLP-UK/KALIMAT

18,256 Arabic newspaper articles (Omani Alwatan), 6 classes
after merging the October `*co` filename artefact (see
`DATA_SOURCE.md` — e.g. `culturecoct` = culture, October):

| Label | Arabic | Articles |
|---|---|---|
| sports | رياضة | 4,095 |
| religion | دين | 3,475 |
| economy | اقتصاد | 3,265 |
| local | محليات | 3,237 |
| culture | ثقافة | 2,495 |
| international | دولي | 1,689 |

Split (stratified, `random_state=42`): train 12,779 /
validation 2,738 / test 2,739. No article was dropped
(0 empty after cleaning).

Download (no login): `python download_data.py`
— 95 MB `data/kalimat.csv`. A 1,200-row sample
(200/class) is in `data/arabic_news_sample.csv`.

## Arabic preprocessing (`preprocessing_ar.py`)

Arabic-specific, documented in the code:
- diacritics (tashkeel) and tatweel removed;
- alef variants أ إ آ ٱ → ا, ى → ي, ة → ه;
- Arabic-Indic digits converted then all numbers removed;
- punctuation / Latin letters / HTML removed (only Arabic
  letters kept);
- Arabic stopwords removed — NLTK's Arabic list is tried
  first, but its download is blocked in this environment, so
  the run used the documented custom list in
  `preprocessing_ar.py` (147 words, function words only).
- **Lowercasing: not applicable** — Arabic has no case.
- Tokenisation: whitespace split after cleaning.

## Models and tuning

Same as Part C: Logistic Regression + Linear SVM,
TF-IDF `max_features=5000, ngram_range=(1,2)` → vocabulary
size **5,000**, fitted on train only. `C` tuned on validation
only, `C ∈ {0.1, 1, 10}`:

| Model | C=0.1 | C=1 | C=10 | Best C |
|---|---|---|---|---|
| Logistic Regression | 0.9109 | **0.9321** | 0.9299 | 1.0 |
| Linear SVM | **0.9324** | 0.9310 | 0.9196 | 0.1 |

## Test results (n = 2,739, evaluated once)

| Model | Test accuracy |
|---|---|
| **Logistic Regression (C=1.0)** | **0.9299** |
| Linear SVM (C=0.1) | 0.9277 |

Per-class F1 (Logistic Regression): sports **0.989**,
religion 0.981, international 0.933, culture 0.896,
economy 0.894, local **0.859** (weakest).
Full per-class precision/recall/F1 and both confusion
matrices are in `results_arabic.json` and `figures/`.
Main confusion: economy ↔ local (44–47 articles) and
local ↔ culture — neighbouring topics that share vocabulary
(government, money, society). Sports is almost perfect
(recall 0.987–0.989), as in the English experiment.

## Comparison with English Part C (BBC News, 98.5%)

Arabic is **harder by 5.6 points** (92.99% vs 98.50%),
and the reasons are in the data, not in the method —
the method is identical:

1. **More classes and more overlap:** 6 Arabic classes vs
   5 English; `local` (محليات) overlaps `economy` and
   `culture`, while BBC topics have near-disjoint vocabularies.
2. **Morphology:** Arabic words change form with prefixes/
   suffixes (الـ، و، ب، ة، ون، ...). Whole-word TF-IDF
   treats "اقتصاد" and "الاقتصاد" and "اقتصادي" as different
   features. No stemming was used (deliberate, documented
   choice — whole words only). English has far less of this.
3. **Orthographic variation:** even after normalisation,
   spelling varies between writers; English BBC text is
   much more standardised.
4. **Longer, noisier articles:** mean 2,872 characters
   (BBC: short news texts), and class imbalance is larger
   (4,095 vs 1,689, ratio 2.4, vs BBC's near-balanced classes).
5. **What did NOT hurt:** the Arabic-specific cleaning
   worked — sports and religion are near-perfect, so the
   pipeline itself is sound; the errors are concentrated
   exactly where the topics genuinely overlap.

## Files

| File | What it is |
|---|---|
| `download_data.py` | Downloads KALIMAT (95 MB, no login) |
| `preprocessing_ar.py` | Arabic cleaning + stopwords |
| `train.py` | Full training script (run: `python train.py`, ~6 min) |
| `results_arabic.json` | All counts, tuning tables, test metrics |
| `DATA_SOURCE.md` | Dataset, the `*co` merge, why not SANAD |
| `figures/` | Class counts + 2 confusion matrices |
| `data/kalimat.csv` | Raw KALIMAT file (91 MB) |
| `data/arabic_news_sample.csv` | 1,200-row sample (200/class) |
| `../../models/part_c_arabic_logreg.pkl` | Saved LogReg Pipeline (fixed, sklearn-only) |
| `../../models/part_c_arabic_svm.pkl` | Saved SVM Pipeline (fixed, sklearn-only) |
| `fix_retrain.py` | Retrain that produced the fixed models + metrics check |
| `predict_arabic.py` | Load + predict on raw Arabic text (cleans first) |
| `load_test.py` | Standalone load-test (run from the project root) |
| `arabic_text.ipynb` | Notebook, executed with outputs saved (15 cells) |
| `make_notebook.py` | Builds the notebook |
| `FIX_NOTE.md` | The ModuleNotFoundError, the fix, how to load the models |

## Loading the saved models — read this (FIXED 2026-11-26)

**Fixed.** The saved Pipelines are now sklearn-only TF-IDF +
classifier, so they load with a plain `joblib.load()` from the
project root — no special path setup, no `preprocessing_ar`
import needed for the load (verified by `load_test.py`, all
checks passed; see `FIX_NOTE.md` for the full story, including
the before/after metrics check: both test accuracies unchanged,
diff 0.0000).

**But:** the Pipelines now expect **pre-cleaned** Arabic text.
Clean raw text first, then predict — use the helper:

```python
from bonus.arabic_text.predict_arabic import predict_arabic_text
predict_arabic_text("فاز فريق ليفربول ...", model="logreg")
```

or the two-step equivalent: `clean_arabic_text(text)` from
`preprocessing_ar.py`, then `pipe.predict([cleaned])`.
Passing raw Arabic text straight to the Pipeline will give
wrong predictions, because the vocabulary contains cleaned
words only. The Arabic models are not wired into the GUI yet;
if they are added, the GUI must clean first (see `FIX_NOTE.md`).

