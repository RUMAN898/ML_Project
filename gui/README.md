# GUI — Tkinter

A desktop GUI (Tkinter, not Streamlit) with three tabs, one per part
of the project. It **loads the saved models and uses them — it never
trains anything**. All models are loaded once at start-up from
`../models/`.

## How to run

```bash
# from the project root:
python -m venv venv
venv/bin/pip install -r requirements.txt   # first time only
venv/bin/python gui/app.py
# or:
venv/bin/python -m gui.app
```

On Windows use `venv\Scripts\python gui\app.py` instead. Tkinter
comes with Python on Windows and macOS; on Linux install it with
your package manager if needed (e.g. `sudo apt install python3-tk`).

If a **core** model file is missing, the program stops with a clear
error message telling you which file is missing. The **bonus**
models (Voting Ensembles, Arabic news) are optional: if one is
missing, that bonus option is shown as unavailable instead of
crashing the GUI (see `REPORT.md` §7).

## The three tabs

### 1. Premier League (Part A)
Pick a home team and an away team from the dropdowns (27 teams from
the EPL files) and a model — Linear Regression (default, the winner),
KNN Regressor, or the bonus **Ensemble (Voting)** — then press
**Predict match**.

The GUI computes the 12 features by itself: for each team, the
average of its last 5 matches in the most recent season it played
(goals scored / conceded, shots, shots on target, corners, points).
That is exactly the rolling-form logic from
`part_a_numerical/train.py` — the match's own shots/corners are
never used (that would be leakage, because they only exist after
kick-off). The features are shown under the prediction so the TA
can see what went in.

Output: predicted home goals, away goals, total goals (the sum, plus
the separate total-goals model's prediction), the inferred result
(Home win / Draw / Away win), and the test-set MAE/RMSE/R² of the
chosen model. Picking the same team twice shows a friendly error.

### 2. Football Image (Part B)
Press **Choose image...**, pick a `.jpg` / `.png` / `.webp` photo
(a thumbnail is shown), then press **Predict image**.

The image is resized to 64×64, normalised, and turned into
HOG (1,764) + colour-histogram (96) = 1,860 features by
`part_b_images/features.py`, then fed to the saved models.

Output: the KNN Classifier prediction (winner, 72.4% test accuracy),
the Logistic Regression prediction with its per-class probabilities,
the K-Means cluster → label (the cluster's most frequent
training label), and the bonus **Ensemble (Voting)** prediction
(72.4% — identical to KNN on the test set, because a k=1 KNN vote
can never be overturned; see `REPORT.md` §7.3). Unreadable files
are rejected with an error message instead of crashing.

Classes: Corner Kick, Free Kick, Penalty Kick, Red Card, Yellow
Card. Free Kick is the foul-related class (a free kick is the
restart awarded after a foul).

### 3. News (Part C)
Paste a news article into the text box, pick a model — Logistic
Regression (default, the winner), Linear SVM, or the bonus
**Ensemble (Voting)** — then press **Predict topic**.

Output: the predicted topic (business / entertainment / politics /
sport / tech — football news is `sport`) and the test accuracy.
Logistic Regression also shows the top-3 class probabilities;
Linear SVM does not return probabilities, only the class. The
Ensemble does show top-3 probabilities, because its SVM member is
a calibrated classifier (`REPORT.md` §7.3).

#### Arabic news (bonus)
Below the English section, paste **Arabic** text and press
**Predict Arabic topic**. Classes: sports, religion, economy,
local, culture, international (KALIMAT dataset, `REPORT.md`
§7.2). The GUI cleans the Arabic text first with
`clean_arabic_text` (`bonus/arabic_text/preprocessing_ar.py`) —
the Arabic Pipelines expect pre-cleaned text, so raw text must
never go straight into them — then predicts with the Arabic
Logistic Regression (winner, test 92.99%) or Linear SVM (92.77%).

## Files

| File | What it is |
|---|---|
| `app.py` | The whole GUI. `Predictor` does the ML (load models, predict); `App` is only Tkinter widgets. |
| `test_gui.py` | Headless test: runs one prediction per tab without opening a window. Run it with `venv/bin/python gui/test_gui.py`. |
| `screenshots/` | Screenshots of the three tabs, taken under Xvfb (see `REPORT.md`). |

## Screenshots (for the report)

On this machine they were taken with Xvfb + `mss`:

```bash
xvfb-run -a venv/bin/python gui/screenshot.py
```

That script opens the GUI, fills in each tab, presses Predict, and
saves `screenshots/tab_a.png`, `tab_b.png`, `tab_c.png`. If you run
it on a machine without Xvfb, open `gui/app.py` normally and take
the screenshots yourself (one per tab, after pressing Predict).
