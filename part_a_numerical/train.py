import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no screen needed; we only save figures to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 0. Paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR.parent / "models"  # ~/workspace/ml_project/models/
RESULTS_PATH = BASE_DIR / "results_a.json"

RANDOM_STATE = 42          # fixed so the TA gets the same results
WINDOW = 5                 # "last 5 matches" form window
K_CANDIDATES = [1, 3, 5, 7, 9, 11, 15, 21]

FIG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Columns we actually need from the raw files. Everything else in the
# CSV (betting odds, half-time scores, referee, ...) is ignored --
# see the "Columns we drop" section in the docstring above.
KEEP_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
             "HS", "AS", "HST", "AST", "HC", "AC"]

# The 12 features. Each one is an average over a team's last 5 matches
# *before* the match being predicted. "gf" = goals for, "ga" = goals
# against, "sot" = shots on target, "pts" = league points (3/1/0).
FEATURES = [
    "home_gf5", "home_ga5", "away_gf5", "away_ga5",
    "home_shots5", "away_shots5", "home_sot5", "away_sot5",
    "home_corners5", "away_corners5", "home_pts5", "away_pts5",
]

# The three regression targets. total_goals is the PRIMARY target;
# FTHG / FTAG exist so the GUI can infer home win / draw / away win.
TARGETS = {
    "total_goals": "Total goals in the match (FTHG + FTAG) -- PRIMARY",
    "FTHG": "Home-team goals -- secondary (for the GUI result call)",
    "FTAG": "Away-team goals -- secondary (for the GUI result call)",
}


# ---------------------------------------------------------------------------
# 1. Load the raw data (the 5 user-provided files, nothing downloaded)
# ---------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    """Read the 5 provided season files and stack them into one DataFrame."""
    frames = []
    for path in sorted(DATA_DIR.glob("EPL_*.csv")):
        # utf-8-sig: some files start with a BOM (invisible character).
        season = pd.read_csv(path, usecols=KEEP_COLS, encoding="utf-8-sig")
        season["season"] = path.stem  # e.g. "EPL_2024_2025"
        frames.append(season)
    df = pd.concat(frames, ignore_index=True)
    # Dates are written day/month/year, e.g. 16/08/2024.
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    # The primary target: total goals in the match.
    df["total_goals"] = df["FTHG"] + df["FTAG"]
    return df


# ---------------------------------------------------------------------------
# 2. Build the leakage-free rolling-form features
# ---------------------------------------------------------------------------
def build_form_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the last-5-match averages for both teams.

    We go through the matches in chronological order, season by
    season. For every team we keep the list of its matches played
    SO FAR *this season*. A match's features are computed ONLY from
    the matches before it -- never from the match itself and never
    from later matches.

    Two details worth explaining in the discussion:
      * Form RESETS every season. A team's form from last May should
        not carry into August (new season, transfers, promoted
        teams that were not even in the league). So the history is
        cleared at each season boundary.
      * A team's very first match of a season has no history, so it
        is dropped (10 matches per season = 50 in total). From the
        second match on we use the expanding mean of however many
        previous matches exist (1 match -> mean of 1, ..., 5 or more
        matches -> mean of the last 5). This keeps every usable row
        instead of waiting for a full 5-match history.
    """
    df = df.sort_values(["season", "Date"]).reset_index(drop=True)
    rows = []
    history: dict[str, list[dict]] = {}

    def last5_average(team: str, key: str) -> float:
        """Mean of `key` over the team's last WINDOW matches (up to 5)."""
        past = history.get(team, [])
        return float(np.mean([m[key] for m in past[-WINDOW:]]))

    current_season = None
    for _, match in df.iterrows():
        if match["season"] != current_season:
            # New season: last season's form does not carry over.
            current_season = match["season"]
            history = {}
        home, away = match["HomeTeam"], match["AwayTeam"]
        # A team with no previous match this season has no form yet.
        if home in history and away in history:
            rows.append({
                "date": match["Date"],
                "season": match["season"],
                "home_team": home,
                "away_team": away,
                "FTHG": match["FTHG"],
                "FTAG": match["FTAG"],
                "total_goals": match["total_goals"],
                "home_gf5": last5_average(home, "gf"),
                "home_ga5": last5_average(home, "ga"),
                "away_gf5": last5_average(away, "gf"),
                "away_ga5": last5_average(away, "ga"),
                "home_shots5": last5_average(home, "shots"),
                "away_shots5": last5_average(away, "shots"),
                "home_sot5": last5_average(home, "sot"),
                "away_sot5": last5_average(away, "sot"),
                "home_corners5": last5_average(home, "corners"),
                "away_corners5": last5_average(away, "corners"),
                "home_pts5": last5_average(home, "pts"),
                "away_pts5": last5_average(away, "pts"),
            })
        # NOW record this match in both teams' histories, so it can be
        # used as "form" for their *next* matches -- never for itself.
        for team, gf, ga, shots, sot, corners in [
            (home, match["FTHG"], match["FTAG"], match["HS"], match["HST"], match["HC"]),
            (away, match["FTAG"], match["FTHG"], match["AS"], match["AST"], match["AC"]),
        ]:
            points = 3 if gf > ga else (1 if gf == ga else 0)
            history.setdefault(team, []).append({
                "gf": gf, "ga": ga, "shots": shots, "sot": sot,
                "corners": corners, "pts": points,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. EDA figures (saved to figures/)
# ---------------------------------------------------------------------------
def eda_plots(data: pd.DataFrame) -> None:
    """Histogram of the target + correlation heatmap of features/target."""
    plt.figure(figsize=(8, 5))
    plt.hist(data["total_goals"], bins=np.arange(-0.5, 11, 1),
             edgecolor="black")
    plt.xlabel("Total goals in the match")
    plt.ylabel("Number of matches")
    plt.title("Distribution of total goals (Premier League, 2021/22-2025/26)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_total_goals_hist.png", dpi=150)
    plt.close()

    corr = data[FEATURES + ["total_goals"]].corr()
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation between form features and total goals")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_correlation.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# 4. Metrics helpers
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE and R^2 -- the three metrics the guidelines ask for."""
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def pred_vs_actual_plot(y_true, y_pred, model_name: str, filename: str) -> None:
    """Predicted vs Actual scatter plot (guidelines ask for one per model)."""
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    plt.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction (y = x)")
    plt.xlabel("Actual goals")
    plt.ylabel("Predicted goals")
    plt.title(f"Predicted vs Actual -- {model_name} (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / filename, dpi=150)
    plt.close()


def match_result(y_home_true, y_away_true, y_home_pred, y_away_pred) -> float:
    """Accuracy of the inferred match result (H / D / A).

    The result is inferred from the two goal predictions: whichever
    predicted goal count is higher wins; equal means a draw. This is
    how the GUI turns the two regressions into a "who wins?" answer.
    """
    true_result = np.sign(np.asarray(y_home_true) - np.asarray(y_away_true))
    pred_result = np.sign(np.asarray(y_home_pred) - np.asarray(y_away_pred))
    return round(float(np.mean(true_result == pred_result)), 4)


# ---------------------------------------------------------------------------
# 5. Train + tune + evaluate ONE target (Linear + KNN)
# ---------------------------------------------------------------------------
def run_target(target: str, X_train, X_val, X_test,
               y_train, y_val, y_test, results: dict) -> dict:
    """Train both models for one target and return the fitted models."""
    print(f"\n===== Target: {target} =====")
    ytr, yva, yte = y_train[target], y_val[target], y_test[target]

    # --- Model 1: Linear Regression ------------------------------------
    # The Pipeline fits the StandardScaler on the TRAINING data only.
    # (Scaling barely matters for Linear Regression, but KNN needs it,
    # and using the same Pipeline shape for both keeps the comparison
    # fair and the saved models directly usable by the GUI.)
    linear = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])
    linear.fit(X_train, ytr)

    # --- Model 2: KNN Regressor, k tuned on the VALIDATION set only --
    val_results = {}
    for k in K_CANDIDATES:
        knn = Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsRegressor(n_neighbors=k)),
        ])
        knn.fit(X_train, ytr)
        val_results[k] = regression_metrics(yva, knn.predict(X_val))
        print(f"  k={k:2d} -> validation {val_results[k]}")
    # Best k = lowest validation RMSE (RMSE punishes big mistakes more
    # than MAE, which fits a goals-prediction task).
    best_k = min(val_results, key=lambda k: val_results[k]["RMSE"])
    print(f"  Best k on validation: {best_k} "
          f"(RMSE={val_results[best_k]['RMSE']})")

    plt.figure(figsize=(8, 5))
    plt.plot(list(val_results.keys()),
             [v["RMSE"] for v in val_results.values()], marker="o")
    plt.xlabel("k (number of neighbours)")
    plt.ylabel("Validation RMSE (goals)")
    plt.title(f"KNN tuning for {target}: validation RMSE vs k")
    plt.xticks(K_CANDIDATES)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"k_tuning_{target}.png", dpi=150)
    plt.close()

    knn_best = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=best_k)),
    ])
    knn_best.fit(X_train, ytr)

    # --- Evaluate on the TEST set exactly once -------------------------
    target_results = {
        "best_k": best_k,
        "knn_validation": {str(k): v for k, v in val_results.items()},
        "linear_coefficients": {
            name: round(float(c), 4)
            for name, c in zip(FEATURES, linear.named_steps["model"].coef_)
        },
        "linear_intercept": round(float(linear.named_steps["model"].intercept_), 4),
    }
    models = {}
    for name, model in [("linear", linear), ("knn", knn_best)]:
        target_results[name] = {
            "train": regression_metrics(ytr, model.predict(X_train)),
            "validation": regression_metrics(yva, model.predict(X_val)),
            "test": regression_metrics(yte, model.predict(X_test)),
        }
        pred_vs_actual_plot(
            yte, model.predict(X_test),
            f"{'Linear Regression' if name == 'linear' else f'KNN Regressor (k={best_k})'} -- {target}",
            f"pred_vs_actual_{target}_{name}.png")
        print(f"  {name}: test {target_results[name]['test']}")
        models[name] = model

    # Linear Regression coefficients: which form stats push the
    # predicted goal count up or down? (Useful for the discussion.)
    print(f"  Linear coefficients for {target}:")
    for feat, coef in sorted(target_results["linear_coefficients"].items(),
                             key=lambda item: -abs(item[1])):
        print(f"    {feat:15s} {coef:+.3f}")

    results["targets"][target] = target_results
    return models


# ---------------------------------------------------------------------------
# 6. Main pipeline
# ---------------------------------------------------------------------------
def main() -> dict:
    raw = load_raw()
    print(f"Raw data: {len(raw)} matches, {raw['season'].nunique()} seasons "
          f"({raw['Date'].min().date()} to {raw['Date'].max().date()})")
    print(f"Target 'total_goals': mean={raw['total_goals'].mean():.2f}, "
          f"std={raw['total_goals'].std():.2f}, "
          f"min={raw['total_goals'].min()}, max={raw['total_goals'].max()}")
    print("\nSummary statistics (target and in-match stats):")
    print(raw[["FTHG", "FTAG", "total_goals", "HS", "AS", "HST", "AST",
               "HC", "AC"]].describe().round(2).to_string())
    print("\nMissing values in the columns we use:")
    print(raw[KEEP_COLS].isna().sum().to_string())
    print("\nMatches per season:")
    print(raw.groupby("season").size().to_string())
    print("\nResults (H/D/A) in the raw data:")
    print(raw["FTHG"].gt(raw["FTAG"]).map(
        {True: "Home win", False: "Not home win"}).value_counts().to_string())

    data = build_form_features(raw)
    print(f"\nAfter building form features: {len(data)} matches "
          f"({len(raw) - len(data)} first-match-of-season rows dropped: "
          f"no previous form to average). Still well above the 1000-row "
          f"minimum in the guidelines.")
    print("Missing values in the final features:",
          int(data[FEATURES + list(TARGETS)].isna().sum().sum()))

    eda_plots(data)
    print("EDA figures saved to figures/eda_total_goals_hist.png and "
          "figures/eda_correlation.png")

    # --- Split 70% / 15% / 15% (same rows for all three targets) -------
    # First split off the test set (15%), then split the remaining 85%
    # into train (70% of the total) and validation (15% of the total).
    X = data[FEATURES]
    y = data[list(TARGETS)]
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=15 / 85, random_state=RANDOM_STATE)
    print(f"\nSplit sizes: train={len(X_train)}, val={len(X_val)}, "
          f"test={len(X_test)} (total {len(data)})")

    results = {
        "dataset": {
            "source": "Provided by the student: 5 Premier League season "
                      "files (football-data.co.uk format, division E0). "
                      "No data was downloaded for this part.",
            "files": sorted(p.name for p in DATA_DIR.glob("EPL_*.csv")),
            "seasons": sorted(raw["season"].unique().tolist()),
            "raw_rows": int(len(raw)),
            "rows_after_form_features": int(len(data)),
            "dropped_first_match_rows": int(len(raw) - len(data)),
            "targets": TARGETS,
            "primary_target": "total_goals",
            "target_mean": round(float(raw["total_goals"].mean()), 3),
            "target_std": round(float(raw["total_goals"].std()), 3),
            "target_min": int(raw["total_goals"].min()),
            "target_max": int(raw["total_goals"].max()),
            "features": FEATURES,
            "n_features": len(FEATURES),
            "leakage_note": "In-match columns HS/AS/HST/AST/HF/AF/HC/AC/"
                            "HY/AY/HR/AR and result columns FTHG/FTAG/"
                            "FTR/HTHG/HTAG/HTR were NOT used as features. "
                            "Features are last-5-match averages from "
                            "earlier matches only, reset each season.",
            "dropped_columns_note": "Betting-odds columns, Referee, Div "
                                    "and Time were dropped (see train.py "
                                    "docstring for why).",
        },
        "split": {"train": int(len(X_train)), "validation": int(len(X_val)),
                  "test": int(len(X_test)), "random_state": RANDOM_STATE},
        "targets": {},
    }

    # --- Train both models for each of the three targets ---------------
    all_models = {}
    for target in TARGETS:
        all_models[target] = run_target(
            target, X_train, X_val, X_test, y_train, y_val, y_test, results)

    # --- Inferred match result on the TEST set --------------------------
    # From the FTHG / FTAG models: predicted home goals vs predicted
    # away goals -> Home win / Draw / Away win. (A plain "always say
    # home win" baseline would score ~44% on this test set, since
    # home wins are the most common result.)
    print("\nInferred match result (from FTHG/FTAG models, test set):")
    results["match_result_accuracy_test"] = {}
    for name in ["linear", "knn"]:
        acc = match_result(
            y_test["FTHG"], y_test["FTAG"],
            all_models["FTHG"][name].predict(X_test),
            all_models["FTAG"][name].predict(X_test))
        results["match_result_accuracy_test"][name] = acc
        print(f"  {name}: {acc:.4f}")
    home_win_share = float((y_test["FTHG"] > y_test["FTAG"]).mean())
    results["match_result_accuracy_test"]["always_home_win_baseline"] = round(
        home_win_share, 4)
    print(f"  always-home-win baseline: {home_win_share:.4f}")

    # --- Save the trained models (Pipeline = scaler + model) -----------
    # part_a_linear.pkl / part_a_knn.pkl are the PRIMARY total-goals
    # models. The _fthg / _ftag files are the two extra regressions
    # the GUI uses to infer the match result.
    suffix = {"total_goals": "", "FTHG": "_fthg", "FTAG": "_ftag"}
    for target, models in all_models.items():
        for name, model in models.items():
            path = MODELS_DIR / f"part_a_{name}{suffix[target]}.pkl"
            joblib.dump(model, path)
            print(f"Saved {path.name}")
    print(f"Models saved to {MODELS_DIR}/")

    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"Results saved to {RESULTS_PATH}")
    return results


if __name__ == "__main__":
    main()
