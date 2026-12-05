# Part A — Data source

## Files used (the ONLY data for Part A)

| File | Season | Matches | Date range |
|---|---|---|---|
| `EPL_2021_2022.csv` | 2021/22 | 380 | 13/08/2021 – 22/05/2022 |
| `EPL_2022_2023.csv` | 2022/23 | 380 | 05/08/2022 – 28/05/2023 |
| `EPL_2023_2024.csv` | 2023/24 | 380 | 11/08/2023 – 19/05/2024 |
| `EPL_2024_2025.csv` | 2024/25 | 380 | 16/08/2024 – 25/05/2025 |
| `EPL_2025_2026.csv` | 2025/26 | 380 | 15/08/2025 – 24/05/2026 |

**Total: 1,900 matches.** The files were provided by the student (they are
in the standard football-data.co.uk format, division "E0", English Premier
League). **Nothing was downloaded for this part** — no other seasons and no
other sources were used.

## After preprocessing

Building the rolling last-5-match form features drops each team's first
match of each season (no previous form exists yet): 10 matches × 5 seasons
= **50 rows dropped → 1,850 matches used for modelling**, still well above
the 1,000-row minimum in the guidelines.

Split (random_state=42): train 1,294 / validation 278 / test 278.

## What the files contain

Each file has one row per match: date, home/away team, full-time and
half-time scores, in-match statistics (shots, shots on target, fouls,
corners, yellow/red cards) and bookmaker odds columns.

Only these columns are read by `train.py`: `Date, HomeTeam, AwayTeam,
FTHG, FTAG, HS, AS, HST, AST, HC, AC`. The in-match statistics are used
**only to build the history** of matches already played — never as
features of the match being predicted (see the leakage note in
`train.py` and in the notebook).

## Columns deliberately NOT used

- **Betting odds** (`B365*`, `BW*`, `PS*`, `WH*`, `Max*`, `Avg*`, …):
  they are the bookmakers' opinion, not team performance, and the set of
  bookmakers differs between seasons, so the columns do not line up.
- **Referee**: a name with no plausible effect on goals; high cardinality.
- **Div**: constant (`E0`) in every row. **Time**: kick-off time, irrelevant.

## Missing values

None in any column used (checked in `train.py`: 0 missing values in
`Date, HomeTeam, AwayTeam, FTHG, FTAG, HS, AS, HST, AST, HC, AC`
across all 1,900 rows). No imputation was needed; the notebook states
this explicitly instead of inventing a cleaning step.
