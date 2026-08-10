# Predicting ATP Tennis Matches

Predicting the winner of a professional tennis match from information available **before the first point is played** — 25 seasons of ATP results (2000–2024), an Elo system built from scratch, ~40 engineered features, and two model families compared head to head.

The engineering challenge here is not the model. It is building a feature set that contains **no information from the future**, on data where every row is a record of something that already happened.

---

## Results

Evaluated on a held-out **temporal** test set (2023–2024 seasons), never touched during development:

| | Logistic Regression | XGBoost |
|---|---|---|
| **Test accuracy** | 0.6426 | **0.6483** |
| Validation accuracy | 0.6592 | **0.6645** |
| Validation ROC AUC | 0.7226 | **0.7295** |
| Validation log loss | 0.6109 | **0.6059** |
| Test ROC AUC | 0.7109 | *not computed* |
| Test log loss | 0.6200 | *not computed* |
| Test Brier score | 0.2160 | *not computed* |

**Reading these numbers honestly:**

- **Accuracy in the mid-60s is the expected result, not a weak one.** On a balanced binary problem, an ROC AUC of ~0.73 mathematically implies accuracy in this region — the two are consistent. No configuration yields 0.73 AUC and 90% accuracy.
- **ATP match prediction has a low intrinsic ceiling.** Kovalchik (2016) benchmarked 11 published forecasting models on 2395 ATP singles matches and found that the best of them — an Elo-based method — correctly predicted **70%** of outcomes, close to the bookmakers' consensus. Critically, that figure is strongly rank-dependent: **75%** for matches involving a top-30 player, but only **59–64%** for lower-ranked matchups, with all models "10–20 percentage points less accurate" outside the top tier.

  This is what makes mid-60s the right expectation here rather than 70%+. The test split covers **all** ranking levels, not a top-30 subset, so it sits squarely in the regime where the literature reports 59–64%. Injuries, day-to-day form, and genuinely even matchups account for much of the irreducible remainder.
- **XGBoost wins, but modestly** — under a point of accuracy over a well-regularised linear model. That is itself the finding: the signal in these features is close to linear, and `elo_diff` dominates everything else. The path to real improvement is richer features, not a more elaborate estimator.

Two caveats stated up front, because they bound how much the comparison is worth:

1. The two models consume **different feature files** with different pre-selections and encodings (see [Two datasets, one pipeline](#two-datasets-one-pipeline)), so this is a comparison of two complete pipelines rather than of two estimators on identical inputs.
2. The XGBoost notebook computes only **accuracy** on the test split; its AUC and log loss are validation figures. The rows marked *not computed* are a genuine gap, not an omission from this table.

---

## Why this problem is harder than it looks

Three distinct ways to get an impressively wrong answer, and what each requires:

### 1. Label leakage — the trap that yields 100% accuracy

Raw ATP data stores every match as `winner_* versus loser_*`. Train on that schema and the model learns the tautology *"the player in the winner column wins"* — a perfect score, and completely useless, since at prediction time nobody knows which column a future winner belongs to.

**Handled by** randomising which player occupies the `player_*` slot on every match and setting the label accordingly, so `won` is balanced ~50/50 and the task becomes the real one: two symmetrically-described players, which wins?

### 2. Temporal leakage — the trap that survives code review

Every feature is a running aggregate over a player's career, so it is easy to accidentally include a match that had not yet been played.

Two mechanisms guard against it:

- **The split is temporal, never random.** Train 2000–2019, validate 2020–2022, test 2023–2024. A shuffled split would scatter a single player's timeline across all three sets, letting the model see their future while being scored on their past.
- **Aggregates update per *tournament*, not per match.** Every match of a tournament shares one `tourney_date`, so a row-by-row update would let a quarter-final result inform the features of a semi-final on the "same" date. The feature loop therefore emits all rows for a tournament *first*, and folds that tournament's results into the cumulative history only afterwards.

> This project previously carried a real instance of this bug: the win-streak feature filtered by player with **no date condition**, returning a player's five most recent matches *in the whole dataset* — including matches from the future. It was fixed by replacing per-row dataframe filtering with incrementally-maintained dictionaries, which makes the failure impossible by construction, since a dictionary can only hold what has already been folded into it.

### 3. Cold start — features that are noise exactly when you need them

A debutant's "win rate over the last 12 months" rests on a handful of matches. **Handled by** excluding matches where either player has been on tour under 365 days: fewer rows, but the surviving ones have features that mean what they claim.

---

## Pipeline

```
dataset_tennis/*.csv          25 seasons of raw ATP results
        │
        ├── Dataset_XgBoost.ipynb ────────► features_xgboost.csv   (NaN preserved, one-hot)
        │                                          │
        │                                          ├──► Data_analysis.ipynb    (EDA)
        │                                          └──► XgBoost_model.ipynb    (gradient boosting)
        │
        └── Dataset_Log_Regression.ipynb ──► features.csv          (fully imputed, ordinal)
                                                   │
                                                   └──► Regression_model.ipynb (logistic regression)
```

**Suggested reading order:** `Dataset_XgBoost.ipynb` → `Data_analysis.ipynb` → `XgBoost_model.ipynb` → `Regression_model.ipynb`.

---

## Two datasets, one pipeline

The two dataset notebooks build the same features from the same source but diverge on preprocessing, because the two model families have genuinely different requirements:

| | `Dataset_Log_Regression` (linear) | `Dataset_XgBoost` (trees) |
|---|---|---|
| **Missing values** | Fully imputed — logistic regression cannot fit with `NaN` | **Preserved** — the model learns a default split direction, so "no history" stays informative |
| **Feature scale** | Standardised; the L1/L2 penalty shrinks all coefficients equally, so unscaled features are penalised in proportion to arbitrary units | Irrelevant — splits depend only on rank order |
| **Categoricals** | Ordinal integer codes | One-hot encoded |
| **Tournament round** | Ordinal (F=7 … R128=1) | `round_points` — the actual ATP points at stake, which encodes depth *and* prestige on a meaningful scale |
| **Empty history** | Neutral defaults (`0.5` rates, `0` counts) | `NaN` |

Maintaining two datasets rather than one compromise is deliberate: imputing for the linear model's sake would discard information the tree model can exploit, while leaving `NaN` would make the linear model unfittable.

The imputation strategy in the linear pipeline is distribution-matched rather than mean-filled — **Poisson** draws for event counts, **log-normal** for durations and service points, and a **time-aware running median** (computed only from earlier matches, to avoid leaking future seasons) for the serve breakdown columns.

---

## Feature engineering

~40 features, almost all **differential** — `diff_* = player value − opponent value` — computed strictly from each player's history *before* the match. Differencing halves the matrix width and imposes the symmetry the problem actually has: only the gap between two players matters, not their absolute levels.

| Family | Examples |
|---|---|
| **Elo** | Global Elo, surface-specific Elo — implemented from scratch, zero-sum updates |
| **Serve / return** | Ace rate, double-fault rate, 1st/2nd serve win rates, break points saved & converted |
| **Form** | Win rates over rolling 3- and 12-month windows, and on the current surface |
| **Intensity** | Average match duration, deciding-set and straight-set win rates |
| **Ranking** | Current rank, 6-month trajectory |
| **Fatigue** | Days since last match |
| **Head-to-head** | Overall H2H, surface-specific H2H, record vs top-10 / top-50 opposition |
| **Streak** | Signed run of consecutive wins or losses (last 5 matches) |

Rates are computed as **ratios of summed counts** (total break points saved ÷ total faced) rather than averages of per-match ratios, so each match is weighted by how often the situation actually arose. Numerators and denominators are aligned with a paired `dropna`, so a numerator is never summed over a different set of matches than its denominator.

---

## Modelling decisions worth noting

- **Log loss, not accuracy, drives model selection.** Accuracy collapses a probability into a hard 0/1 decision and cannot distinguish a model predicting 0.51 from one predicting 0.99 on the same match. Log loss penalises confident mistakes — the right behaviour for a probabilistic forecast. Calibration is tracked explicitly via Brier score.

- **Feature selection by permutation importance, not split gain.** Built-in gain is biased toward high-cardinality features and is measured on the *training* set, so it rewards overfitting. Permutation importance is measured on held-out data against the metric actually being optimised. Features are dropped when `mean − 2×std ≤ 0` — a two-sigma interval that still contains zero means the measurement is indistinguishable from noise. Using the spread rather than a fixed "keep the top N" lets the threshold adapt to how noisy each measurement actually was.

- **Early stopping instead of tuning `n_estimators`.** Each of the 1296 grid configurations is fitted with a large budget plus `early_stopping_rounds=50` against validation, and the retained tree count is recorded. Every configuration is thus evaluated at *its own* optimum, so a low learning rate is not penalised for needing more rounds — and the search costs one dimension less.

- **The scaler is fitted on training data only.** `fit_transform` on train, `transform` on validation and test. Fitting on everything would let future seasons' statistics shape the training representation.

**Selected hyperparameters** (XGBoost, by validation log loss): `max_depth=5`, `learning_rate=0.1`, `subsample=0.7`, `colsample_bytree=1.0`, `min_child_weight=5`, `reg_lambda=1`, `n_estimators=108`.

---

## Repository

| File | Purpose |
|---|---|
| `Dataset_XgBoost.ipynb` | Raw results → `features_xgboost.csv` (NaN preserved, one-hot) |
| `Dataset_Log_Regression.ipynb` | Raw results → `features.csv` (fully imputed, ordinal) |
| `Data_analysis.ipynb` | Distributions, target correlations, collinearity |
| `XgBoost_model.ipynb` | Baseline → permutation importance → grid search → final model |
| `Regression_model.ipynb` | L1/L2 sweep over regularisation strength → final model |
| `dataset_tennis/` | Raw ATP CSVs, one per season |
| `histogrammes.png`, `xgboost_correlation_matrix.png` | EDA figures |

`features.csv` and `features_xgboost.csv` are **generated artifacts** and are git-ignored — build them by running the two dataset notebooks.

### Running it

```bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib jupyter

# Feature engineering — required first, produces the CSVs (~25-35 min each)
jupyter nbconvert --to notebook --execute --inplace Dataset_XgBoost.ipynb
jupyter nbconvert --to notebook --execute --inplace Dataset_Log_Regression.ipynb

# Models (the XGBoost grid search is 1296 fits, ~35 min)
jupyter nbconvert --to notebook --execute --inplace XgBoost_model.ipynb
jupyter nbconvert --to notebook --execute --inplace Regression_model.ipynb
```

Paths are relative to the repository root. All randomness is seeded (`seed = 42`); the reported figures reproduce exactly.

---

## Data source and licence

Match data comes from **Jeff Sackmann's [`tennis_atp`](https://github.com/JeffSackmann/tennis_atp) dataset**, which covers ATP tour-level results from 1968 onward. Seasons 2000–2024 are used here.

That dataset is released under **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**. Accordingly, this repository is non-commercial, attributes the original author, and is shared under the same terms. All credit for collecting and maintaining the underlying data belongs to Jeff Sackmann.

Everything else in this repository — feature engineering, Elo implementation, modelling and analysis — is my own work.

---

## Reference

Kovalchik, S. A. (2016). **Searching for the GOAT of tennis win prediction.** *Journal of Quantitative Analysis in Sports*, 12(3), 127–138. [doi:10.1515/jqas-2015-0059](https://doi.org/10.1515/jqas-2015-0059) · [open-access PDF](https://vuir.vu.edu.au/34652/1/jqas-2015-0059.pdf)

Used here as the benchmark for what accuracy is realistically attainable on ATP match prediction, and for the rank-dependence of that accuracy.

---

## Limitations and next steps

Stated plainly, because knowing what a result does *not* show is part of the result:

- **No explicit baseline comparison.** The single most informative missing number is the accuracy of the naive "higher Elo wins" rule on the same test split. Without it, the *marginal* value the learned models add over the heuristic is unquantified. This is the first thing worth adding.
- **The XGBoost test evaluation is accuracy-only.** AUC, log loss and Brier should be computed on the test split for a complete comparison.
- **EDA was run over the full feature matrix**, including validation and test seasons. Decisions taken from it are a mild form of selection on held-out data; the rigorous version restricts exploration to the training split.
- **Calibration is measured but not corrected.** Brier score is reported, but no reliability curve is plotted and no isotonic or Platt scaling is applied.
- **The feature ceiling is the real constraint.** `elo_diff` and `elo_diff_surface` dominate every other feature by a wide margin — the models are, in effect, refined Elo. Meaningful gains would come from point- or set-level data, time-weighted Elo, tournament fatigue, and travel/surface-transition effects, not from further tuning.
