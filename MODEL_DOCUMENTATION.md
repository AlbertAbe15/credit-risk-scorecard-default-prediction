# Credit Risk Scorecard — Full Methodology Documentation

**Dataset:** LendingClub loans (`Dataset/loan.csv`)
**Goal:** Predict loan default at origination (binary classification / scorecard)
**Model:** Logistic Regression on Weight-of-Evidence (WoE) encoded features
**Environment:** pandas 3.0.3, scikit-learn 1.9.0 · random seed 42

> *EDA is excluded from this document by request. This covers data import → model evaluation.*

---

## 1. Data Import & Target Definition

- Load `loan.csv` (~2.26M loans, 145 columns).
- **Restrict to resolved loans only:** keep `loan_status ∈ {Fully Paid, Charged Off}`
  (1,303,607 rows). In-progress loans are excluded because their outcome is unknown.
- **Target:** `default = 1` if `Charged Off`, else `0` (Fully Paid).
  - `1 = DEFAULT` — minority class (~20% of loans)
  - `0 = non-default` — majority class

---

## 2. Data Cleaning — Column Removal

| Rule | Reason |
|---|---|
| Drop columns ≥ **70% missing** | Too sparse to impute reliably |
| Drop **forward-looking / post-origination** columns | Not known at application time → data leakage. Includes `total_pymnt`, `total_rec_prncp`, `recoveries`, `last_pymnt_*`, `out_prncp`, `funded_amnt*`, and **`debt_settlement_flag`** (settlement only happens *after* default) |
| Drop **EDA-only** columns | Visualisation artefacts: `*_band` bins, `emp_length_clean` (duplicate of `emp_length`) |
| Drop `title`, `zip_code` | `title` is free text; `zip_code` is redundant with `addr_state` |

---

## 3. Missing-Value Handling

Loans were issued **2007–2012**; missingness is filled with values that encode *why* it is absent.
No separate flag columns are created.

| Column group | Fill | Rationale |
|---|---|---|
| `mths_since_last_delinq`, `mths_since_rcnt_il`, `mths_since_recent_inq`, `mths_since_recent_revol_delinq` | **-1** | No recent event of that type |
| `mo_sin_old_il_acct`, `mo_sin_old_rev_tl_op`, `mo_sin_rcnt_rev_tl_op`, `mo_sin_rcnt_tl` | **999** | Old-vintage account (pre-dates recent window) |
| `mths_since_recent_bc` | **-1** if `num_bc_tl == 0`, else **999** | No bankcard vs. old vintage |
| Installment / tradeline counts (`il_util`, `open_il_*`, `num_tl_*`, `mort_acc`, …) | **0** | Borrower has none of that account type |
| Remaining numeric (< 5% missing) | **Median** | Robust to skew |
| Remaining categorical (< 5% missing) | **Mode** / `"Unknown"` | Retains the column |

---

## 4. Feature Engineering

Three ratio features capturing financial stress; source columns dropped afterwards.

| New feature | Formula |
|---|---|
| `monthly_payment_burden` | `installment / (annual_inc / 12)` |
| `total_debt_to_credit_limit` | `tot_cur_bal / tot_hi_cred_lim` |
| `delinquency_density` | `delinq_2yrs / total_acc` |

Division-by-zero guarded with `NaN`/`0` handling.

---

## 5. Outlier Handling — IQR Capping

Winsorise skewed columns at **Q1 − 1.5·IQR** (lower) and **Q3 + 1.5·IQR** (upper).
Applied to: `total_coll_amt`, `total_rev_hi_lim`, `max_bal_bc`, `revol_bal`, `total_bal_il`,
`avg_cur_bal`. Capping (not dropping) retains every row while limiting distortion.

---

## 6. Categorical Encoding — WoE / IV

**6a. Grouping high-cardinality columns into risk bands** (`purpose`, `addr_state`):
- Sort categories by default rate; iterate **5 → 4 → 3** bins.
- Accept the first split where every bin has ≥ **5%** of records **and** IV ≥ 0.02; else drop.
- `addr_state`: states < 1% of data first merged into `"Other"`.

**6b. WoE / IV computation** (Laplace-smoothed, `eps = 0.5`):

```
WoE_i = ln( (Events_i / ΣEvents) / (NonEvents_i / ΣNonEvents) )     [Events = defaults]
IV    = Σ (dist_events_i − dist_nonevents_i) × WoE_i
```

**6c. Feature selection:**
- **IV filter:** keep only **0.02 ≤ IV ≤ 0.5** (below = too weak; above = suspiciously strong / likely leakage).
- **Multicollinearity:** WoE-encode each feature, compute Pearson correlation; for each pair with
  **|r| > 0.7**, drop the lower-IV feature.

---

## 7. Continuous Encoding — WoE / IV

**7a. Binning:** quantile binning into **4 bins** (`qcut`).
Special handling for `mths_since_*` / `mo_sin_*`: sentinels split out as their own categories
(`-1 → "Unknown"`, `999 → "Issued 2007-2012"`) **before** binning the genuine values.

**7b. Feature selection (three filters):**
1. **IV filter:** keep only **0.02 ≤ IV ≤ 0.5**.
2. **Monotonicity filter:** drop features whose WoE is **non-monotonic** across ordered bins
   (we want a near-linear risk relationship for logistic regression). Sentinel bins are excluded
   from the trend check.
3. **Multicollinearity:** same **|r| > 0.7** → drop lower-IV rule.

---

## 8. Final WoE Transformation

Every surviving feature is replaced by its WoE value (categoricals mapped directly; continuous
re-binned then mapped), producing a fully numeric, log-odds-scaled matrix ready for logistic
regression.

---

## 9. Train / Test Split + Per-Fold WoE (leakage-safe)

- **Split:** 70% train / 30% test, **stratified** on `default` (both folds keep the ~20% default rate).
- **Per-fold encoding:** WoE maps **and** quantile bin edges are **fit on the training fold only**,
  then applied to both folds. Stored in `woe_maps` for scoring new applications.
- **Safeguards:** continuous bin edges use ±inf outer bounds (test values beyond train range still
  bin); categories/bins unseen in train map to **WoE = 0** (neutral).

---

## 10. Hyperparameter Tuning (5-Fold CV)

**Estimator:** `LogisticRegression(max_iter=1000, random_state=42)`
**Scoring & refit:** **ROC AUC** (threshold-independent; the standard scorecard metric, robust to imbalance)

**Grid:**

| Solver | Penalty | C | class_weight | l1_ratio |
|---|---|---|---|---|
| `lbfgs` | l2 | 0.001, 0.01, 0.1, 1 | None, balanced | — |
| `liblinear` | l1, l2 | " | " | — |
| `newton-cholesky` | l2 | " | " | — |
| `saga` | l1, l2 | " | " | — |
| `saga` | **elasticnet** | " | " | 0.25, 0.5, 0.75 |

*(`elasticnet` requires the `saga` solver — added specifically to test it.)*

---

## 11. Model Evaluation

- Refit best model (by CV AUC) on full training fold.
- Report **Test AUC** via `roc_auc_score` on `predict_proba`.
- Plot the **ROC curve** on the test set.

### ⚠️ Metrics — pending re-run with current configuration

The last executed run produced **Test AUC ≈ 0.75**, but under the **previous** configuration
(it still included the leakage feature `debt_settlement_flag`, and refit on F1 rather than AUC).
Those numbers are **stale**. The current pipeline differs in three ways:

1. `debt_settlement_flag` removed → honest AUC expected to be **slightly lower**.
2. Scoring/refit changed to **AUC**.
3. `saga` + **elasticnet** added to the grid.

| Metric | Value |
|---|---|
| Best CV AUC | *re-run required* |
| Best hyperparameters | *re-run required* |
| Test AUC | *re-run required* |

*(Reference — earlier leaky config: best `lbfgs, l2, C=0.01, class_weight=balanced`, Test AUC 0.7506.)*

---

## 12. Known Limitations / Notes

- **Feature selection on full data:** IV and correlation filters were computed on the full dataset
  rather than inside each CV fold — a minor optimistic bias (the *encoding* is properly per-fold).
- **Aggressive filtering may cost AUC:** the monotonicity drop and the IV ≤ 0.5 cap can discard
  genuinely useful predictors (e.g. `int_rate`, `sub_grade`). Optimal/monotonic binning would let
  these be kept rather than dropped.
- **Linear-model ceiling:** logistic regression cannot capture interactions; a gradient-boosting
  benchmark would quantify the gap.

---

## Pipeline at a Glance

```
Import → filter resolved loans → define target
  → drop (70% missing / forward-looking+leakage / EDA-only / title,zip)
  → missing-value fills (sentinels / 0 / median / mode)
  → feature engineering (3 ratios)
  → IQR outlier capping
  → categorical: group → WoE/IV → filter (0.02–0.5) → de-correlate
  → continuous: bin(4, sentinels) → WoE/IV → filter (0.02–0.5) → monotonic → de-correlate
  → final WoE transform
  → 70/30 stratified split → per-fold WoE
  → GridSearchCV (AUC, 5-fold) → best model
  → Test AUC + ROC curve
```
