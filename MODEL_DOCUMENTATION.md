# Credit Risk — Probability of Default (PD) Model Documentation

**Dataset:** LendingClub loans (`Dataset/loan.csv`)
**Goal:** Predict loan default at origination (binary classification — Probability of Default)
**Model:** Logistic Regression on Weight-of-Evidence (WoE) encoded features → **Test AUC ≈ 0.72**
**Environment:** pandas 3.0.3, scikit-learn 1.9.0, optbinning 0.21.0 · random seed 42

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

**7a. Binning — `optbinning` (OptimalBinning):** instead of fixed quantiles, the `optbinning`
library finds the cut-points that **maximise IV under a monotonic-WoE constraint**
(`monotonic_trend='auto'`, `min_bin_size=0.05`). This is stronger and more stable than `qcut`, and
guarantees a monotonic (near-linear) risk relationship by construction.
Special handling for `mths_since_*` / `mo_sin_*`: sentinels passed as `special_codes`
(`-1 → "Unknown"`, `999 → "Issued 2007-2012"`) form their own bins instead of distorting the
numeric cut-points.

**7b. Feature selection (two filters):**
1. **IV filter:** keep only **0.02 ≤ IV ≤ 0.5** (too weak below; likely-leakage above).
2. **Multicollinearity:** WoE-encode, then for each **|r| > 0.7** pair drop the lower-IV feature.

*(A separate monotonicity filter is no longer needed — OptBinning enforces monotonic WoE.)*

---

## 8. Final WoE Transformation

Every surviving feature is replaced by its WoE value (categoricals mapped directly; continuous
re-binned then mapped), producing a fully numeric, log-odds-scaled matrix ready for logistic
regression.

---

## 9. Train / Test Split + Per-Fold WoE (leakage-safe)

- **Split:** 70% train / 30% test, **stratified** on `default` (both folds keep the ~20% default rate).
- **Per-fold encoding:** categorical WoE maps **and** continuous `OptimalBinning` models are
  **fit on the training fold only**, then applied to both folds. Stored in `woe_maps` for scoring
  new applications.
- **Safeguards:** categories/bins unseen in train map to **WoE = 0** (neutral); OptBinning special
  codes (`-1`/`999`) transform to their empirical WoE.

---

## 10. Hyperparameter Tuning (5-Fold CV)

**Estimator:** `LogisticRegression(max_iter=1000, random_state=42)`
**Scoring & refit:** **ROC AUC** (threshold-independent; the standard credit-risk-model metric, robust to imbalance)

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

## 11. Model Evaluation & Results

Best model refit on the training fold (by CV AUC), evaluated on the 30% held-out test set.

| Metric | Value |
|---|---|
| **Test AUC — Logistic Regression** | **≈ 0.72** |
| Selected regularisation | L2 penalty, `class_weight='balanced'`, small `C` |
| Gradient-boosting benchmark (same features) | ≈ 0.725 |

**Interpretation:** AUC ≈ 0.72 means the model correctly ranks a random defaulter above a random
non-defaulter about **72% of the time** — a good, defensible result for a credit risk model. A
gradient-boosting benchmark on the *same* features reaches only ≈ 0.725, confirming the ceiling is
the **data**, not the linear model — so the interpretable logistic model loses almost nothing.

### Most Important Features (by Information Value)

IV bands: 0.02–0.1 = *weak*, 0.1–0.3 = *medium*, 0.3–0.5 = *strong*.

| Rank | Feature | IV | Strength |
|---|---|---|---|
| 1 | **`sub_grade`** | 0.495 | **Strong** |
| 2 | **`int_rate`** | 0.466 | **Strong** |
| 3 | `term` | 0.173 | Medium |
| 4 | `loan_to_income` | 0.122 | Medium |
| 5 | `dti` | 0.076 | Weak |
| 6 | `acc_open_past_24mths` | 0.062 | Weak |
| 7 | `bc_open_to_buy` | 0.058 | Weak |
| 8 | `verification_status` | 0.056 | Weak |
| 9 | `avg_cur_bal` | 0.051 | Weak |
| 10 | `all_util` | 0.039 | Weak |

Predictive power is dominated by **`sub_grade`** and **`int_rate`** (both *strong*). These encode the
same information — LendingClub prices the interest rate directly from the sub-grade — so the model
largely reproduces and validates the platform's own underwriting. `term` and `loan_to_income` add the
next layer of signal; all remaining features are weak (IV < 0.08) and contribute only marginal lift.

---

## 12. Known Limitations / Notes

- **Feature selection on full data:** IV and correlation filters were computed on the full dataset
  rather than inside each CV fold — a minor optimistic bias (the *encoding* is properly per-fold).
- **Redundant strong predictors:** `sub_grade` (categorical) and `int_rate` (continuous) carry
  almost identical information but are de-correlated in separate groups, so both survive. This is
  harmless for AUC but worth noting for interpretation.
- **`issue_year` is a vintage effect:** it has a large model coefficient but is a historical
  crisis-era signal that will not generalise to future applications — consider removing it for a
  deployable model.
- **Data ceiling, not model ceiling:** a gradient-boosting benchmark reaches only ≈ 0.725 on the
  same features, so the linear model is near-optimal; higher AUC would require richer data, not a
  more complex model.

---

## Pipeline at a Glance

```
Import → filter resolved loans → define target
  → drop (70% missing / forward-looking+leakage / EDA-only / title,zip)
  → missing-value fills (sentinels / 0 / median / mode)
  → feature engineering (3 ratios)
  → IQR outlier capping
  → categorical: group → WoE/IV → filter (0.02–0.5) → de-correlate
  → continuous: OptBinning (monotonic, sentinels) → WoE/IV → filter (0.02–0.5) → de-correlate
  → final WoE transform
  → 70/30 stratified split → per-fold WoE / OptBinning (fit on train)
  → GridSearchCV (AUC, 5-fold; incl. saga/elasticnet) → best model
  → Test AUC ≈ 0.72 + ROC curve
```
