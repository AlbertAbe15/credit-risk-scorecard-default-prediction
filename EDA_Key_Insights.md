# Credit Risk EDA — Key Insights
**Dataset:** LendingClub `loan.csv` | **Closed loans analysed:** 1,332,021 | **Overall default rate: 21.6%**

> **Definition used:** *Default = Charged Off + Default + Late (16-30 days) + Late (31-120 days)*  
> Current and In Grace Period loans were excluded (outcome not yet known).

---

## 1. Dataset Overview

| Metric | Value |
|---|---|
| Total rows in file | 2,260,668 |
| Closed loans (usable for modelling) | 1,332,021 |
| Non-default | 1,043,940 (78.4%) |
| Default | 288,081 (21.6%) |
| Features | 145 columns |
| Key missing value | `emp_length` 5.8% |

The class imbalance (~4:1) is moderate — SMOTE, class-weight adjustment, or threshold tuning will be needed during modelling.

---

## 2. Most Discriminating Feature: Interest Rate / Grade

**Interest rate and loan grade are the single strongest predictors of default.**

| Interest Rate Band | Default Rate |
|---|---|
| < 8% | 6.6% |
| 8–12% | 14.8% |
| 12–16% | 23.1% |
| 16–20% | 33.3% |
| > 20% | 42.8% |

| Grade | Default Rate |
|---|---|
| A | 6.7% |
| B | 14.7% |
| C | 24.3% |
| D | 32.4% |
| E | 40.2% |
| F | 46.7% |
| G | 51.4% |

**Insight:** Grade G loans default more than half the time. The monotonic relationship from A→G makes `grade` / `sub_grade` extremely valuable scorecard features. However, because the lender itself assigns the grade using the interest rate, these two features are strongly collinear — use one or the other, not both, to avoid data leakage in a scorecard.

---

## 3. Loan Term Matters

- **36-month loans:** 17.4% default rate  
- **60-month loans:** 34.8% default rate (2× higher)

Longer-term loans carry substantially more risk, likely because borrowers are committing to a longer obligation at higher total interest, and economic conditions can change over the horizon.

---

## 4. Debt-to-Income Ratio (DTI) — Monotonic Risk Driver

| DTI Range | Default Rate |
|---|---|
| 0–10 | 16.4% |
| 10–20 | 19.4% |
| 20–30 | 24.7% |
| 30–40 | 31.2% |
| 40+ | 38.0% |

**Insight:** DTI is a clean, monotonic predictor — ideal for Weight of Evidence (WoE) binning in a traditional scorecard. Borrowers with DTI > 30 are at more than double the risk of those with DTI < 10.

---

## 5. Annual Income — Inverse Relationship

- Non-default median income: **$65,000**  
- Default median income: **$60,000** (−7.7%)

The relationship is not as dramatic as DTI, but higher income is consistently associated with lower default. Income should be used in combination with DTI rather than standalone.

---

## 6. Loan Amount — Higher Amounts, Higher Risk

| Loan Amount | Default Rate |
|---|---|
| < $5k | 17.2% |
| $5–10k | 18.6% |
| $10–20k | 23.2% |
| $20–30k | 24.9% |
| $30–40k | 27.2% |

Larger loans amplify loss given default (LGD) in addition to having higher PD — double exposure to portfolio losses.

---

## 7. Loan Purpose

| Purpose | Default Rate |
|---|---|
| Small Business | **31.8%** ← highest |
| Moving | 25.2% |
| Medical | 23.9% |
| Debt Consolidation | 22.8% |
| Credit Card | 18.4% |
| Car | 16.1% |
| Wedding | **12.4%** ← lowest |

**Insight:** Small business loans are the riskiest purpose category — likely because business cash flows are more volatile. Credit card and car loans are lower risk, possibly because borrowers have clearer repayment plans. This feature should be included in the model with WoE encoding.

---

## 8. Home Ownership

| Ownership | Default Rate |
|---|---|
| RENT | 25.0% |
| OWN | 22.5% |
| MORTGAGE | 18.7% |

Mortgage holders have the lowest default rate — they have an existing demonstrated credit commitment and likely more financial stability. Renters carry the highest risk in this group.

---

## 9. Verification Status — Counterintuitive Finding

| Verification Status | Default Rate |
|---|---|
| Verified | 25.4% |
| Source Verified | 22.8% |
| Not Verified | 16.2% |

**Insight:** Verified borrowers default *more* than unverified ones. This is a well-known paradox in LendingClub data — the platform tends to verify income for higher-risk applicants who would otherwise not be approved. This means `verification_status` should be used carefully; it reflects lender selection bias more than borrower quality.

---

## 10. Employment Length — Low Discriminative Power

Employment length ranges from 20.4% (10+ years) to 22.4% (< 1 year) — only a ~2pp spread. This feature adds minimal standalone predictive power but may interact usefully with income and loan amount.

---

## 11. Correlation Highlights (Pearson with Default)

| Feature | Correlation |
|---|---|
| int_rate | +0.17 (strongest positive) |
| dti | +0.10 |
| delinq_2yrs | +0.06 |
| inq_last_6mths | +0.05 |
| annual_inc | −0.08 (strongest negative) |
| total_acc | −0.05 |

Linear correlations are modest because default is a binary outcome — tree-based models and WoE binning will capture non-linear effects better.

---

## 12. Grade × Loan Amount Interaction

The heatmap (Fig 5) shows that within each grade, higher loan amounts compound risk. The worst cell is Grade G with $30–40k loans (>55% default rate), while Grade A with small loans sits below 5%. This interaction should be considered for feature engineering.

---

## 13. Data Quality Notes

- `emp_length`: 5.8% missing — impute or add a "Missing" category
- `revol_util`: 0.07% missing — impute with median
- `dti`: 0.03% missing — impute with median
- `annual_inc`: extreme outliers (cap at 99th percentile for modelling)

---

## 14. Recommended Features for Scorecard

Priority features based on EDA:

1. `int_rate` / `sub_grade` — most discriminating (pick one to avoid collinearity)
2. `dti` — monotonic, clean WoE structure
3. `term` — 60-month 2× riskier than 36-month
4. `loan_amnt` — monotonic risk gradient
5. `annual_inc` — inverse relationship with default
6. `purpose` — meaningful variation across categories
7. `home_ownership` — mortgage holders lowest risk
8. `revol_util` — revolving credit burden
9. `inq_last_6mths` — recent credit-seeking behaviour
10. `delinq_2yrs` — historical delinquency signal

> **Note:** Avoid `loan_status`-derived features and post-origination payment features (e.g., `total_pymnt`, `recoveries`) — these cause target leakage.

---

*Generated by exploratory analysis on 2026-06-23*
