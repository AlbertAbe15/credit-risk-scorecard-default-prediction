# Credit Risk Scorecard & Default Prediction

This project builds a credit risk scorecard that estimates each borrower's
Probability of Default (PD) — the likelihood that a loan will not be repaid
(i.e. becomes Charged Off rather than Fully Paid).

The model is a Weight-of-Evidence (WoE) encoded logistic regression, trained
and evaluated on LendingClub's historical loan data (2007–2012 vintage,
resolved loans only).

## Contents

| File | Description |
|---|---|
| [`script.ipynb`](script.ipynb) | End-to-end notebook: data cleaning, feature engineering, WoE/IV encoding, model training, and evaluation. |
| [`MODEL_DOCUMENTATION.md`](MODEL_DOCUMENTATION.md) | Full methodology writeup — target definition, cleaning rules, WoE/IV logic, train/test setup, hyperparameter grid, and known limitations. Read this first for a step-by-step explanation of the pipeline. |

## Dataset

This repo does not include the raw data (`loan.csv` is ~1.1GB, over GitHub's
file size limit). Download it from Kaggle:

**https://www.kaggle.com/datasets/wordsforthewise/lending-club**

Place the downloaded `loan.csv` in a `Dataset/` folder alongside the notebook
to reproduce the analysis.

## Quick Start

1. Download the dataset from the Kaggle link above into `Dataset/loan.csv`.
2. Open `script.ipynb` and run the cells in order.
3. Refer to `MODEL_DOCUMENTATION.md` for the reasoning behind each step.
