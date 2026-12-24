# CreditLens | Credit Risk Modelling & Portfolio Analysis

**An end-to-end credit risk modelling project using Python, Logistic Regression, and XGBoost to estimate borrower default risk and analyze portfolio-level credit losses.**

---

## 1. Project Overview

CreditLens is an end-to-end credit risk modelling project built using historical LendingClub loan data. The project applies statistical modelling and machine learning techniques to estimate borrower probabilities of default (PD), evaluate predictive performance, and examine portfolio-level credit risk.

The analysis compares Logistic Regression and XGBoost models using two feature configurations to investigate the incremental predictive value of loan grade, sub-grade, and interest rate information.

Beyond model development, the project incorporates probability calibration, loss estimation, risk segmentation, model interpretation, stability analysis, and an illustrative Basel III / OSFI capital analysis.

## 2. Project Objectives

- Develop borrower-level probability of default models.
- Compare Logistic Regression and XGBoost predictive performance.
- Implement chronological training, validation, and out-of-time testing.
- Calibrate predicted default probabilities.
- Estimate expected credit losses using PD, LGD, and EAD assumptions.
- Identify portfolio risk concentrations through borrower segmentation.
- Analyze origination cohorts and historical default patterns.
- Interpret model predictions using feature importance and SHAP.
- Assess score distribution stability using Population Stability Index (PSI).
- Explore illustrative risk-weighted assets and capital requirements.

## 3. Dataset & Methodology

The project uses historical LendingClub loan data containing borrower characteristics, loan attributes, credit history, and repayment outcomes.

The original dataset contained approximately **2.26 million observations and 151 variables**. Following data preparation and outcome filtering, approximately 1.35 million completed loans were retained for modelling.

### Data Preparation

Key preparation steps included:

- Data quality assessment and exploratory analysis.
- Filtering to completed loan outcomes.
- Target variable construction for default classification.
- Leakage prevention by excluding post-origination and outcome-related information from PD predictors.
- Feature engineering and categorical encoding.
- Missing-value imputation and numerical standardization.
- Chronological separation of training, validation, and out-of-time samples.

### Chronological Data Split

| Dataset | Observations | Default Rate |
|---|---:|---:|
| Training | 188,171 | 15.77% |
| Validation | 223,103 | 18.45% |
| Out-of-Time Test | 375,546 | 20.19% |

The out-of-time sample was reserved for final model evaluation.

## 4. Model Development

Four models were developed using two feature configurations.

| Model | Algorithm | Feature Configuration |
|---|---|---|
| Model A | Logistic Regression | Excludes grade, sub-grade, and interest rate |
| Model B | Logistic Regression | Includes grade, sub-grade, and interest rate |
| Model A | XGBoost | Excludes grade, sub-grade, and interest rate |
| Model B | XGBoost | Includes grade, sub-grade, and interest rate |

Model A provides a comparison using borrower and loan characteristics without the three loan pricing and risk-classification variables. Model B evaluates their incremental predictive value.

Class imbalance was addressed through class weighting for Logistic Regression and positive-class weighting for XGBoost.

## 5. Out-of-Time Model Performance

The four models were evaluated on the held-out out-of-time sample using discrimination and probability accuracy metrics.

| Metric | Logistic A | Logistic B | XGBoost A | XGBoost B |
|---|---:|---:|---:|---:|
| ROC-AUC | 0.7231 | 0.7298 | 0.7297 | **0.7338** |
| PR-AUC | 0.4022 | 0.4044 | 0.4084 | **0.4098** |
| Brier Score | 0.1442 | 0.1437 | **0.1432** | 0.1434 |
| Log Loss | 0.4526 | 0.4501 | **0.4483** | 0.4487 |
| KS Statistic | 0.3242 | 0.3353 | 0.3336 | **0.3403** |

### Model Selection

XGBoost B achieved the strongest out-of-time discrimination, with the highest ROC-AUC, PR-AUC, and KS statistic.

XGBoost A achieved slightly better Brier score and log loss, making it the preferred model for the project's expected-loss analysis.

XGBoost A was selected as the primary model, while XGBoost B was retained as a challenger.

## 6. Credit Risk & Portfolio Analysis

### Probability of Default (PD)

Sigmoid calibration was applied using validation predictions and outcomes before evaluating calibrated probabilities on the out-of-time sample.

The selected XGBoost A model produced an average calibrated PD of approximately **18.19%**, compared with an actual out-of-time default rate of 20.19%.

### Loss Given Default (LGD)

A historical LGD proxy was estimated from charged-off loans using original funded amounts and recorded principal recoveries.

The resulting exposure-weighted LGD proxy was approximately **61.88%**.

### Exposure at Default (EAD)

Original funded loan amounts were used as an EAD proxy because reliable exposure-at-default information was unavailable.

### Expected Loss (EL)

Expected losses were estimated using:

**Expected Loss = PD × LGD × EAD**

Using XGBoost A, the portfolio-level analysis produced:

| Measure | Result |
|---|---:|
| Borrowers | 375,546 |
| Total Original Funded Exposure | $5.50 billion |
| Average Calibrated PD | 18.19% |
| Historical LGD Proxy | 61.88% |
| Estimated Expected Loss | **$655.64 million** |
| Expected Loss Rate | 11.92% |

These estimates are illustrative and depend on the historical LGD and original funding assumptions.

### Risk Segmentation

Borrowers were divided into five risk groups based on predicted default probabilities.

The analysis showed that the High and Very High risk groups represented approximately **43.36% of portfolio exposure but accounted for 70.56% of estimated expected losses**.

This demonstrates how borrower-level default probabilities can be aggregated to identify concentrations of credit risk within a lending portfolio.

### Vintage Analysis

Monthly origination cohorts were examined to compare realized default rates, predicted PD, exposure, and expected losses across the 2015 out-of-time sample.

## 7. Model Interpretation & Stability

### Feature Importance

XGBoost feature importance was used to identify influential predictors, with loan term, FICO scores, annual income, installment amounts, and credit utilization-related variables among the important features.

### SHAP Analysis

SHAP values were used to examine feature contributions to individual model predictions and understand how selected borrower characteristics influenced model output.

The analysis explored relationships involving:

- Annual income
- FICO scores
- Debt-to-income ratio
- Monthly installment amounts

These relationships represent model associations rather than causal effects.

### Population Stability Index (PSI)

A PSI of approximately **0.0035** was observed when comparing the calibrated training and out-of-time predicted-risk distributions.

This indicates limited movement in the overall score distribution, although it does not establish continued model accuracy or calibration.

## 8. Basel III / OSFI Illustrative Capital Analysis

An illustrative standardized-approach capital exercise was conducted using a simplified uniform 100% risk-weight assumption.

| Measure | Illustrative Result |
|---|---:|
| Total Exposure | $5.50 billion |
| Assumed Risk Weight | 100% |
| Risk-Weighted Assets | $5.50 billion |
| CET1 Minimum Capital (4.5%) | $247.44 million |
| Tier 1 Minimum Capital (6.0%) | $329.92 million |
| Total Capital Minimum (8.0%) | $439.89 million |
| CET1 Including 2.5% Conservation Buffer | $384.90 million |

This exercise demonstrates the relationship between portfolio exposure, risk-weighted assets, and capital benchmarks.

**The calculations are illustrative, not an actual OSFI regulatory capital assessment.** Regulatory exposure classifications, eligibility criteria, institution-specific requirements, and other adjustments were not fully assessed.

## 9. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | pandas, NumPy |
| Statistical Modelling | scikit-learn, statsmodels |
| Machine Learning | XGBoost |
| Model Interpretation | SHAP |
| Visualization | Matplotlib |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 10. Repository Structure

```text
CreditLens/
│
├── notebooks/
│   ├── Data Audit.ipynb
│   └── Feature Selection.ipynb
│
├── .gitignore
└── README.md
```

## 11. Limitations

Several limitations should be considered:

- Historical LendingClub data may not generalize to other lenders or economic environments.
- Both XGBoost models systematically underestimated realized default rates in the out-of-time sample.
- The LGD estimate is a historical proxy and does not fully incorporate recovery timing or discounting.
- Original funded amounts are used as an EAD proxy rather than actual exposure at default.
- Feature importance and SHAP results identify model associations, not causal relationships.
- The PSI calculation examines score distribution stability rather than complete input-feature or performance stability.
- The Basel III / OSFI capital analysis uses simplified assumptions and is not suitable for regulatory reporting.

## 12. Disclaimer

CreditLens is an educational and portfolio demonstration project. It is not a production credit decision system, lending recommendation, or regulatory capital model. All model estimates and capital calculations should be interpreted in the context of the assumptions and limitations documented above.
