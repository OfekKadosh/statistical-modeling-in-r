# Statistical Modeling in R

Three regression projects in R, from classic linear models to regularization, splines, quantile regression and mixed-effects models. Every model is evaluated on a held-out test set (80/20 split, fixed seed).

| Script | Dataset | Methods |
|---|---|---|
| `01_pbc_linear_regression.R` | Mayo Clinic PBC (312 patients) | Missing-value analysis, multiple linear regression, ANOVA (Type I and partial F-tests), interaction terms, assumption checks (Breusch–Pagan, Shapiro–Wilk, Q-Q, LOESS), square-root transformation, RMSE/MAE/MAPE comparison |
| `02_crab_age_regularization.R` | Crab Age Prediction (3,893 crabs) | Degree-3 polynomial regression, Ridge and Lasso with cross-validated λ, stepwise selection (AIC), best-subset selection (BIC), model comparison |
| `03_splines_quantile_mixed_models.R` | Boston Housing, mtcars, Pastes | Natural splines (knots vs. df), polynomial vs. linear baseline, quantile regression (τ = 0.25/0.5/0.75), linear mixed-effects model with random intercepts |

## Highlights
- **Model selection:** best-subset selection (BIC) gave the lowest test error for crab age (MSE 4.33), using 12 of 23 terms, about half of the full model.
- **Non-linear effects:** a natural spline with chosen knots beat polynomial and linear models on house prices (test RMSE 7.09 vs. 7.55 for linear regression).
- **Beyond the mean:** quantile regression at the 25th, 50th and 75th percentiles compares how cylinders, horsepower and weight relate to fuel economy across the distribution, not just on average.

## Tools
R · ggplot2 · glmnet · leaps · splines · quantreg · lme4 / lmerTest · lmtest

## Data
Boston (`MASS`), mtcars (base R) and Pastes (`lme4`) load from R packages. PBC is the Mayo Clinic primary biliary cirrhosis trial data (also in the `survival` package), and Crab Age Prediction is available on Kaggle. Save them as `PBC_dataset.csv` and `CrabAgePrediction.csv` in the working directory.

*Code comments are in Hebrew. Coursework, Ben-Gurion University (2026).*
