"""Part B (Unit II / CO2): Patsy formulas, statsmodels and a leak-free sklearn Pipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import OUTPUT_DIR, SEED

NUM_COLS = ["amount", "days_since_purchase", "customer_returns"]
CAT_COLS = ["category", "reason"]

# Patsy: standardised numeric * treatment-coded category interaction,
# plus a sum-coded (deviation) contrast for the return reason.
LOGIT_FORMULA = (
    "worn_flag ~ standardize(amount) * C(category, Treatment(reference='shirt'))"
    " + days_since_purchase + C(reason, Sum) + customer_returns"
)
OLS_FORMULA = ("amount ~ C(category) + days_since_purchase + C(reason)"
               " + customer_returns")


def load_model_frame(path: Path) -> pd.DataFrame:
    """Load merged.csv and add the per-customer return count.

    The count only uses order ids (never the label), so it carries no target leakage.
    """
    df = pd.read_csv(path)
    df["customer_returns"] = df.groupby("customer_id")["order_id"].transform("count")
    return df


def fit_patsy_logit(df: pd.DataFrame):
    """Build the design matrix with Patsy and fit a logit with statsmodels."""
    import statsmodels.formula.api as smf
    from patsy import dmatrices

    _, X = dmatrices(LOGIT_FORMULA, data=df, return_type="dataframe")
    print("Design matrix shape:", X.shape)
    print("Columns:", X.columns.tolist())

    model = smf.logit(LOGIT_FORMULA, data=df).fit(disp=False)
    print(model.summary())
    odds = pd.DataFrame({"odds_ratio": np.exp(model.params),
                         "p_value": model.pvalues}).round(3)
    print(odds)
    return model, odds


def fit_ols_with_diagnostics(df: pd.DataFrame) -> dict:
    """OLS on order amount plus heteroscedasticity / autocorrelation / VIF checks."""
    import statsmodels.formula.api as smf
    from patsy import dmatrices
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.stats.stattools import durbin_watson

    res = smf.ols(OLS_FORMULA, data=df).fit()
    lm, lm_p, f_stat, f_p = het_breuschpagan(res.resid, res.model.exog)
    _, X = dmatrices(OLS_FORMULA, data=df, return_type="dataframe")
    vif = {col: float(variance_inflation_factor(X.values, i))
           for i, col in enumerate(X.columns) if col != "Intercept"}
    diag = {"r_squared": float(res.rsquared),
            "breusch_pagan_p": float(lm_p),
            "durbin_watson": float(durbin_watson(res.resid)),
            "max_vif": max(vif.values())}
    print("\nOLS diagnostics:", {k: round(v, 4) for k, v in diag.items()})
    return diag


def build_pipeline() -> Pipeline:
    """Scaling and encoding live INSIDE the pipeline, so they are fitted on train only."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
    return Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


def run_sklearn(df: pd.DataFrame) -> dict:
    X, y = df[NUM_COLS + CAT_COLS], df["worn_flag"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y)

    pipe = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"\n5-fold CV ROC-AUC (train only): {cv_auc.mean():.3f} +/- {cv_auc.std():.3f}")

    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    print("Test confusion matrix:\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, zero_division=0))
    print(f"Test ROC-AUC: {auc:.3f}")
    return {"cv_auc_mean": float(cv_auc.mean()), "test_auc": float(auc)}


def run(out_dir: Path = OUTPUT_DIR) -> dict:
    df = load_model_frame(Path(out_dir) / "merged.csv")
    results = {}
    try:
        _, odds = fit_patsy_logit(df)
        odds.to_csv(Path(out_dir) / "logit_odds_ratios.csv")
    except Exception as exc:  # separation / singular matrix on unlucky data
        print("WARNING: logit did not converge cleanly:", exc)
    results["ols"] = fit_ols_with_diagnostics(df)
    results["sklearn"] = run_sklearn(df)
    return results
