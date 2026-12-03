"""return_audit - small data-quality auditor for return records."""

__version__ = "0.1.0"
REQUIRED_COLUMNS = ("order_id", "amount")


def audit_returns(df):
    """Return a dictionary summarising data-quality problems in ``df``."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    report = {
        "rows": len(df),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_orders": int(df["order_id"].duplicated().sum()),
        "negative_amounts": int((df["amount"] < 0).sum()),
    }
    if "days_since_purchase" in df.columns:
        report["negative_days"] = int((df["days_since_purchase"] < 0).sum())
    return report
