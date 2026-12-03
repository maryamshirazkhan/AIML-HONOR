"""Part A (Unit I / CO1): OOP, exceptions, file I/O and Pandas wrangling.

* Abstract base class + concrete subclasses + factory for RMA (return) requests
* Custom exceptions
* File I/O with explicit error handling
* Relational joins, method-chained transformations, GroupBy and reshaping
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (CATEGORIES, GRADES, GRADE_PROBS, N_ORDERS, N_RETURNS,
                     REASONS, SEED, ensure_output_dir)


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class ReturnWindowExpiredError(Exception):
    """Raised when an item is returned after the allowed number of days."""


class InvalidReturnError(ValueError):
    """Raised for malformed return requests (negative days, unknown reason)."""


# --------------------------------------------------------------------------- #
# Class hierarchy + factory
# --------------------------------------------------------------------------- #
class BaseRMA(ABC):
    """Abstract Return Merchandise Authorisation.

    Concrete subclasses declare their ``reason`` and ``window_days``.
    Subclasses register themselves automatically, so ``BaseRMA.create``
    works as a factory without any if/else chain.
    """

    reason: str = ""
    _registry: dict[str, type["BaseRMA"]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        reason = cls.__dict__.get("reason")
        if reason:
            BaseRMA._registry[reason] = cls

    def __init__(self, order_id: int, days_since_purchase: int):
        if days_since_purchase < 0:
            raise InvalidReturnError(
                f"Order {order_id}: days_since_purchase cannot be negative")
        self.order_id = order_id
        self.days_since_purchase = days_since_purchase

    @property
    @abstractmethod
    def window_days(self) -> int:
        """Number of days after purchase in which this return is accepted."""

    def validate(self) -> bool:
        if self.days_since_purchase > self.window_days:
            raise ReturnWindowExpiredError(
                f"Order {self.order_id}: {self.days_since_purchase} days since "
                f"purchase, limit for '{self.reason}' returns is {self.window_days}")
        return True

    @classmethod
    def create(cls, order_id: int, days_since_purchase: int, reason: str) -> "BaseRMA":
        """Factory: build the right subclass from a reason string."""
        try:
            subclass = cls._registry[reason]
        except KeyError:
            raise InvalidReturnError(f"Unknown return reason: {reason!r}") from None
        return subclass(order_id, days_since_purchase)

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(order_id={self.order_id}, "
                f"days={self.days_since_purchase}, window={self.window_days})")


class SizeRMA(BaseRMA):
    reason = "size"
    window_days = 30


class ChangedMindRMA(BaseRMA):
    reason = "changed_mind"
    window_days = 30


class DefectRMA(BaseRMA):
    """Defective items get a longer window than ordinary returns."""
    reason = "defect"
    window_days = 45


# --------------------------------------------------------------------------- #
# Data generation and file I/O
# --------------------------------------------------------------------------- #
def generate_datasets(seed: int = SEED):
    """Create the synthetic orders / returns / inspection tables."""
    rng = np.random.default_rng(seed)
    n = N_ORDERS
    orders = pd.DataFrame({
        "order_id": range(n),
        "customer_id": rng.integers(1, 200, n),
        "category": rng.choice(CATEGORIES, n),
        "amount": rng.uniform(500, 5000, n).round(2),
    })
    returns = pd.DataFrame({
        "order_id": rng.choice(n, N_RETURNS, replace=False),
        "days_since_purchase": rng.integers(1, 45, N_RETURNS),
        "reason": rng.choice(REASONS, N_RETURNS),
    })
    inspection = pd.DataFrame({
        "order_id": returns["order_id"],
        "grade": rng.choice(GRADES, N_RETURNS, p=GRADE_PROBS),
    })
    return orders, returns, inspection


def save_returns(returns: pd.DataFrame, path: Path) -> None:
    with open(path, "w", newline="") as handle:
        returns.to_csv(handle, index=False)


def load_returns(path: Path) -> pd.DataFrame:
    """Read the returns CSV, turning low-level errors into clear messages."""
    try:
        with open(path, "r") as handle:
            return pd.read_csv(handle)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{path} not found - run save_returns() first") from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{path} is empty") from exc


# --------------------------------------------------------------------------- #
# Wrangling
# --------------------------------------------------------------------------- #
def expired_order_ids(df: pd.DataFrame) -> set:
    """Return order ids whose return request breaks the window rule."""
    expired = set()
    for row in df.itertuples(index=False):
        try:
            BaseRMA.create(row.order_id, row.days_since_purchase, row.reason).validate()
        except ReturnWindowExpiredError:
            expired.add(row.order_id)
    return expired


def _flag_late(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(is_late=df["order_id"].isin(expired_order_ids(df)))


def build_merged(orders: pd.DataFrame, returns: pd.DataFrame,
                 inspection: pd.DataFrame) -> pd.DataFrame:
    """Join the three tables with one method chain."""
    return (
        orders
        .merge(returns, on="order_id", how="inner", validate="one_to_one")
        .merge(inspection, on="order_id", how="left", validate="one_to_one")
        .assign(worn_flag=lambda d: (d["grade"] == "C").astype(int))
        .pipe(_flag_late)
    )


def worn_rate_by_category(merged: pd.DataFrame) -> pd.Series:
    return merged.groupby("category")["worn_flag"].mean().rename("worn_rate")


def reshape_worn_rate(merged: pd.DataFrame):
    """Wide (pivot) and long (melt) views of worn rate by category x reason."""
    wide = merged.pivot_table(index="category", columns="reason",
                              values="worn_flag", aggfunc="mean")
    long = wide.reset_index().melt(id_vars="category", var_name="reason",
                                   value_name="worn_rate")
    return wide, long


def run(out_dir: Path | None = None) -> pd.DataFrame:
    out_dir = ensure_output_dir(out_dir) if out_dir else ensure_output_dir()
    orders, returns, inspection = generate_datasets()

    returns_csv = out_dir / "returns.csv"
    save_returns(returns, returns_csv)
    returns = load_returns(returns_csv)
    print("returns.csv loaded, rows:", len(returns))

    merged = build_merged(orders, returns, inspection)
    n_late = int(merged["is_late"].sum())
    print(f"Merged rows: {len(merged)} | rejected (outside return window): {n_late}")
    print("\nWorn rate by category:")
    print(worn_rate_by_category(merged).round(3))

    wide, long = reshape_worn_rate(merged)
    print("\nWorn rate, category x reason (pivot):")
    print(wide.round(3))
    print("Long-format rows:", len(long))

    merged.to_csv(out_dir / "merged.csv", index=False)
    print("Saved", out_dir / "merged.csv")
    return merged
