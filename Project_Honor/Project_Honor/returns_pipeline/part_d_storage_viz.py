"""Part D (Unit IV / CO3): structured arrays, @njit kernels, memmap, HDF5, plots."""
from __future__ import annotations

import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")  # headless-safe: figures are saved, never shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from numba import njit, prange

from .config import OUTPUT_DIR

REC_TYPE = np.dtype([
    ("order_id", "i4"),
    ("customer_id", "i4"),
    ("amount", "f8"),
    ("days", "i4"),
    ("worn", "i1"),
])


def build_records(df: pd.DataFrame) -> np.ndarray:
    """DataFrame -> NumPy structured array (compact, typed, memmap-able)."""
    rec = np.zeros(len(df), dtype=REC_TYPE)
    rec["order_id"] = df["order_id"].to_numpy()
    rec["customer_id"] = df["customer_id"].to_numpy()
    rec["amount"] = df["amount"].to_numpy()
    rec["days"] = df["days_since_purchase"].to_numpy()
    rec["worn"] = df["worn_flag"].to_numpy()
    return rec


def memmap_roundtrip(records: np.ndarray, path: Path) -> None:
    mm = np.memmap(path, dtype=REC_TYPE, mode="w+", shape=(len(records),))
    mm[:] = records[:]
    mm.flush()
    del mm
    mm_read = np.memmap(path, dtype=REC_TYPE, mode="r", shape=(len(records),))
    assert np.array_equal(mm_read["amount"], records["amount"]), "memmap mismatch"
    print("Memmap OK | first amount:", mm_read["amount"][0])


def hdf5_roundtrip(records: np.ndarray, scores: np.ndarray, path: Path) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("returns", data=records, compression="gzip")
        f.create_dataset("risk_scores", data=scores)
        f["returns"].attrs["description"] = "Return records, assignment 23"
    with h5py.File(path, "r") as f:
        print("HDF5 datasets:", list(f.keys()), "| rows:", f["returns"].shape)
        first_ten = f["returns"][:10]  # partial read, nothing else loaded
        assert first_ten["order_id"][0] == records["order_id"][0]


@njit(parallel=True)
def cost_curve(score, truth, thresholds, cost_fn, cost_fp):
    """Total misclassification cost per threshold (parallel over thresholds)."""
    out = np.zeros(len(thresholds))
    for i in prange(len(thresholds)):
        total = 0.0
        for j in range(len(score)):
            flagged = score[j] >= thresholds[i]
            if truth[j] == 1 and not flagged:
                total += cost_fn
            elif truth[j] == 0 and flagged:
                total += cost_fp
        out[i] = total
    return out


def cost_curve_numpy(score, truth, thresholds, cost_fn, cost_fp):
    """Pure-NumPy broadcasting reference used to verify and benchmark the kernel."""
    flagged = score[None, :] >= thresholds[:, None]
    missed = (truth == 1)[None, :] & ~flagged
    false_alarm = (truth == 0)[None, :] & flagged
    return missed.sum(axis=1) * cost_fn + false_alarm.sum(axis=1) * cost_fp


def _benchmark(score, truth, thresholds):
    cost_curve(score, truth, thresholds, 500.0, 100.0)  # warm-up = JIT compile
    t0 = time.perf_counter()
    for _ in range(50):
        a = cost_curve(score, truth, thresholds, 500.0, 100.0)
    t_numba = (time.perf_counter() - t0) / 50
    t0 = time.perf_counter()
    for _ in range(50):
        b = cost_curve_numpy(score, truth, thresholds, 500.0, 100.0)
    t_numpy = (time.perf_counter() - t0) / 50
    assert np.allclose(a, b), "numba and numpy cost curves disagree"
    print(f"Benchmark per call -> numba @njit(parallel): {t_numba*1e6:.0f} us | "
          f"numpy broadcasting: {t_numpy*1e6:.0f} us (results identical)")


def run(df: pd.DataFrame, scores: np.ndarray, out_dir: Path = OUTPUT_DIR) -> dict:
    out_dir = Path(out_dir)
    records = build_records(df)
    print("Structured array rows:", len(records))
    print(records[:3])

    memmap_roundtrip(records, out_dir / "returns.dat")
    hdf5_roundtrip(records, scores, out_dir / "returns.h5")

    ret_score = (df["days_since_purchase"].to_numpy() / 45.0) * 0.5 + \
                (df["amount"].to_numpy() / df["amount"].max()) * 0.5
    truth = df["worn_flag"].to_numpy().astype(np.int64)
    thresholds = np.linspace(0, 1, 50)

    costs = cost_curve(ret_score, truth, thresholds, 500.0, 100.0)
    best = float(thresholds[np.argmin(costs)])
    print("Best threshold:", round(best, 3), "| min cost:", float(costs.min()))
    _benchmark(ret_score, truth, thresholds)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].plot(thresholds, costs)
    axes[0, 0].axvline(best, color="red", linestyle="--", label=f"best = {best:.2f}")
    axes[0, 0].set(title="Cost vs threshold", xlabel="Threshold", ylabel="Total cost")
    axes[0, 0].legend()
    sns.histplot(df["days_since_purchase"], bins=20, ax=axes[0, 1])
    axes[0, 1].set(title="Days before return")
    sns.barplot(data=df, x="category", y="worn_flag", ax=axes[1, 0])
    axes[1, 0].set(title="Worn rate by category", ylabel="Worn rate")
    sns.heatmap(pd.crosstab(df["category"], df["reason"]), annot=True, fmt="d",
                cmap="Blues", ax=axes[1, 1])
    axes[1, 1].set(title="Returns: category x reason")
    fig.tight_layout()
    fig.savefig(out_dir / "part_d_plots.png", dpi=150)
    plt.close(fig)
    print("Saved", out_dir / "part_d_plots.png")
    return {"best_threshold": best}
