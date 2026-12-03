"""Part C (Unit III / CO3): ndarray strides, broadcasting, ufunc methods, Numba ufuncs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import guvectorize, vectorize
from numpy.lib.stride_tricks import as_strided, sliding_window_view

from .config import N_CUSTOMERS, N_MONTHS, OUTPUT_DIR, SEED

CAT_WEIGHTS = np.array([0.2, 0.5, 0.1, 0.3])


@vectorize(["float64(float64, float64, float64)"])
def risk_score(return_rate, streak_len, late_days):
    """Scalar kernel compiled to a real ufunc (works on whole arrays)."""
    return 0.5 * return_rate + 0.3 * (streak_len / 12.0) + 0.2 * (late_days / 30.0)


@guvectorize(["void(int64[:], float64[:], int64[:])"], "(n)->(),()")
def row_stats(row, mean_out, streak_out):
    """Generalised ufunc: per-customer return rate and longest return streak."""
    total = 0
    best = 0
    run_len = 0
    for v in row:
        total += v
        if v == 1:
            run_len += 1
            if run_len > best:
                best = run_len
        else:
            run_len = 0
    mean_out[0] = total / row.shape[0]
    streak_out[0] = best


def make_grid(seed: int = SEED) -> np.ndarray:
    """customers x months matrix, 1 = customer returned something that month."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=(N_CUSTOMERS, N_MONTHS))


def longest_streak(grid: np.ndarray) -> np.ndarray:
    """Vectorised-over-customers streak using ufunc accumulate."""
    streak = np.zeros_like(grid)
    streak[:, 0] = grid[:, 0]
    for m in range(1, grid.shape[1]):
        streak[:, m] = (streak[:, m - 1] + 1) * grid[:, m]
    return np.maximum.accumulate(streak, axis=1)[:, -1]


def rolling_window_sums(grid: np.ndarray, window: int = 3) -> np.ndarray:
    """Rolling sums via a zero-copy strided view (no data is duplicated)."""
    view = sliding_window_view(grid, window_shape=window, axis=1)
    assert np.shares_memory(grid, view), "sliding window must be a view"
    # Same thing spelled out manually with as_strided
    s0, s1 = grid.strides
    manual = as_strided(grid, shape=(grid.shape[0], grid.shape[1] - window + 1, window),
                        strides=(s0, s1, s1), writeable=False)
    assert np.array_equal(view, manual)
    return view.sum(axis=2)


def run(out_dir: Path = OUTPUT_DIR) -> dict:
    rng = np.random.default_rng(SEED + 1)
    grid = make_grid()
    print("Shape:", grid.shape, "| strides:", grid.strides,
          "| C-contiguous:", grid.flags["C_CONTIGUOUS"])
    grid_f = np.asfortranarray(grid)
    print("Fortran-order strides:", grid_f.strides,
          "| shares memory with C copy:", np.shares_memory(grid, grid_f))

    running_total = np.add.accumulate(grid, axis=1)
    rolling3 = rolling_window_sums(grid)
    quarterly = np.add.reduceat(grid, [0, 3, 6, 9], axis=1)
    print("Running total", running_total.shape, "| rolling-3", rolling3.shape,
          "| quarterly (reduceat)", quarterly.shape)

    best_streak = longest_streak(grid)
    rate, gu_streak = row_stats(grid)
    assert np.allclose(rate, grid.mean(axis=1)), "guvectorize mean mismatch"
    assert np.array_equal(gu_streak, best_streak), "guvectorize streak mismatch"
    print("Best streak, first 5 customers:", best_streak[:5])

    # Broadcasting vs ufunc.outer give the same customer x category matrix
    affinity = rate[:, np.newaxis] * CAT_WEIGHTS[np.newaxis, :]
    assert np.allclose(affinity, np.multiply.outer(rate, CAT_WEIGHTS))
    print("Affinity shape:", affinity.shape)

    late_days = rng.integers(0, 30, N_CUSTOMERS).astype(np.float64)
    scores = risk_score(rate, best_streak.astype(np.float64), late_days)
    print("First 5 risk scores:", scores[:5].round(3))
    print("Riskiest customers:", np.argsort(scores)[::-1][:5])

    np.save(Path(out_dir) / "risk_scores.npy", scores)
    return {"scores": scores, "grid": grid}
