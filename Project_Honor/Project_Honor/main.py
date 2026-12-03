"""Run the whole Returns Analytics pipeline (Parts A-E) end to end.

    python main.py                 # everything
    python main.py --skip-spark    # no Java / PySpark available
    python main.py --skip-dl       # no PyTorch / Keras available
All generated files are written to ./outputs/
"""
from __future__ import annotations

import argparse
import time

from returns_pipeline.config import OUTPUT_DIR, ensure_output_dir


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-spark", action="store_true", help="skip PySpark (needs Java)")
    parser.add_argument("--skip-dl", action="store_true", help="skip PyTorch/Keras training")
    args = parser.parse_args()

    out = ensure_output_dir()
    start = time.perf_counter()

    banner("PART A - OOP, file I/O and Pandas wrangling (Unit I)")
    from returns_pipeline import part_a_wrangling
    merged = part_a_wrangling.run(out)

    banner("PART B - Patsy / statsmodels / scikit-learn Pipeline (Unit II)")
    from returns_pipeline import part_b_modeling
    part_b_modeling.run(out)

    banner("PART C - NumPy strides, broadcasting, ufuncs, Numba (Unit III)")
    from returns_pipeline import part_c_numpy
    scores = part_c_numpy.run(out)["scores"]

    banner("PART D - structured arrays, memmap, HDF5, @njit, plots (Unit IV)")
    from returns_pipeline import part_d_storage_viz
    part_d_storage_viz.run(merged, scores, out)

    banner("PART E-1 - packaging return_audit as a .whl (Unit V)")
    from returns_pipeline import part_e_packaging
    part_e_packaging.run(out)

    if args.skip_spark:
        print("\n[skipped] PART E-2 - PySpark")
    else:
        banner("PART E-2 - PySpark DataFrame / RDD / Catalyst (Unit V)")
        from returns_pipeline import part_e_spark
        part_e_spark.run(out)

    if args.skip_dl:
        print("\n[skipped] PART E-3 - deep learning")
    else:
        banner("PART E-3 - PyTorch and Keras (Unit V)")
        from returns_pipeline import part_e_deep_learning
        part_e_deep_learning.run(out)

    print(f"\nDone in {time.perf_counter() - start:.1f}s. Outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
