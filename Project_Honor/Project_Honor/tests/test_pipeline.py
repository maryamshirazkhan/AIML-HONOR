"""Verification tests.  Run from the project root:  python -m unittest discover -s tests -v"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "return_audit_pkg"))


def has(*mods):
    return all(importlib.util.find_spec(m) is not None for m in mods)


from returns_pipeline import part_a_wrangling as A  # noqa: E402


class TestPartA(unittest.TestCase):
    def test_abstract_base_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            A.BaseRMA(1, 5)

    def test_factory_returns_correct_subclass(self):
        self.assertIsInstance(A.BaseRMA.create(1, 5, "defect"), A.DefectRMA)
        self.assertIsInstance(A.BaseRMA.create(1, 5, "size"), A.SizeRMA)

    def test_window_rules(self):
        self.assertTrue(A.BaseRMA.create(1, 30, "size").validate())
        with self.assertRaises(A.ReturnWindowExpiredError):
            A.BaseRMA.create(1, 31, "size").validate()
        self.assertTrue(A.BaseRMA.create(1, 40, "defect").validate())

    def test_invalid_inputs(self):
        with self.assertRaises(A.InvalidReturnError):
            A.BaseRMA.create(1, -1, "size")
        with self.assertRaises(A.InvalidReturnError):
            A.BaseRMA.create(1, 5, "no_such_reason")

    def test_missing_file_message(self):
        with self.assertRaises(FileNotFoundError):
            A.load_returns(Path("definitely_missing.csv"))

    def test_merged_table(self):
        merged = A.build_merged(*A.generate_datasets())
        self.assertEqual(len(merged), 300)
        self.assertEqual(int(merged["grade"].isna().sum()), 0)
        self.assertTrue(set(merged["worn_flag"].unique()) <= {0, 1})
        # is_late must agree with the per-reason window policy
        limit = merged["reason"].map({"size": 30, "changed_mind": 30, "defect": 45})
        self.assertTrue(((merged["days_since_purchase"] > limit) == merged["is_late"]).all())

    def test_data_is_reproducible(self):
        a = A.generate_datasets()[1]
        b = A.generate_datasets()[1]
        pd.testing.assert_frame_equal(a, b)


class TestPartB(unittest.TestCase):
    def test_pipeline_fits_and_predicts(self):
        from returns_pipeline import part_b_modeling as B
        merged = A.build_merged(*A.generate_datasets())
        merged["customer_returns"] = merged.groupby("customer_id")["order_id"].transform("count")
        pipe = B.build_pipeline().fit(merged[B.NUM_COLS + B.CAT_COLS], merged["worn_flag"])
        self.assertEqual(len(pipe.predict(merged[B.NUM_COLS + B.CAT_COLS])), len(merged))

    @unittest.skipUnless(has("statsmodels", "patsy"), "statsmodels/patsy not installed")
    def test_patsy_design_matrix(self):
        from patsy import dmatrices
        from returns_pipeline import part_b_modeling as B
        merged = A.build_merged(*A.generate_datasets())
        merged["customer_returns"] = merged.groupby("customer_id")["order_id"].transform("count")
        y, X = dmatrices(B.LOGIT_FORMULA, merged, return_type="dataframe")
        self.assertEqual(len(X), len(merged))
        self.assertTrue(any(":" in c for c in X.columns))  # interaction terms exist


@unittest.skipUnless(has("numba"), "numba not installed")
class TestPartC(unittest.TestCase):
    def setUp(self):
        from returns_pipeline import part_c_numpy as C
        self.C = C
        self.grid = C.make_grid()

    def test_sliding_window_is_zero_copy_and_correct(self):
        from numpy.lib.stride_tricks import sliding_window_view
        view = sliding_window_view(self.grid, 3, axis=1)
        self.assertTrue(np.shares_memory(self.grid, view))
        expected = np.stack([self.grid[:, i:i + 3].sum(axis=1) for i in range(10)], axis=1)
        np.testing.assert_array_equal(self.C.rolling_window_sums(self.grid), expected)

    def test_guvectorize_matches_numpy(self):
        rate, streak = self.C.row_stats(self.grid)
        np.testing.assert_allclose(rate, self.grid.mean(axis=1))
        np.testing.assert_array_equal(streak, self.C.longest_streak(self.grid))

    def test_reduceat_quarters(self):
        q = np.add.reduceat(self.grid, [0, 3, 6, 9], axis=1)
        np.testing.assert_array_equal(q.sum(axis=1), self.grid.sum(axis=1))


@unittest.skipUnless(has("numba", "h5py", "seaborn"), "numba/h5py/seaborn not installed")
class TestPartD(unittest.TestCase):
    def test_cost_curve_matches_numpy(self):
        from returns_pipeline import part_d_storage_viz as D
        rng = np.random.default_rng(0)
        score, truth = rng.random(500), rng.integers(0, 2, 500).astype(np.int64)
        th = np.linspace(0, 1, 50)
        np.testing.assert_allclose(D.cost_curve(score, truth, th, 500.0, 100.0),
                                   D.cost_curve_numpy(score, truth, th, 500.0, 100.0))

    def test_structured_roundtrip(self):
        from returns_pipeline import part_d_storage_viz as D
        merged = A.build_merged(*A.generate_datasets())
        rec = D.build_records(merged)
        with tempfile.TemporaryDirectory() as tmp:
            D.memmap_roundtrip(rec, Path(tmp) / "x.dat")
            D.hdf5_roundtrip(rec, np.zeros(3), Path(tmp) / "x.h5")


class TestAuditPackage(unittest.TestCase):
    def test_audit_counts(self):
        from return_audit import audit_returns
        df = pd.DataFrame({"order_id": [1, 1, 2], "amount": [10.0, -5.0, np.nan]})
        r = audit_returns(df)
        self.assertEqual((r["rows"], r["duplicate_orders"], r["negative_amounts"],
                          r["missing_values"]), (3, 1, 1, 1))

    def test_missing_column(self):
        from return_audit import audit_returns
        with self.assertRaises(ValueError):
            audit_returns(pd.DataFrame({"order_id": [1]}))


@unittest.skipUnless(has("torch", "keras"), "torch/keras not installed")
class TestDeepLearningData(unittest.TestCase):
    def test_no_scaling_leak_and_stratified(self):
        from returns_pipeline import part_e_deep_learning as DL
        data = DL.prepare_data(A.build_merged(*A.generate_datasets()))
        np.testing.assert_allclose(data.xn_tr.mean(axis=0), 0, atol=1e-4)  # fitted on train
        self.assertAlmostEqual(data.y_tr.mean(), data.y_te.mean(), delta=0.03)


if __name__ == "__main__":
    unittest.main()
