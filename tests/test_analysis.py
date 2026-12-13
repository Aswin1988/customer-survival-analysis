"""Run after analysis.py with python -m unittest."""
import unittest
import pandas as pd
import numpy as np
from analysis import OUT, simulate


class Study(unittest.TestCase):
    def test_generation(self):
        d = simulate()
        self.assertEqual(len(d), 10000)
        self.assertTrue(d.index.is_unique and d.months.gt(0).all())
        self.assertTrue(d.loc[d.churn == 0, "months"].between(9, 36).all())

    def test_holdout(self):
        d = pd.read_csv(OUT/"subscribers.csv", index_col=0)
        p = pd.read_csv(OUT/"probabilities.csv", index_col=0)
        self.assertEqual(len(p), 2000)
        self.assertCountEqual(p.index, d.index[d.split == "test"])
        for name in ["Cox", "Weibull"]:
            s = p.filter(like=name).values
            self.assertTrue(((s >= 0) & (s <= 1)).all())
            self.assertTrue((np.diff(s, axis=1) <= 0).all())
        self.assertTrue(p.Cox_S9.rank().equals(p.Weibull_S9.rank()))

    def test_landmark(self):
        a = pd.read_csv(OUT/"month6_backtest.csv", index_col=0)
        d = simulate().loc[a.index]
        self.assertTrue((d.months > 6).all())
        np.testing.assert_allclose(a.risk, 1-a.Cox_S9/a.Cox_S6)
        np.testing.assert_array_equal(a.left_by_9, (d.months <= 9) & (d.churn == 1))
        high = a[a.risk >= a.risk.quantile(.8)]
        self.assertEqual((len(a), a.left_by_9.sum(), len(high), high.left_by_9.sum()), (1596,191,345,75))
