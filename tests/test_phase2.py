"""Unit checks and fresh-output integration coverage."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from campaign import campaign, outcome_at, outreach, risk_segments
from survival_metrics import ProductLimit, brier_losses, supported_horizon


class Statistics(unittest.TestCase):
    def test_no_censoring_brier(self):
        g = ProductLimit([2, 4, 8], [1, 1, 1], reverse=True)
        self.assertEqual(brier_losses([2, 8], [1, 1], [0.5, 0.5], 3, g), [0.25, 0.25])

    def test_censoring_and_ties(self):
        g = ProductLimit([2, 2, 6], [1, 0, 1], reverse=True)
        self.assertEqual((g.at(2, left=True), g.at(2)), (1, 0.5))
        self.assertEqual(brier_losses([2, 1, 6], [1, 0, 1], [0.5] * 3, 3, g), [0.25, 0, 0.5])
        with self.assertRaises(ValueError):
            brier_losses([6], [0], [0.5], 6, g)

    def test_zero_censoring_survival_and_at_risk(self):
        g = ProductLimit([1, 3], [0, 1], reverse=True)
        self.assertFalse(supported_horizon([1, 3], [1, 3], g, 2))
        with self.assertRaises(ValueError):
            brier_losses([1], [0], [0.5], 3, g)

    def test_km_monotonicity(self):
        km = ProductLimit([1, 2, 2, 4], [1, 0, 1, 1])
        self.assertEqual([km.at(t) for t in range(5)], [1, 0.75, 0.5, 0.5, 0])


class Campaign(unittest.TestCase):
    def test_economics(self):
        result = campaign(1000, 0.2, 1, 10, 0.3, 100, 0.06)
        self.assertEqual((result["audience"], result["cost"], result["retained"]), (200, 800, 12))
        self.assertEqual(
            (result["contribution"], result["profit"], result["roi"]), (1200, 400, 0.5)
        )
        self.assertEqual(result["break_even"], 0.04)

    def test_economic_boundaries(self):
        self.assertIsNone(campaign(0, 0, 0, 0, 0, 0, 0)["roi"])
        self.assertIsNone(campaign(100, 1, 1, 0, 0, 0, 0)["break_even"])
        self.assertEqual(campaign(100, 1, 10, 0, 0, 2, 1)["break_even"], 5)
        with self.assertRaises(ValueError):
            campaign(100, 1.01, 0, 0, 0, 0, 0)

    def test_segmentation_and_capacity_ties(self):
        labels, cutoffs = risk_segments([0.1, 0.1, 0.2, 0.3, 0.4], [0.1, 0.1, 0.2, 0.3, 0.4])
        self.assertEqual(cutoffs, [0.1, 0.2, 0.3])
        self.assertEqual(labels, ["Low", "Low", "Medium", "High", "Critical"])
        result = outreach([0.9, 0.9, 0.1], ["churned", "unknown", "active"], 0.2)
        self.assertEqual(
            (result["selected"], result["unknown_selected"], result["lift_observed"]), (2, 1, 1.5)
        )

    def test_outcome_boundaries(self):
        for time, event, expected in [
            (89, 0, "unknown"),
            (90, 0, "active"),
            (90, 1, "churned"),
            (91, 1, "active"),
        ]:
            self.assertEqual(outcome_at(time, event, 90), expected)


@unittest.skipUnless(
    all(importlib.util.find_spec(p) for p in ("lifelines", "pandas", "matplotlib")),
    "Scientific dependencies unavailable",
)
class Pipeline(unittest.TestCase):
    def test_fresh_outputs(self):
        import numpy as np
        import pandas as pd

        from advanced import run
        from behaviour import simulate_behaviour

        self.assertEqual(len(simulate_behaviour()), 10000)
        with TemporaryDirectory() as directory:
            output = run(directory, seeds=(42,), bootstraps=4, n=2000)
            self.assertEqual(len(pd.read_csv(output / "B_eligible_customers.csv")), 2000)
            scores = pd.read_csv(output / "B_holdout_customer_scores.csv")
            self.assertEqual(len(scores), 400)
            self.assertTrue(
                np.all(np.diff(scores.filter(like="churn_probability").values, axis=1) >= -1e-10)
            )
            metrics = pd.read_csv(output / "brier.csv")
            self.assertEqual(set(metrics.model), {"Kaplan-Meier", "Cox PH", "Weibull AFT"})
            self.assertTrue(np.isfinite(metrics.brier).all())
            self.assertTrue(Path(output, "B_calibration.svg").is_file())
            with self.assertRaises(ValueError):
                run(directory, seeds=(42,), bootstraps=4, n=2000)
