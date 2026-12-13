"""Checks for sensitivity reporting and portable chart content."""

import tempfile
import unittest
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.customer_survival.advanced import STRATIFIED, run, stable_wald_summary


class ReleaseChecks(unittest.TestCase):
    def test_underflow_preserves_wald_evidence(self) -> None:
        source = pd.DataFrame({"z": [0.0, 2.0, 55.0], "p": [1.0, 0.0455002638963584, 0.0]})
        result = stable_wald_summary(source)
        self.assertEqual(result.p.tolist(), source.p.tolist())
        self.assertEqual(result.p_underflow.tolist(), [False, False, True])
        self.assertAlmostEqual(result["-log2(p)"].iloc[1], -np.log2(source.p.iloc[1]))
        self.assertTrue(np.isfinite(result["-log2(p)"]).all())

    def test_sensitivity_and_figure_content(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary,
            warnings.catch_warnings(record=True) as notices,
        ):
            output = run(
                Path(temporary) / "empty", seeds=(42,), n=2000, bootstraps=6, sensitivity=True
            )
            self.assertTrue(any("follow-up" in str(item.message) for item in notices))
            metrics = pd.read_csv(output / "brier.csv")
            b = metrics.query("dataset == 'B'")
            self.assertEqual(b.groupby("model").grid_end.first().nunique(), 1)
            self.assertIn(STRATIFIED, set(b.model))
            calibration = pd.read_csv(output / "B_calibration.csv")
            self.assertEqual(calibration.groupby("model").size().nunique(), 1)
            for png in output.glob("*.png"):
                with Image.open(png) as image:
                    self.assertGreater(image.width, 1000)
                    self.assertGreater(image.height, 600)
                    self.assertGreater(len(image.getcolors(maxcolors=100000) or []), 16)
                with Image.open(png) as image:
                    image.verify()
            path = output / "B_calibration.svg"
            svg = ET.parse(path).getroot()
            self.assertIn("viewBox", svg.attrib)
            markup = path.read_text(encoding="utf-8")
            for label in ("Cox stratified by contract", "Risk segment", "Plan", "Observed churn"):
                self.assertIn(label, markup)
