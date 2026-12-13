"""Reproduce Dataset A in a fresh directory and compare the supplied artifacts."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from PIL import Image, ImageChops

import analysis


def main():
    supplied = analysis.OUT
    with TemporaryDirectory(prefix="survival-baseline-") as directory:
        analysis.OUT = Path(directory)
        try:
            analysis.run()
            tests = unittest.defaultTestLoader.discover(
                str(supplied.parent / "tests"), pattern="test_analysis.py"
            )
            result = unittest.TextTestRunner(verbosity=2).run(tests)
            if not result.wasSuccessful():
                raise SystemExit(1)
            expected = {path.name for path in supplied.iterdir() if path.suffix in (".csv", ".png")}
            assert expected == {path.name for path in analysis.OUT.iterdir()}
            for name in sorted(expected):
                original, regenerated = supplied / name, analysis.OUT / name
                if original.suffix == ".csv":
                    before, after = pd.read_csv(original), pd.read_csv(regenerated)
                    # The legacy export does not specify an ordering within exact risk ties.
                    if name == "month6_backtest.csv":
                        assert (
                            before.risk.is_monotonic_decreasing
                            and after.risk.is_monotonic_decreasing
                        )
                        before, after = [
                            frame.set_index("subscriber", verify_integrity=True).sort_index()
                            for frame in (before, after)
                        ]
                    pd.testing.assert_frame_equal(
                        before, after, check_exact=False, rtol=1e-6, atol=1e-8
                    )
                    print(f"{name}: values match")
                else:
                    identical = (
                        hashlib.sha256(original.read_bytes()).digest()
                        == hashlib.sha256(regenerated.read_bytes()).digest()
                    )
                    with Image.open(original) as before, Image.open(regenerated) as after:
                        assert before.size == after.size, f"{name}: image dimensions differ"
                        same_pixels = (
                            ImageChops.difference(
                                before.convert("RGB"), after.convert("RGB")
                            ).getbbox()
                            is None
                        )
                        print(
                            f"{name}: byte match={identical}, RGB pixel match={same_pixels}, size={after.size}"
                        )
        finally:
            analysis.OUT = supplied


if __name__ == "__main__":
    main()
