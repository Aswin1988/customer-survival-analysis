# Contributing

Use Python 3.12 and install from the root with `uv pip install -r requirements-notebook.txt -r requirements/dev.txt`. Keep generators deterministic, preserve the supplied Dataset A artifacts, and document changes to censoring, eligibility, or evaluation support.

```sh
uv run --no-project ruff check .
uv run --no-project ruff format --check .
uv run --no-project python verify_baseline.py
uv run --no-project python -m unittest discover -v
uv run --no-project python examples/notebook_smoke.py
```

Use a clean output directory when testing regeneration. Keep dependency bundles, environments, generated datasets, and execution logs outside version control. Include comparisons across seeds when proposing a modelling change and distinguish observed churn, unknown outcomes, and experimental uplift.
