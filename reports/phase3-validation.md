# Phase 3 release-readiness report

## Statistical sensitivity

The original Dataset B generator applies a lower hazard until a contract expires. At the day-90 landmark, the 1-, 6-, and 12-month contracts have 0, 90, and 270 days remaining. The ordinary Cox rank-time test flagged contract duration at p = 1.17e-10, 9.29e-19, and 3.62e-18 across seeds 42, 73, and 101. A contract-stratified Cox gives each group a separate baseline hazard and shares the other coefficients. It uses the same holdouts, pooled training censoring curve, supported times, and bootstrap methodology. No generator changes were made.

| Dataset B seed | KM IBS | Cox PH IBS | Weibull AFT IBS | Stratified Cox IBS | Stratified 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.192940 | 0.175112 | 0.175119 | 0.174827 | 0.165391–0.186404 |
| 73 | 0.205526 | 0.192220 | 0.192222 | 0.191920 | 0.181952–0.202132 |
| 101 | 0.197233 | 0.187730 | 0.187804 | 0.187801 | 0.178648–0.198954 |

Differences are small and do not imply a preferred production model. Marginal bootstrap intervals describe holdout variation conditional on training. They are not paired intervals for a difference between models.

| Seed 42 risk segment | Observed 90-day churn (KM) | Cox PH | Stratified Cox |
| --- | ---: | ---: | ---: |
| Low | 11.47% | 14.76% | 13.68% |
| Medium | 24.82% | 20.01% | 19.66% |
| High | 29.12% | 24.92% | 25.20% |
| Critical | 37.15% | 33.91% | 35.08% |

Low, High, and Critical moved closer to observed churn. Medium underprediction widened. Calibration by plan was also mixed. Segments use the original Cox score cutoffs and the default risk scores and outreach outputs stayed unchanged. The 20% capacity scenario captured 147 of 508 observed churns, with 23 unknown outcomes among the 400 selected. Uplift remains an assumption in the separate campaign simulator.

Day 720 met the sensitivity floor but was flagged thin, with pooled holdout counts of 43, 46, and 38. The smallest contract stratum had only 8–12 holdout customers at risk across seeds. [Methods and support criteria](../docs/methodology.md) documents the floors, warnings, and comparison ranking. The coefficient exports preserve raw underflowed p-values and Wald z statistics and now contain finite log-scale p-values and underflow flags.

## Local validation

A new Windows AMD64 CPython 3.12.12 environment installed 71 hash-checked dependencies from the supplied offline wheel directory. Dependency checks passed. A project wheel was built using the pinned setuptools backend and installed locally. The installed CLI responded and the dependency check passed again. Ruff 0.17.5 lint and format checks passed. The Windows online-style dependency constraints also resolved from the offline wheels.

| Check | Result | Wall time | Peak working set |
| --- | --- | ---: | ---: |
| Full unittest discovery | 14 passed, zero skips | 12.82 s | 251.1 MiB |
| Clean Dataset A verifier | 3 original tests and seven CSV comparisons passed | 4.47 s | 211.5 MiB |
| Default analysis | Both datasets, all three seeds | 25.20 s | 247.2 MiB |
| Sensitivity analysis | Both datasets, all three seeds | 30.01 s | 242.7 MiB |
| Notebook smoke | Fresh kernel, callback assertions after widget changes | 7.80 s | 287.3 MiB |
| Full notebook | Fresh kernel, all cells | 27.77 s | 309.5 MiB |

Peak memory is the aggregate process-tree working set sampled every 50 ms, with two BLAS/OpenMP threads. All 14 Phase 2 CSVs matched on their existing columns within tolerance, except the intentionally replaced log-scale coefficient statistic. All 12 supplied Dataset A files retained their original SHA-256 hashes.

The five regenerated baseline PNGs kept their dimensions and Matplotlib 3.10.8 software tag but differed in RGB pixels. The mean absolute per-channel pixel difference ranged from 5.57 to 8.05 on a 0–255 scale. Matching numeric outputs and software tags do not establish identical rendering settings. The original renderer provenance is insufficient to isolate the cause. Automated chart checks inspect image content, dimensions, SVG structure, and labels, without requiring pixel identity.

The notebook smoke test changed uplift from 3% to 5%, moving simulated net profit from −2,000 to +2,000. Changing the target audience to zero yielded an undefined ROI. A local JupyterLab server started, but Chrome automation stopped when it detected user interaction in the active window. The browser check remains incomplete. The temporary server was shut down.

## Git handoff

The GitHub connector verified the requested remote repository and its private visibility. There is no local Git root or configured origin in the extracted project folder. Shell access to GitHub failed, so no clone or origin verification from Git was possible. The only nested `.git` name found was a zero-byte cache marker in uv’s excluded cache. No nested Git repository was found.

The [staging manifest](staging-manifest.txt) is a proposed allowlist. It includes the preserved synthetic benchmark and one regenerated preview chart. Environments, dependency wheels, caches, build metadata, notebook executions, local validation data, and server logs are excluded. The 52 candidates total approximately 1.80 MiB. The largest file is the preserved synthetic subscriber table at 412,905 bytes. The scan found no common credential patterns or absolute machine paths in candidate text files. The Windows and Ubuntu workflow is defined and awaits a hosted run. Linux installation and hosted CI are unverified.

Proposed first commit message:

```text
Add Customer Survival Intelligence benchmark and retention analysis
```

No files were staged or committed. No push, visibility change, or deployment was performed.
