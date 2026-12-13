# Statistical methods and support

## Contract-duration sensitivity

At the day-90 landmark, initial contracts of 1, 6 and 12 months have 0, 90 and 270 days of remaining initial term. In the unmodified generator the pre-expiry hazard is 55% of the subsequent individual hazard. As contracts expire on different schedules, the between-contract hazard ratio varies with time. The ordinary Cox rank-time Schoenfeld test flags the contract-duration term in all three simulations. Latent heterogeneity and eligibility also affect the marginal hazard.

The sensitivity model stratifies by contract duration at the landmark. The baseline hazards can differ and cross, and the remaining covariates share coefficients. The model does not estimate a single contract hazard ratio. Its use is a modelling sensitivity, with no implied causal effect of changing duration. The same splits, censoring weights, bootstrap resamples, horizons, and original Cox calibration groups are used for comparison. The default segmentation still uses the original Cox predictions. The CSV preserves Harrell C for the existing static scores and includes a comparable fixed-horizon concordance column. The stratified score uses day-90 predicted survival to order customers.

## Follow-up support

The hard floor requires 20 at risk in each pooled cohort and at least 5% training censoring survival. The latter limits inverse censoring weights at the evaluation horizon to 20. Stratified evaluation also requires at least 10 train customers with later follow-up and five holdout customers at risk per contract. These are practical safeguards, not precision guarantees. All models in a sensitivity comparison share the same eligible endpoint range. A horizon is flagged thin below 100 pooled holdout customers, below 20% censoring survival, or below 20 holdout customers in any contract stratum. Calibration rows have a separate floor of ten customers at risk per group.

The 95% percentile bootstrap intervals use paired held-out resamples with fixed fitted models and censoring weights. They do not cover training variability, model selection, or dependence across customers. Dataset B records unknown outcomes separately. Observed churn capture is conditional on events being observed and does not estimate causal impact.

## Numerical and chart reproducibility

Wald summary CSVs retain raw p-values and the z statistic. A zero from floating-point underflow is flagged and accompanied by a finite log-scale p-value recovered from the normal tail in log space. Supplied Dataset A tables are preserved verbatim. Chart tests check image dimensions, nonempty rendered content, SVG structure, and required labels. Font, backend, and rendering-engine changes can change raster pixels across platforms.
