"""Run the two synthetic studies without reading or modifying supplied results."""

import argparse
import warnings
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, WeibullAFTFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from matplotlib.ticker import PercentFormatter
from scipy.special import log_ndtr

from .behaviour import FEATURES, simulate_behaviour
from .benchmark import simulate
from .campaign import outcome_at, outreach, risk_segments
from .survival_metrics import ProductLimit, brier_losses, supported_horizon

MONTHS = np.array([3, 6, 9, 12, 18, 24])
MODELS = ["Kaplan-Meier", "Cox PH", "Weibull AFT"]
STRATIFIED = "Cox stratified by contract"
COLORS = ("#52677e", "#007c78", "#a13f27", "#753f95")


def stable_wald_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Keep raw p-values and recover their log scale from the Wald z statistic."""
    log_p = np.log(2) + log_ndtr(-summary["z"].abs())
    return summary.assign(p_underflow=summary["p"].eq(0), **{"-log2(p)": -log_p / np.log(2)})


def interval(values):
    return np.quantile(values, [0.025, 0.975], axis=0)


def save_chart(fig, directory, name):
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def brier_plot(table, directory):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    primary = table[table.seed == table.seed.iloc[0]]
    for axis, (tag, rows) in zip(axes, primary.groupby("dataset", sort=False)):
        for color, (model, group) in zip(
            COLORS, rows[rows.horizon != "Integrated"].groupby("model", sort=False)
        ):
            time = group.horizon.astype(int).to_numpy()
            axis.plot(time, group.brier, color=color, marker="o", label=model)
            axis.fill_between(
                time, group.lower.to_numpy(), group.upper.to_numpy(), color=color, alpha=0.15
            )
        axis.set(
            title=f"Dataset {tag}",
            xlabel=f"Follow-up ({rows.units.iloc[0]})",
            ylabel="IPCW Brier score",
        )
        axis.grid(alpha=0.15)
    axes[0].legend(frameon=False)
    fig.suptitle("Held-out survival prediction error · 95% bootstrap intervals", weight="bold")
    save_chart(fig, directory, "brier_comparison")


def calibration_plot(table, directory, tag, units):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained", sharex=True, sharey=True)
    upper = min(1, max(0.15, 1.12 * max(table.predicted.max(), table.upper.max())))
    for axis, grouping in zip(axes, ("Risk segment", "Plan")):
        axis.plot([0, upper], [0, upper], color="0.55", linestyle="--")
        for color, (model, rows) in zip(
            COLORS, table[table.grouping == grouping].groupby("model", sort=False)
        ):
            axis.vlines(rows.predicted, rows.lower, rows.upper, color=color, alpha=0.6)
            axis.scatter(rows.predicted, rows.observed, color=color, label=model, s=35)
        for _, rows in table[table.grouping == grouping].groupby("group"):
            row = rows.loc[rows.predicted.idxmax()]
            axis.annotate(
                row.group,
                (row.predicted, row.observed),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )
        axis.set(title=grouping, xlabel="Mean predicted churn", xlim=(0, upper), ylim=(0, upper))
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.15)
    axes[0].set_ylabel("Observed churn (Kaplan–Meier)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle(f"Dataset {tag} · Holdout calibration at {units}", weight="bold")
    save_chart(fig, directory, f"{tag}_calibration")


def study(data, design, tag, seed, directory, bootstraps, detail, sensitivity=False):
    test = data.sample(frac=0.2, random_state=17)
    train = data.drop(test.index)
    x_train, x_test = design.loc[train.index], design.loc[test.index]
    fit = x_train.join(train[["followup", "event"]])
    cox = CoxPHFitter().fit(fit, "followup", "event")
    aft = WeibullAFTFitter().fit(fit, "followup", "event")
    ph = proportional_hazard_test(cox, fit, time_transform="rank").summary.reset_index()
    ph = ph.rename(columns={ph.columns[0]: "covariate"}).assign(dataset=tag, seed=seed)
    c_train = ProductLimit(train.followup, train.event, reverse=True)
    km = ProductLimit(train.followup, train.event)
    scale = 1 if tag == "A" else 30
    requested = MONTHS * scale
    strata = []
    if sensitivity and tag == "B":
        strata = [
            (contract, group.followup, test.loc[test.contract_months == contract, "followup"])
            for contract, group in train.groupby("contract_months")
        ]

    def supported_at(t):
        return supported_horizon(train.followup, test.followup, c_train, t) and all(
            (training > t).sum() >= 10 and (testing >= t).sum() >= 5
            for _, training, testing in strata
        )

    supported = [int(t) for t in requested if supported_at(t)]
    if len(supported) < 2:
        raise ValueError("At least two supported evaluation horizons are required")
    calibration_time = 12 if tag == "A" else 90
    grid = np.arange(min(supported), max(supported) + 1, scale)
    extra = [30, 60, 90] if tag == "B" else [calibration_time]
    if any(not supported_at(t) for t in extra):
        raise ValueError("Insufficient follow-up for requested scoring/calibration")
    times = sorted(set(grid).union(extra))
    survival = {
        MODELS[0]: pd.DataFrame(
            np.repeat([[km.at(t)] for t in times], len(test), axis=1),
            index=times,
            columns=test.index,
        ),
        MODELS[1]: cox.predict_survival_function(x_test, times=times),
        MODELS[2]: aft.predict_survival_function(x_test, times=times),
    }
    if strata:
        stratified = CoxPHFitter(strata=["contract_months"]).fit(fit, "followup", "event")
        survival[STRATIFIED] = stratified.predict_survival_function(x_test, times=times)
        if detail:
            stable_wald_summary(stratified.summary).to_csv(
                directory / "B_stratified_coefficients.csv"
            )
    support_rows = []
    for t in sorted(set(requested).union(extra)):
        train_risk, test_risk = int((train.followup >= t).sum()), int((test.followup >= t).sum())
        thin = (
            test_risk < 100
            or c_train.at(t) < 0.2
            or any((testing >= t).sum() < 20 for _, _, testing in strata)
        )
        supported_now = supported_at(t)
        status = "unsupported" if not supported_now else "thin" if thin else "adequate"
        if status != "adequate":
            warnings.warn(
                f"Dataset {tag}, seed {seed}, horizon {t}: {status} follow-up "
                f"(train at risk={train_risk}, test at risk={test_risk}, G={c_train.at(t):.3f}).",
                RuntimeWarning,
                stacklevel=2,
            )
        counts = {
            f"contract_{contract}m_{split}_at_risk": int((values >= t).sum())
            for contract, training, testing in strata
            for split, values in (("train", training), ("test", testing))
        }
        support_rows.append(
            dict(
                dataset=tag,
                seed=seed,
                horizon=int(t),
                units="months" if tag == "A" else "days",
                train_at_risk=train_risk,
                test_at_risk=test_risk,
                censoring_survival=c_train.at(t),
                supported=supported_now,
                support_status=status,
                **counts,
            )
        )
    horizon_table = pd.DataFrame(support_rows)
    rng = np.random.default_rng(seed + 1700)
    draws = rng.multinomial(len(test), np.full(len(test), 1 / len(test)), size=bootstraps)
    cox_rank = -cox.predict_partial_hazard(x_test).to_numpy()
    # With a shared Weibull shape, lambda coefficients give the log-time ordering.
    aft_rank = x_test @ aft.params_.loc["lambda_"].reindex(x_test.columns)
    rankings = [np.zeros(len(test)), cox_rank, aft_rank.to_numpy()]
    if strata:
        # Different baseline hazards can cross; use a fixed 90-day survival ordering.
        rankings.append(survival[STRATIFIED].loc[90, test.index].to_numpy())
    metrics = []
    for (name, estimates), ranking in zip(survival.items(), rankings):
        values = estimates.loc[grid, test.index].to_numpy()
        if np.any(np.diff(values, axis=0) > 1e-10):
            raise ValueError(f"{name} predicted increasing survival")
        losses = np.array(
            [
                brier_losses(test.followup, test.event, pred, t, c_train)
                for t, pred in zip(grid, values)
            ]
        ).T
        point = losses.mean(axis=0)
        boot = draws @ losses / len(test)
        concordance = concordance_index(test.followup, ranking, test.event)
        landmark_concordance = concordance_index(
            test.followup, estimates.loc[calibration_time, test.index], test.event
        )
        rows = [
            (str(t), point[i], *interval(boot[:, i])) for i, t in enumerate(grid) if t in supported
        ]
        rows.append(
            (
                "Integrated",
                np.trapezoid(point, grid) / np.ptp(grid),
                *interval(np.trapezoid(boot, grid, axis=1) / np.ptp(grid)),
            )
        )
        metrics.extend(
            dict(
                dataset=tag,
                seed=seed,
                model=name,
                horizon=label,
                units="months" if tag == "A" else "days",
                grid_start=grid[0],
                grid_end=grid[-1],
                brier=value,
                lower=lo,
                upper=hi,
                harrell_c=concordance,
                harrell_c_fixed_horizon=landmark_concordance,
                ranking_horizon=calibration_time,
            )
            for label, value, lo, hi in rows
        )
    if detail:
        fig, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
        for color, (name, estimates) in zip(COLORS, survival.items()):
            axis.plot(
                times,
                estimates.mean(axis=1),
                label=name,
                color=color,
                linestyle="--" if name == "Weibull AFT" else "-",
            )
        observed_curve = ProductLimit(test.followup, test.event)
        axis.step(
            times,
            [observed_curve.at(t) for t in times],
            where="post",
            label="Observed holdout (KM)",
            color="#222222",
            linestyle=":",
        )
        axis.set(
            title=f"Dataset {tag} · Mean predicted and observed retention",
            xlabel=f"Follow-up ({'months' if tag == 'A' else 'days'})",
            ylabel="Survival probability",
            ylim=(0, 1.02),
        )
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(frameon=False)
        axis.grid(alpha=0.15)
        save_chart(fig, directory, f"{tag}_predicted_retention")
        reference = 1 - cox.predict_survival_function(x_train, times=[calibration_time]).iloc[0]
        scores = 1 - survival["Cox PH"].loc[calibration_time, test.index]
        segments, cutoffs = risk_segments(scores, reference)
        pd.DataFrame({"quantile": [0.25, 0.5, 0.75], "cutoff": cutoffs}).to_csv(
            directory / f"{tag}_segment_cutoffs.csv", index=False
        )
        groups = {"Risk segment": np.array(segments), "Plan": test.plan.to_numpy()}
        calibration = []
        for grouping, membership in groups.items():
            for group in sorted(set(membership)):
                mask = membership == group
                cohort = test.iloc[np.flatnonzero(mask)]
                if (cohort.followup >= calibration_time).sum() < 10:
                    continue
                observed = 1 - ProductLimit(cohort.followup, cohort.event).at(calibration_time)
                t, e = cohort.followup.to_numpy(), cohort.event.to_numpy()
                resamples = []
                for _ in range(bootstraps):
                    indices = rng.integers(0, len(t), len(t))
                    resamples.append(1 - ProductLimit(t[indices], e[indices]).at(calibration_time))
                lower, upper = interval(resamples)
                for name, estimates in survival.items():
                    predicted = 1 - estimates.loc[calibration_time, cohort.index].mean()
                    calibration.append(
                        dict(
                            grouping=grouping,
                            group=group,
                            model=name,
                            n=len(cohort),
                            at_risk=int((t >= calibration_time).sum()),
                            predicted=predicted,
                            observed=observed,
                            lower=lower,
                            upper=upper,
                        )
                    )
        table = pd.DataFrame(calibration)
        table.to_csv(directory / f"{tag}_calibration.csv", index=False)
        calibration_plot(
            table, directory, tag, f"{calibration_time} {'months' if tag == 'A' else 'days'}"
        )
        stable_wald_summary(cox.summary).to_csv(directory / f"{tag}_cox_coefficients.csv")
        stable_wald_summary(aft.summary).to_csv(directory / f"{tag}_weibull_coefficients.csv")
        if tag == "B":
            scoring = test[["plan", "monthly_value"]].copy()
            scoring["risk_segment"] = segments
            for day in (30, 60, 90):
                scoring[f"churn_probability_{day}d"] = 1 - survival["Cox PH"].loc[day]
                scoring[f"observed_status_{day}d"] = [
                    outcome_at(t, e, day) for t, e in zip(test.followup, test.event)
                ]
            scoring.to_csv(directory / "B_holdout_customer_scores.csv")
            pd.DataFrame(
                [
                    outreach(scores.tolist(), scoring.observed_status_90d.tolist(), fraction)
                    for fraction in (0.05, 0.1, 0.2, 0.3, 0.5)
                ]
            ).to_csv(directory / "B_outreach.csv", index=False)
    return pd.DataFrame(metrics), horizon_table, ph


def run(
    output: str | Path,
    seeds: tuple[int, ...] = (42, 73, 101),
    bootstraps: int = 200,
    n: int = 10000,
    *,
    sensitivity: bool = False,
) -> Path:
    """Fit and evaluate synthetic studies in an empty directory."""
    if not seeds or bootstraps < 2:
        raise ValueError("Provide seeds and at least two bootstrap replicates")
    output = Path(output).resolve()
    baseline = Path(__file__).resolve().parents[2] / "results"
    if output == baseline or baseline in output.parents:
        raise ValueError("Choose a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    start = perf_counter()
    all_results = []
    for position, seed in enumerate(seeds):
        a = simulate(n=n, seed=seed).rename(columns={"months": "followup", "churn": "event"})
        a_design = a[["Autopay", "Referral"]].assign(
            Plus=(a.plan == "Plus").astype(int), Premium=(a.plan == "Premium").astype(int)
        )
        b = simulate_behaviour(n=n, seed=seed)
        b_design = pd.concat(
            [
                b[FEATURES],
                pd.get_dummies(b.acquisition_channel, prefix="channel", dtype=int).reindex(
                    columns=["channel_Paid", "channel_Partner", "channel_Referral"], fill_value=0
                ),
            ],
            axis=1,
        )
        if position == 0:
            b.assign(
                split=np.where(
                    b.index.isin(b.sample(frac=0.2, random_state=17).index), "test", "train"
                )
            ).to_csv(output / "B_eligible_customers.csv")
        for tag, data, design in (("A", a, a_design), ("B", b, b_design)):
            all_results.append(
                study(data, design, tag, seed, output, bootstraps, position == 0, sensitivity)
            )
    metrics, at_risk, diagnostics = [
        pd.concat(tables, ignore_index=True) for tables in zip(*all_results)
    ]
    for name, table in (("brier", metrics), ("at_risk", at_risk), ("ph_diagnostics", diagnostics)):
        table.to_csv(output / f"{name}.csv", index=False)
    brier_plot(metrics, output)
    print(f"Completed {len(seeds)} seeds per dataset in {perf_counter() - start:.2f} seconds")
    return output


def main() -> None:
    """Parse arguments and run the synthetic evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 73, 101])
    parser.add_argument("--bootstraps", type=int, default=200)
    parser.add_argument("--sensitivity", action="store_true")
    options = parser.parse_args()
    run(options.output, tuple(options.seeds), options.bootstraps, sensitivity=options.sensitivity)


if __name__ == "__main__":
    main()
