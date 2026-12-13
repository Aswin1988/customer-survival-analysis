"""Synthetic subscription survival study. Run with python analysis.py."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import CoxPHFitter, KaplanMeierFitter, NelsonAalenFitter, WeibullAFTFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index
from matplotlib.ticker import PercentFormatter

from src.customer_survival.benchmark import simulate

OUT = Path(__file__).resolve().parent / "results"
FEATURES = ["Plus", "Premium", "Autopay", "Referral"]


def chart(title, xlabel, ylabel, percent=True):
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.set_title(title, loc="left", weight="bold", pad=15, color="#15334a")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, 1.01)
    return fig, ax


def save(fig, name):
    sns.despine(fig=fig)
    fig.savefig(OUT / (name + ".png"), dpi=160)
    plt.close(fig)


def run():
    OUT.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette=["#c45633", "#1564aa", "#008273"])
    data = simulate()
    test = data.sample(frac=0.2, random_state=17)
    train = data.drop(test.index)
    data.assign(split=np.where(data.index.isin(test.index), "test", "train")).to_csv(
        OUT / "subscribers.csv"
    )
    print("Observed cancellations", data.churn.sum())
    print(multivariate_logrank_test(train.months, train.plan, train.churn).summary)
    for estimator, name, title, label in [
        (KaplanMeierFitter, "survival", "Subscriber retention by signup plan", "Still subscribed"),
        (NelsonAalenFitter, "hazard", "Cumulative hazard by signup plan", "Cumulative hazard"),
    ]:
        fig, ax = chart(title, "Months since signup", label, name == "survival")
        for plan, group in train.groupby("plan", sort=False):
            model = estimator().fit(group.months, group.churn, label=plan)
            model.plot(ax=ax, ci_alpha=0.12)
            if name == "survival":
                print(plan, len(group), "12m survival", model.predict(12))
        ax.set_xlim(0, 30)
        save(fig, name)

    def design(frame):
        return pd.get_dummies(frame.plan, dtype=int).join(frame)[FEATURES + ["months", "churn"]]

    fit = design(train)
    x = design(test)[FEATURES]
    cox = CoxPHFitter().fit(fit, "months", "churn")
    aft = WeibullAFTFitter().fit(fit, "months", "churn")
    ph = proportional_hazard_test(cox, fit, time_transform="rank").summary
    ph.to_csv(OUT / "ph_diagnostics.csv")
    print(ph)
    cox.summary.to_csv(OUT / "cox.csv")
    aft.summary.to_csv(OUT / "weibull.csv")
    hr = cox.hazard_ratios_
    lo, hi = np.exp(cox.confidence_intervals_).values.T
    fig, ax = chart("Adjusted churn hazard ratios", "Hazard ratio with 95% CI", "", False)
    ax.axvline(1, ls="--", color="gray")
    ax.errorbar(
        hr,
        ["Plus vs Basic", "Premium vs Basic", "Autopay vs manual", "Referral vs other"],
        xerr=[hr - lo, hi - hr],
        fmt="o",
        capsize=5,
        color="#1564aa",
    )
    ax.margins(y=0.22)
    save(fig, "forest")
    scores = test[["plan"]].copy()
    fig, ax = chart(
        "Predicted retention for new subscribers",
        "Months since signup",
        "Mean survival probability",
    )
    metrics = {}
    for name, model in [("Cox", cox), ("Weibull", aft)]:
        ranking = -cox.predict_partial_hazard(x) if name == "Cox" else aft.predict_median(x)
        metrics[name] = concordance_index(test.months, ranking, test.churn)
        pred = model.predict_survival_function(x, times=np.arange(31))
        for t in [3, 6, 9, 12, 24]:
            scores[f"{name}_S{t}"] = pred.loc[t]
        ax.plot(pred.index, pred.mean(axis=1), label=name, ls="--" if name == "Weibull" else "-")
    km = KaplanMeierFitter().fit(test.months, test.churn)
    km.plot_survival_function(ax=ax, label="Observed (test KM)", ci_show=False)
    ax.set_xlim(0, 30)
    save(fig, "predictions")
    scores.to_csv(OUT / "probabilities.csv")
    pd.Series(metrics, name="test_c_index").to_csv(OUT / "metrics.csv")
    print(metrics)
    active = scores.loc[test.months > 6].copy()
    active["risk"] = 1 - active.Cox_S9 / active.Cox_S6
    active["left_by_9"] = (test.loc[active.index, "months"] <= 9).astype(int)
    active = active.sort_values("risk", ascending=False)
    active.to_csv(OUT / "month6_backtest.csv")
    high = active[active.risk >= active.risk.quantile(0.8)]
    for cohort in [active, high]:
        print(len(cohort), cohort.risk.min(), cohort.risk.mean(), cohort.left_by_9.mean())
    fig, ax = chart(
        "Next three months of churn risk at month six",
        "Conditional Cox risk",
        "Active test subscribers",
        False,
    )
    sns.histplot(active.risk, binwidth=0.01, ax=ax, color="#1564aa")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.axvline(high.risk.min(), color="#c45633", ls="--", label="Priority threshold")
    ax.legend()
    save(fig, "risk")


if __name__ == "__main__":
    run()
