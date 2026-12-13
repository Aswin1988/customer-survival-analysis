"""Dataset B generated at a day-90 subscription landmark."""

import numpy as np
import pandas as pd

FEATURES = [
    "monthly_value",
    "engagement_frequency",
    "days_since_activity",
    "payment_failures",
    "support_tickets",
    "discount_dependency",
    "contract_months",
    "adoption",
    "satisfaction",
]


def simulate_behaviour(n: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Return n eligible customers with post-landmark durations in days.

    Candidate signup attributes precede an eligibility gate for early losses.
    Activity, billing and survey summaries describe days 0 through 89.
    Outcome follow-up starts on day 90.
    """
    rng = np.random.default_rng(seed)
    size = n * 2
    plan = rng.choice(["Basic", "Plus", "Premium"], size, p=[0.52, 0.33, 0.15])
    channel = rng.choice(["Organic", "Paid", "Referral", "Partner"], size)
    fit = rng.normal(0.2 * (channel == "Referral"), 1)
    contract = rng.choice([1, 6, 12], size, p=[0.55, 0.2, 0.25])
    financially_stretched = rng.normal(0.45 * (channel == "Paid"), 1)
    price = np.select([plan == "Basic", plan == "Plus"], [19, 39], default=69)
    discount = np.clip(0.28 + 0.18 * financially_stretched + rng.normal(0, 0.14, size), 0, 1)
    eligible = rng.random(size) < 1 / (
        1 + np.exp(-(2 + 0.65 * fit - 0.35 * financially_stretched + 0.45 * (contract > 1)))
    )
    ix = np.flatnonzero(eligible)[:n]
    if len(ix) < n:
        raise RuntimeError("Insufficient eligible candidates")
    fit, discount, contract, price, plan, channel, stress = [
        v[ix] for v in (fit, discount, contract, price, plan, channel, financially_stretched)
    ]
    activity_rate = np.exp(np.clip(0.95 + 0.45 * fit, -1.5, 2.5))
    # One activity process supplies both count and recency over the same window.
    activity = rng.poisson(activity_rate[:, None] / 7, size=(n, 90)) > 0
    engagement = activity.sum(axis=1) * 7 / 90
    recency = np.where(activity.any(axis=1), 1 + activity[:, ::-1].argmax(axis=1), 90)
    failures = rng.binomial(3, 1 / (1 + np.exp(2.9 - 0.65 * stress)))
    tickets = rng.poisson(np.exp(np.clip(-0.4 + 0.25 * failures - 0.28 * fit, -2, 2)))
    adoption = np.clip(50 + 12 * fit + 4 * engagement + rng.normal(0, 12, n), 0, 100)
    satisfaction = np.clip(72 + 9 * fit - 3 * tickets + rng.normal(0, 11, n), 0, 100)
    monthly = (price * (1 - 0.25 * discount)).round(2)

    # A post-landmark hazard with unobserved heterogeneity and contract timing.
    log_rate = (
        0.018 * (recency - 7)
        + 0.24 * failures
        - 0.009 * (adoption - 60)
        - 0.012 * (satisfaction - 70)
        + 0.55 * discount
        + 0.009 * (monthly - 30)
        + rng.normal(0, 0.45, n)
    )
    monthly_rate = np.exp(log_rate) / 330
    remaining_contract = np.maximum(contract * 30 - 90, 0)
    initial_rate = monthly_rate * np.where(remaining_contract > 0, 0.55, 1)
    draw = rng.exponential(size=n)
    initial_hazard = initial_rate * remaining_contract
    lifetime = np.where(
        draw <= initial_hazard,
        draw / initial_rate,
        remaining_contract + (draw - initial_hazard) / monthly_rate,
    )
    cutoff = rng.uniform(45, 840, n)
    return pd.DataFrame(
        dict(
            plan=plan,
            acquisition_channel=channel,
            monthly_value=monthly,
            engagement_frequency=engagement,
            days_since_activity=recency,
            payment_failures=failures,
            support_tickets=tickets,
            discount_dependency=discount,
            contract_months=contract,
            adoption=adoption,
            satisfaction=satisfaction,
            followup=np.minimum(lifetime, cutoff),
            event=(lifetime <= cutoff).astype(int),
        ),
        index=pd.Index(ix + 1, name="customer"),
    )
