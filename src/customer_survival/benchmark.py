"""Original Dataset A statistical benchmark generator."""

import numpy as np
import pandas as pd


def simulate(n: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate the original independent-censoring subscription cohort."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(["Basic", "Plus", "Premium"], n, p=[0.5, 0.3, 0.2])
    auto = rng.binomial(1, 0.55, n)
    referral = rng.binomial(1, 0.3, n)
    log_hazard = -0.5 * (plan == "Plus") - 0.95 * (plan == "Premium") - 0.72 * auto - 0.3 * referral
    lifetime = 12 * rng.weibull(1.25, n) * np.exp(-log_hazard / 1.25)
    cutoff = rng.uniform(9, 36, n)
    df = pd.DataFrame(
        dict(
            plan=plan,
            Autopay=auto,
            Referral=referral,
            months=np.minimum(lifetime, cutoff),
            churn=(lifetime <= cutoff).astype(int),
        )
    )
    df.index = pd.RangeIndex(1, n + 1, name="subscriber")
    return df
