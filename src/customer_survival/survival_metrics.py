"""Censoring-aware survival metrics using event-time product limits."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from itertools import groupby
from math import isfinite


class ProductLimit:
    """Product-limit estimate for event survival or censoring survival."""

    def __init__(
        self, times: Iterable[float], events: Iterable[int], *, reverse: bool = False
    ) -> None:
        """Reverse KM removes tied failures before counting censorings."""
        pairs = sorted(zip(times, events, strict=True))
        if not pairs:
            raise ValueError("Empty survival cohort")
        self.times, self.values = [], []
        remaining, survival = len(pairs), 1.0
        for time, rows in groupby(pairs, key=lambda row: row[0]):
            marks = [event for _, event in rows]
            failures = sum(marks)
            censored = len(marks) - failures
            if reverse:
                if censored:
                    survival *= 1 - censored / (remaining - failures)
            else:
                survival *= 1 - failures / remaining
            self.times.append(time)
            self.values.append(survival)
            remaining -= len(marks)

    def at(self, time: float, *, left: bool = False) -> float:
        """Return the step function at the given time or its left limit."""
        index = (bisect_left if left else bisect_right)(self.times, time) - 1
        return self.values[index] if index >= 0 else 1.0


def brier_losses(
    times: Iterable[float],
    events: Iterable[int],
    predictions: Iterable[float],
    horizon: float,
    censoring: ProductLimit,
) -> list[float]:
    """Return per-customer IPCW contributions, including zero for early censoring."""
    if horizon >= censoring.times[-1] or censoring.at(horizon) <= 0:
        raise ValueError("Horizon lacks training follow-up support")
    losses = []
    for time, event, prediction in zip(times, events, predictions, strict=True):
        if not isfinite(prediction) or not 0 <= prediction <= 1:
            raise ValueError("Survival probabilities must be in [0, 1]")
        if event and time <= horizon:
            loss = prediction**2 / censoring.at(time, left=True)
        elif time > horizon:
            loss = (1 - prediction) ** 2 / censoring.at(horizon)
        else:
            loss = 0.0
        losses.append(loss)
    return losses


def supported_horizon(
    train_times: Iterable[float],
    test_times: Iterable[float],
    censoring: ProductLimit,
    horizon: float,
    minimum: int = 20,
) -> bool:
    """Require at-risk support in both cohorts and limit extreme IPCW weights."""
    return (
        sum(time >= horizon for time in train_times) >= minimum
        and sum(time >= horizon for time in test_times) >= minimum
        and horizon < censoring.times[-1]
        and censoring.at(horizon) >= 0.05
    )
