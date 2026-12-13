"""Scenario economics for an absolute retention lift among contacted customers."""

import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence


def campaign(
    population: int,
    target: float,
    contact: float,
    incentive: float,
    redemption: float,
    margin: float,
    uplift: float,
) -> dict[str, int | float | None]:
    """Rates are fractions. Redemption is among contacts, regardless of outcome."""
    if not isinstance(population, int) or population < 0:
        raise ValueError("Population must be a nonnegative integer")
    if any(not 0 <= rate <= 1 for rate in (target, redemption, uplift)):
        raise ValueError("Rates must be in [0, 1]")
    if any(not math.isfinite(value) or value < 0 for value in (contact, incentive, margin)):
        raise ValueError("Costs and margin must be finite and nonnegative")
    audience = math.floor(population * target)
    cost = audience * (contact + incentive * redemption)
    retained = audience * uplift
    contribution = retained * margin
    profit = contribution - cost
    return dict(
        audience=audience,
        cost=cost,
        retained=retained,
        contribution=contribution,
        profit=profit,
        roi=profit / cost if cost else None,
        break_even=cost / (audience * margin) if audience and margin else None,
    )


def risk_segments(
    scores: Iterable[float],
    reference: Iterable[float],
) -> tuple[list[str], list[float]]:
    """Use training quartiles. Equal scores always receive the same label."""
    ordered = sorted(reference)
    if not ordered:
        raise ValueError("A reference population is required")
    cutoffs = [ordered[math.ceil(q * len(ordered)) - 1] for q in (0.25, 0.5, 0.75)]
    labels = ("Low", "Medium", "High", "Critical")
    return [labels[bisect_left(cutoffs, score)] for score in scores], cutoffs


def outcome_at(time: float, event: int, horizon: float) -> str:
    """Classify the observed outcome using an inclusive horizon."""
    if event and time <= horizon:
        return "churned"
    if time >= horizon:
        return "active"
    return "unknown"


def outreach(
    scores: Sequence[float],
    statuses: Sequence[str],
    fraction: float,
) -> dict[str, int | float | None]:
    """Include all cutoff ties. Capture and lift describe observed churn only."""
    if len(scores) != len(statuses) or not scores or not 0 < fraction <= 1:
        raise ValueError("Provide paired scores/outcomes and capacity in (0, 1]")
    cutoff = sorted(scores, reverse=True)[math.ceil(len(scores) * fraction) - 1]
    selected = [status for score, status in zip(scores, statuses) if score >= cutoff]
    churn = statuses.count("churned")
    captured = selected.count("churned")
    capture = captured / churn if churn else None
    return dict(
        capacity=fraction,
        selected=len(selected),
        observed_churn=captured,
        unknown_selected=selected.count("unknown"),
        unknown_total=statuses.count("unknown"),
        capture_observed=capture,
        lift_observed=capture / (len(selected) / len(scores)) if churn else None,
    )
