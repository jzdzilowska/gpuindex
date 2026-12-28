"""Implied value of one GPU: discounted future rental income.

    value = sum over months m = 1..H of
            HOURS_PER_MONTH * max(0, u * p0 * (1 - d)^m - c) / (1 + r)^(m / 12)

    p0  today's index price, USD per GPU-hour
    d   monthly price decline (fitted from index history, or given)
    u   utilisation, share of hours actually rented
    c   operating cost per wall-clock GPU-hour (power, hosting, fees)
    r   annual discount rate
    H   horizon in months

A month whose income does not cover its costs counts as zero, not a loss:
an owner can switch the machine off. No residual (scrap) value is added.

Every assumption is an explicit argument. There are no hidden defaults,
because the defaults are exactly what a lender would argue about.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import List, Sequence, Tuple

HOURS_PER_MONTH = 8760 / 12
DAYS_PER_MONTH = 365.25 / 12
MIN_HISTORY_DAYS = 28
MIN_HISTORY_POINTS = 14


def implied_value(
    price: float, monthly_decline: float, utilization: float,
    opex_per_hour: float, discount_rate: float, months: int,
) -> float:
    if price < 0 or opex_per_hour < 0 or months < 0:
        raise ValueError("price, opex and months must be non-negative")
    if not 0 <= utilization <= 1:
        raise ValueError("utilization must be in [0, 1]")
    if not -1 < monthly_decline < 1:
        raise ValueError("monthly_decline must be in (-1, 1)")
    if discount_rate <= -1:
        raise ValueError("discount_rate must be > -1")
    total = 0.0
    for m in range(1, months + 1):
        p = price * (1 - monthly_decline) ** m
        net = max(0.0, utilization * p - opex_per_hour) * HOURS_PER_MONTH
        total += net / (1 + discount_rate) ** (m / 12)
    return total


def fit_monthly_decline(series: Sequence[Tuple[str, float]]) -> float:
    """Least-squares fit of log(price) against time on daily index values.

    Returns the monthly decline d (positive means prices are falling).
    Refuses to fit on too little history, rather than returning a number
    that looks precise and is not.
    """
    pts: List[Tuple[float, float]] = []
    for ts, price in series:
        if price <= 0:
            continue
        t = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() / 86400
        pts.append((t, math.log(price)))
    if len(pts) < MIN_HISTORY_POINTS:
        raise ValueError(
            f"need at least {MIN_HISTORY_POINTS} daily points, have {len(pts)}")
    span = max(t for t, _ in pts) - min(t for t, _ in pts)
    if span < MIN_HISTORY_DAYS:
        raise ValueError(
            f"need at least {MIN_HISTORY_DAYS} days of history, have {span:.1f}")
    n = len(pts)
    mt = sum(t for t, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((t - mt) ** 2 for t, _ in pts)
    sxy = sum((t - mt) * (y - my) for t, y in pts)
    slope_per_day = sxy / sxx
    return 1 - math.exp(slope_per_day * DAYS_PER_MONTH)
