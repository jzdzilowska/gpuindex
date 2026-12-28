import math

import pytest

from gpuindex import valuation as v


def test_one_month_by_hand():
    # 1 month, no decline, no discount: 730 h * (0.5 * 2.0 - 0.2) = 584
    assert v.implied_value(2.0, 0, 0.5, 0.2, 0, 1) == pytest.approx(730 * 0.8)


def test_unprofitable_months_count_as_zero():
    assert v.implied_value(1.0, 0, 0.5, 1.0, 0.1, 24) == 0


def test_decline_and_discount_lower_value():
    flat = v.implied_value(2.0, 0, 0.7, 0.3, 0, 36)
    assert v.implied_value(2.0, 0.03, 0.7, 0.3, 0, 36) < flat
    assert v.implied_value(2.0, 0, 0.7, 0.3, 0.12, 36) < flat


def test_rejects_nonsense_inputs():
    with pytest.raises(ValueError):
        v.implied_value(2.0, 0, 1.5, 0.3, 0.1, 12)


def test_fit_recovers_known_decline():
    d = 0.03
    k = math.log(1 - d) / v.DAYS_PER_MONTH
    series = [(f"2026-11-{day:02d}T00:00:00Z", 2.0 * math.exp(k * day)) for day in range(1, 31)]
    assert v.fit_monthly_decline(series) == pytest.approx(d, abs=1e-9)


def test_fit_refuses_short_history():
    series = [(f"2026-12-{day:02d}T00:00:00Z", 2.0) for day in range(1, 11)]
    with pytest.raises(ValueError):
        v.fit_monthly_decline(series)
