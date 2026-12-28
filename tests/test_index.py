import pytest

from gpuindex import index
from gpuindex.models import Observation


def ob(price, n=1, t="2026-12-26T00:00:00Z", model="H100 SXM", i=[0]):
    i[0] += 1
    return Observation("test", str(i[0]), t, model, model, n, price)


def test_weighted_quantile_by_hand():
    assert index.weighted_quantile([1, 2, 3], [1, 1, 1], 0.5) == 2
    # one 8-GPU offer at $3 outweighs two 1-GPU offers at $1
    assert index.weighted_quantile([1, 1, 3], [1, 1, 8], 0.5) == 3
    with pytest.raises(ValueError):
        index.weighted_quantile([], [], 0.5)


def test_median_ignores_junk_asks():
    obs = [ob(2.0) for _ in range(9)] + [ob(13.33)]
    (p,) = index.compute(obs)
    assert p.median == 2.0 and p.gpus == 10


def test_too_few_gpus_publishes_nothing():
    assert index.compute([ob(2.0, n=4)]) == []


def test_daily_keeps_last_snapshot():
    obs = [ob(2.0, n=8, t="2026-12-26T01:00:00Z"), ob(3.0, n=8, t="2026-12-26T23:00:00Z")]
    (p,) = index.daily(index.compute(obs))
    assert p.median == 3.0
