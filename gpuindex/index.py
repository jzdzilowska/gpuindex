"""Turn raw observations into index numbers.

Method (kept deliberately simple, so it can be checked by hand):

* One index value per (snapshot, GPU model, kind).
* Each offer is weighted by its GPU count, so the index is the price of the
  median *available GPU-hour*, not the median listing.
* We publish the weighted median with the 25th and 75th percentiles. Medians
  ignore the junk asks marketplaces always carry (e.g. a 4090 at $13/hr).
* Fewer than MIN_GPUS GPUs on offer: no value is published for that model.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .models import Observation

MIN_GPUS = 8


@dataclass(frozen=True)
class IndexPoint:
    observed_at: str
    gpu_model: str
    kind: str
    gpus: int
    offers: int
    p25: float
    median: float
    p75: float


def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    """Lower weighted quantile: the smallest value whose cumulative weight
    reaches q of the total. Exact on the data, no interpolation."""
    if not values or len(values) != len(weights):
        raise ValueError("values and weights must be non-empty and equal length")
    if not 0 <= q <= 1:
        raise ValueError("q must be in [0, 1]")
    pairs = sorted(zip(values, weights))
    total = float(sum(w for _, w in pairs))
    if total <= 0:
        raise ValueError("total weight must be positive")
    target = q * total
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= target - 1e-12:
            return v
    return pairs[-1][0]


def compute(obs: Iterable[Observation], min_gpus: int = MIN_GPUS) -> List[IndexPoint]:
    groups: Dict[Tuple[str, str, str], List[Observation]] = defaultdict(list)
    for o in obs:
        groups[(o.observed_at, o.gpu_model, o.kind)].append(o)
    points = []
    for (t, model, kind), g in sorted(groups.items()):
        gpus = sum(o.num_gpus for o in g)
        if gpus < min_gpus:
            continue
        v = [o.usd_per_gpu_hour for o in g]
        w = [o.num_gpus for o in g]
        points.append(IndexPoint(
            observed_at=t, gpu_model=model, kind=kind, gpus=gpus, offers=len(g),
            p25=weighted_quantile(v, w, 0.25),
            median=weighted_quantile(v, w, 0.5),
            p75=weighted_quantile(v, w, 0.75),
        ))
    return points


def daily(points: Iterable[IndexPoint]) -> List[IndexPoint]:
    """Keep the last snapshot of each UTC day per model."""
    last: Dict[Tuple[str, str, str], IndexPoint] = {}
    for p in sorted(points, key=lambda p: p.observed_at):
        last[(p.observed_at[:10], p.gpu_model, p.kind)] = p
    return sorted(last.values(), key=lambda p: (p.gpu_model, p.observed_at))


def latest(points: Iterable[IndexPoint], model: str) -> Optional[IndexPoint]:
    ps = [p for p in points if p.gpu_model == model]
    return max(ps, key=lambda p: p.observed_at) if ps else None
