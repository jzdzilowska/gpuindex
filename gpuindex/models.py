from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass(frozen=True)
class Observation:
    """One price quote for GPU compute, normalised to USD per GPU-hour.

    `kind` says what the number is. Today every source gives asking prices
    for rentals ("rental_ask"), which are not cleared trades. Keep the kinds
    apart: an index that mixes asks, trades and resale prices is not
    comparable over time.
    """

    source: str
    source_id: str
    observed_at: str  # ISO-8601 UTC, the snapshot time, not the listing time
    gpu_model: str  # canonical name, see normalize.py
    raw_gpu_name: str
    num_gpus: int
    usd_per_gpu_hour: float
    kind: str = "rental_ask"
    region: Optional[str] = None
    verified: Optional[bool] = None

    def to_row(self) -> dict:
        return asdict(self)
