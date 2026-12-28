"""Vast.ai marketplace adapter.

Reads Vast.ai's public offers endpoint (no API key). What we learned by
probing it on 2026-12-26, which the code relies on:

* `dph_base` is the asking price, USD per hour, for the whole offer: a
  4x RTX 4090 offer at 1.76 is 0.44 per GPU-hour. `dph_total` adds storage
  and so is not used.
* A query returns at most ~64 offers and still says `truncated: false`.
  To see the whole market we split any saturated query by price range
  (`dph_base` gte/lt filters work) until each slice is under the cap.
* The same offer can come back in more than one slice, so we dedupe by id.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

from ..models import Observation
from ..normalize import canonical

URL = "https://console.vast.ai/api/v0/bundles/?q="
SOURCE = "vast.ai"
CAP = 60  # treat a response this large as possibly cut off by the server
MIN_WIDTH = 0.01  # USD/hr; stop splitting below this and flag the slice
MAX_PRICE = 1000.0

Fetch = Callable[[dict], List[dict]]


def fetch(filters: dict, timeout: float = 60.0, pause: float = 0.5) -> List[dict]:
    url = URL + urllib.parse.quote(json.dumps(filters))
    req = urllib.request.Request(url, headers={"User-Agent": "gpuindex/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.load(resp)
    time.sleep(pause)  # be polite: this is someone else's free endpoint
    return body.get("offers", [])


def parse_offer(offer: dict, observed_at: str) -> Optional[Observation]:
    try:
        n = int(offer["num_gpus"])
        price = float(offer["dph_base"])
        raw = str(offer["gpu_name"])
    except (KeyError, TypeError, ValueError):
        return None
    if n <= 0 or price <= 0 or offer.get("rentable") is False:
        return None
    verification = offer.get("verification")
    return Observation(
        source=SOURCE,
        source_id=str(offer.get("id")),
        observed_at=observed_at,
        gpu_model=canonical(raw),
        raw_gpu_name=raw,
        num_gpus=n,
        usd_per_gpu_hour=price / n,
        region=offer.get("geolocation"),
        verified=None if verification is None else verification == "verified",
    )


def _collect_model(
    model: str, get: Fetch, lo: float, hi: float, out: Dict[str, dict], meta: dict
) -> None:
    filters = {
        "gpu_name": {"eq": model},
        "rentable": {"eq": True},
        "dph_base": {"gte": lo, "lt": hi},
    }
    offers = get(filters)
    meta["requests"] += 1
    if len(offers) >= CAP:
        if hi - lo > MIN_WIDTH:
            mid = (lo + hi) / 2
            _collect_model(model, get, lo, mid, out, meta)
            _collect_model(model, get, mid, hi, out, meta)
            return
        meta["truncated_slices"].append([lo, hi])
    for o in offers:
        out[str(o.get("id"))] = o


def collect(
    models: List[str], observed_at: str, get: Fetch = fetch
) -> Tuple[List[Observation], dict]:
    """Every rentable offer for each model, deduped, plus a record of how."""
    observations: List[Observation] = []
    meta = {"source": SOURCE, "observed_at": observed_at, "models": {}}
    for model in models:
        offers: Dict[str, dict] = {}
        m = {"requests": 0, "truncated_slices": []}
        _collect_model(model, get, 0.0, MAX_PRICE, offers, m)
        parsed = [parse_offer(o, observed_at) for o in offers.values()]
        kept = [p for p in parsed if p is not None]
        m["offers"] = len(offers)
        m["kept"] = len(kept)
        meta["models"][model] = m
        observations.extend(kept)
    return observations, meta
