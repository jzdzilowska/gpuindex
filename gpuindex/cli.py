from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone

from . import index, store, valuation
from .normalize import DEFAULT_VAST_MODELS
from .sources import vast

DEFAULT_DB = "data/gpuindex.sqlite"
RAW_DIR = "data/raw"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def cmd_collect(a) -> int:
    t = _now()
    obs, meta = vast.collect(a.models or DEFAULT_VAST_MODELS, t)
    failed = 0
    for model, m in meta["models"].items():
        flag = "  (some slices still capped)" if m["truncated_slices"] else ""
        if "error" in m:
            failed += 1
            flag = f"  FAILED, left out: {m['error']}"
        print(f"{model:<12} {m['kept']:>5} offers  {m['requests']:>3} requests{flag}")
    if failed == len(meta["models"]):
        print("every model failed; nothing saved", file=sys.stderr)
        return 1
    n = store.save(store.connect(a.db), obs, meta)
    path = store.write_raw(a.raw_dir, obs, meta)
    print(f"saved {n} observations at {t} -> {path}")
    return 0


def cmd_rebuild(a) -> int:
    n = store.rebuild(store.connect(a.db), a.raw_dir)
    print(f"loaded {n} new observations from {a.raw_dir}")
    return 0


def _points(db: str):
    return index.compute(store.load(store.connect(db)))


def cmd_index(a) -> int:
    pts = _points(a.db)
    if not pts:
        print("no data yet: run `gpuindex collect` first", file=sys.stderr)
        return 1
    t = max(p.observed_at for p in pts)
    print(f"GPU rental asks, USD per GPU-hour, snapshot {t} (source: vast.ai)\n")
    print(f"{'model':<12} {'median':>7} {'p25':>7} {'p75':>7} {'GPUs':>6} {'offers':>7}")
    for p in sorted((p for p in pts if p.observed_at == t), key=lambda p: -p.median):
        print(f"{p.gpu_model:<12} {p.median:>7.2f} {p.p25:>7.2f} {p.p75:>7.2f} "
              f"{p.gpus:>6} {p.offers:>7}")
    return 0


def cmd_export(a) -> int:
    pts = index.daily(_points(a.db))
    fields = list(asdict(pts[0]).keys()) if pts else []
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for p in pts:
            w.writerow(asdict(p))
    print(f"wrote {len(pts)} rows to {a.out}")
    return 0


def cmd_value(a) -> int:
    pts = _points(a.db)
    price = a.price
    if price is None:
        p = index.latest(pts, a.model)
        if p is None:
            print(f"no index data for {a.model!r}; pass --price", file=sys.stderr)
            return 1
        price = p.median
    decline = a.decline
    if decline is None:
        series = [(p.observed_at, p.median) for p in index.daily(pts) if p.gpu_model == a.model]
        try:
            decline = valuation.fit_monthly_decline(series)
        except ValueError as e:
            print(f"cannot fit price decline yet ({e}); pass --decline", file=sys.stderr)
            return 1
    v = valuation.implied_value(price, decline, a.utilization, a.opex, a.discount_rate, a.months)
    print(json.dumps({
        "model": a.model, "usd_per_gpu_hour": round(price, 4),
        "monthly_decline": round(decline, 4), "utilization": a.utilization,
        "opex_per_hour": a.opex, "discount_rate": a.discount_rate, "months": a.months,
        "implied_value_usd": round(v, 2),
    }, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gpuindex", description=__doc__)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--raw-dir", default=RAW_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="snapshot current marketplace prices")
    c.add_argument("--models", nargs="*", help="Vast.ai GPU names (default: all tracked)")
    c.set_defaults(fn=cmd_collect)

    sub.add_parser("rebuild", help="load data/raw/ snapshot files into the database").set_defaults(fn=cmd_rebuild)

    sub.add_parser("index", help="print the latest index").set_defaults(fn=cmd_index)

    e = sub.add_parser("export", help="write the daily index series to CSV")
    e.add_argument("--out", default="data/index.csv")
    e.set_defaults(fn=cmd_export)

    v = sub.add_parser("value", help="implied value of one GPU")
    v.add_argument("--model", required=True)
    v.add_argument("--utilization", type=float, required=True, help="0..1")
    v.add_argument("--opex", type=float, required=True, help="USD per GPU-hour")
    v.add_argument("--discount-rate", type=float, required=True, help="annual, e.g. 0.12")
    v.add_argument("--months", type=int, required=True)
    v.add_argument("--decline", type=float, help="monthly price decline; fitted if omitted")
    v.add_argument("--price", type=float, help="USD per GPU-hour; latest index if omitted")
    v.set_defaults(fn=cmd_value)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
