import json
from pathlib import Path

from gpuindex.sources import vast

FIX = json.loads((Path(__file__).parent / "fixtures/vast_offers.json").read_text())["offers"]
T = "2026-12-26T00:00:00Z"


def test_parse_real_offer_is_per_gpu():
    # Fixture rows are trimmed real Vast.ai offers from 2026-12-26.
    o = next(x for x in FIX if x["num_gpus"] == 4 and x["gpu_name"] == "RTX 4090")
    obs = vast.parse_offer(o, T)
    assert obs.usd_per_gpu_hour == o["dph_base"] / 4
    assert obs.gpu_model == "RTX 4090" and obs.kind == "rental_ask"


def test_parse_rejects_bad_rows():
    assert vast.parse_offer({"gpu_name": "X", "num_gpus": 0, "dph_base": 1}, T) is None
    assert vast.parse_offer({"gpu_name": "X", "num_gpus": 1, "dph_base": 0}, T) is None
    assert vast.parse_offer({"gpu_name": "X", "num_gpus": 1}, T) is None
    assert vast.parse_offer(
        {"gpu_name": "X", "num_gpus": 1, "dph_base": 1, "rentable": False}, T) is None


def test_collect_splits_saturated_queries_and_dedupes():
    # A fake market of 200 offers spread over $0..$2, served with the same
    # 64-row cap the real endpoint has.
    market = [{"id": i, "gpu_name": "RTX 4090", "num_gpus": 1,
               "dph_base": 0.01 * i, "rentable": True} for i in range(1, 201)]

    def fake(filters):
        lo, hi = filters["dph_base"]["gte"], filters["dph_base"]["lt"]
        hits = [o for o in market if lo <= o["dph_base"] < hi]
        return (hits + hits[:1])[:64]  # cap, plus a duplicate to dedupe

    obs, meta = vast.collect(["RTX 4090"], T, get=fake)
    assert len(obs) == 200
    assert meta["models"]["RTX 4090"]["requests"] > 1
    assert meta["models"]["RTX 4090"]["truncated_slices"] == []


def test_collect_flags_slices_it_cannot_split():
    # 100 offers at the same price can never be split under the cap.
    market = [{"id": i, "gpu_name": "B200", "num_gpus": 1, "dph_base": 3.0,
               "rentable": True} for i in range(100)]

    def fake(filters):
        lo, hi = filters["dph_base"]["gte"], filters["dph_base"]["lt"]
        return [o for o in market if lo <= o["dph_base"] < hi][:64]

    obs, meta = vast.collect(["B200"], T, get=fake)
    assert meta["models"]["B200"]["truncated_slices"]
    assert len(obs) == 64
