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


class _Resp:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        import io
        return io.BytesIO(self.body)

    def __exit__(self, *a):
        return False


def _http_error(code, retry_after=None):
    import email.message
    import urllib.error
    h = email.message.Message()
    if retry_after is not None:
        h["Retry-After"] = retry_after
    return urllib.error.HTTPError("u", code, "err", h, None)


def test_fetch_retries_rate_limits_and_honours_retry_after():
    calls, waits = [], []

    def opener(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise _http_error(429, "7")
        if len(calls) == 2:
            raise _http_error(503)
        return _Resp({"offers": [{"id": 1}]})

    out = vast.fetch({}, pause=0, sleep=waits.append, opener=opener)
    assert out == [{"id": 1}]
    assert waits == [7.0, 4.0, 0]  # Retry-After, then backoff, then the pause


def test_fetch_gives_up_and_does_not_retry_client_errors():
    import urllib.error
    import pytest

    def always_429(req, timeout):
        raise _http_error(429)

    with pytest.raises(urllib.error.HTTPError):
        vast.fetch({}, retries=2, sleep=lambda s: None, opener=always_429)

    n = []

    def bad_request(req, timeout):
        n.append(1)
        raise _http_error(400)

    with pytest.raises(urllib.error.HTTPError):
        vast.fetch({}, sleep=lambda s: None, opener=bad_request)
    assert len(n) == 1


def test_one_failing_model_is_left_out_not_fatal():
    def fake(filters):
        if filters["gpu_name"]["eq"] == "B200":
            raise RuntimeError("boom")
        return [{"id": 1, "gpu_name": "RTX 4090", "num_gpus": 1, "dph_base": 0.5}]

    obs, meta = vast.collect(["B200", "RTX 4090"], T, get=fake)
    assert [o.gpu_model for o in obs] == ["RTX 4090"]
    assert "boom" in meta["models"]["B200"]["error"]
    assert "error" not in meta["models"]["RTX 4090"]
