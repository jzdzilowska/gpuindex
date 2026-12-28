from gpuindex import store
from gpuindex.models import Observation


def test_save_is_idempotent(tmp_path):
    conn = store.connect(str(tmp_path / "db.sqlite"))
    o = Observation("vast.ai", "1", "2026-12-26T00:00:00Z", "B200", "B200", 8, 3.5, verified=True)
    meta = {"source": "vast.ai", "observed_at": o.observed_at}
    assert store.save(conn, [o], meta) == 1
    assert store.save(conn, [o], meta) == 0
    assert store.load(conn) == [o]


def test_raw_files_round_trip_and_rebuild(tmp_path):
    raw = str(tmp_path / "raw")
    obs = [
        Observation("vast.ai", "2", "2026-12-26T15:54:49Z", "H100 SXM", "H100 SXM", 8, 2.0,
                    region="Texas, US", verified=True),
        Observation("vast.ai", "1", "2026-12-26T15:54:49Z", "RTX 4090", "RTX 4090", 1, 0.47),
    ]
    meta = {"source": "vast.ai", "observed_at": "2026-12-26T15:54:49Z", "models": {}}
    path = store.write_raw(raw, obs, meta)
    first = open(path, "rb").read()
    store.write_raw(raw, list(reversed(obs)), meta)
    assert open(path, "rb").read() == first  # deterministic bytes

    ((back, back_meta),) = list(store.read_raw(raw))
    assert sorted(back, key=lambda o: o.source_id) == sorted(obs, key=lambda o: o.source_id)
    assert back_meta == meta

    conn = store.connect(str(tmp_path / "db.sqlite"))
    assert store.rebuild(conn, raw) == 2
    assert store.rebuild(conn, raw) == 0
