"""Append-only SQLite store. Raw observations are kept, never overwritten,
so any index number can be recomputed from what was seen."""
from __future__ import annotations

import csv
import glob
import gzip
import io
import json
import os
import sqlite3
from typing import Iterable, List

from .models import Observation

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    gpu_model TEXT NOT NULL,
    raw_gpu_name TEXT NOT NULL,
    num_gpus INTEGER NOT NULL,
    usd_per_gpu_hour REAL NOT NULL,
    kind TEXT NOT NULL,
    region TEXT,
    verified INTEGER,
    PRIMARY KEY (source, source_id, observed_at)
);
CREATE INDEX IF NOT EXISTS obs_model_time ON observations (gpu_model, observed_at);
CREATE TABLE IF NOT EXISTS snapshots (
    source TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    meta TEXT NOT NULL,
    PRIMARY KEY (source, observed_at)
);
"""

COLS = [
    "source", "source_id", "observed_at", "gpu_model", "raw_gpu_name",
    "num_gpus", "usd_per_gpu_hour", "kind", "region", "verified",
]


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def save(conn: sqlite3.Connection, obs: Iterable[Observation], meta: dict) -> int:
    rows = [tuple(o.to_row()[c] for c in COLS) for o in obs]
    with conn:
        cur = conn.executemany(
            f"INSERT OR IGNORE INTO observations ({','.join(COLS)}) "
            f"VALUES ({','.join('?' * len(COLS))})",
            rows,
        )
        conn.execute(
            "INSERT OR IGNORE INTO snapshots VALUES (?, ?, ?)",
            (meta["source"], meta["observed_at"], json.dumps(meta, sort_keys=True)),
        )
        return cur.rowcount  # rows actually inserted (duplicates ignored)


def load(conn: sqlite3.Connection, kind: str = "rental_ask") -> List[Observation]:
    cur = conn.execute(
        f"SELECT {','.join(COLS)} FROM observations WHERE kind = ? "
        "ORDER BY observed_at", (kind,)
    )
    out = []
    for row in cur:
        d = dict(zip(COLS, row))
        if d["verified"] is not None:
            d["verified"] = bool(d["verified"])
        out.append(Observation(**d))
    return out


# --- Raw snapshot files -----------------------------------------------------
# The SQLite file is a cache. The source of truth is one small gzipped CSV per
# snapshot under data/raw/, plus its metadata as JSON. These are what get
# committed, so the full history lives in git and anyone can rebuild the
# database from it with `gpuindex rebuild`.


def _stem(observed_at: str) -> str:
    return observed_at.replace(":", "-")


def write_raw(raw_dir: str, obs: List[Observation], meta: dict) -> str:
    os.makedirs(raw_dir, exist_ok=True)
    stem = os.path.join(raw_dir, _stem(meta["observed_at"]))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLS)
    for o in sorted(obs, key=lambda o: (o.gpu_model, o.source_id)):
        r = o.to_row()
        w.writerow(["" if r[c] is None else r[c] for c in COLS])
    # mtime=0 so the same data always gives byte-identical files
    with open(stem + ".csv.gz", "wb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as gz:
            gz.write(buf.getvalue().encode())
    with open(stem + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")
    return stem + ".csv.gz"


def _parse_row(r: dict) -> Observation:
    v = r["verified"]
    return Observation(
        source=r["source"], source_id=r["source_id"], observed_at=r["observed_at"],
        gpu_model=r["gpu_model"], raw_gpu_name=r["raw_gpu_name"],
        num_gpus=int(r["num_gpus"]), usd_per_gpu_hour=float(r["usd_per_gpu_hour"]),
        kind=r["kind"], region=r["region"] or None,
        verified=None if v == "" else v == "True",
    )


def read_raw(raw_dir: str):
    """Yield (observations, meta) for every snapshot file, oldest first."""
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.csv.gz"))):
        with gzip.open(path, "rt", newline="") as f:
            obs = [_parse_row(r) for r in csv.DictReader(f)]
        meta_path = path[: -len(".csv.gz")] + ".meta.json"
        with open(meta_path) as f:
            meta = json.load(f)
        yield obs, meta


def rebuild(conn: sqlite3.Connection, raw_dir: str) -> int:
    n = 0
    for obs, meta in read_raw(raw_dir):
        n += save(conn, obs, meta)
    return n
