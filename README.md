# gpuindex

An open, reproducible price index for GPU compute, and the implied value of
the hardware behind it.

Anyone lending against GPUs has to answer one question: what is this H100
worth in three years? Today the answers sit in private spreadsheets. This
project publishes the inputs (the raw prices), the method (about 650 lines of
stdlib Python, docstrings included) and the output, so anyone can check them.

```
GPU rental asks, USD per GPU-hour, snapshot 2026-12-26T15:54:49Z (source: vast.ai)

model         median     p25     p75   GPUs  offers
B300            8.75    8.75    9.95    221      59
B200            7.81    7.50    8.24    110      30
H200 NVL        3.80    3.53    4.40    148      61
H200            3.30    3.30    4.21     34      15
H100 NVL        2.63    2.39    2.63      8       5
H100 PCIe       2.53    2.53    2.53     15       9
H100 SXM        2.00    2.00    3.14     32      15
A100 SXM4       0.93    0.53    1.33    193      77
A100 PCIe       0.83    0.64    0.89    165      78
L40             0.80    0.80    0.83     14       6
L40S            0.67    0.47    0.73     80      28
RTX 5090        0.65    0.56    0.80    973     394
RTX 4090        0.47    0.43    0.53    927     360
RTX 3090        0.20    0.17    0.24    507     242
```

## Quick start

```bash
uv run gpuindex rebuild      # load the committed history into a local database
uv run gpuindex collect      # snapshot the market (about 3 minutes)
uv run gpuindex index        # print the latest index
uv run gpuindex export       # daily series to data/index.csv
uv run --with pytest python -m pytest
```

No dependencies beyond the Python standard library (3.9+).

## Method

**What is measured.** Today's only source is Vast.ai's public offers
endpoint. Every number is an *asking price for a rental*, not a cleared trade
and not a resale price. Each observation carries a `kind` so that trades and
resale data can be added later without being mixed into the same series.

**Getting the whole market.** The endpoint returns at most about 64 offers
per query and still reports `truncated: false`. `collect` asks for each GPU
model separately, and any query that comes back full is split in half by
price range, recursively, until every slice is under the cap. Offers that
appear in more than one slice are deduplicated by id. A slice that cannot be
split any further is recorded in the snapshot's metadata, not hidden.

**Per-GPU price.** `dph_base` is the price of the whole offer, so the
per-GPU price is `dph_base / num_gpus`. This is inferred from the data
(4x RTX 4090 at $1.76/hr gives $0.44 per GPU-hour), not from Vast
documentation.

**Index value.** For each snapshot and model: the median, 25th and 75th
percentile of price, **weighted by GPU count**, meaning the price of the
median available GPU-hour. Medians ignore the junk asks every marketplace
carries (the 2026-12-26 snapshot had an RTX 4090 at $13.33/hr). A model with
fewer than 8 GPUs on offer gets no value. The daily series keeps the last
snapshot of each UTC day.

**Raw data is kept.** Every snapshot is saved as a small gzipped CSV in
`data/raw/` (about 14 KB a day), with a `.meta.json` file recording how it
was collected: requests made, and any price slices that were still capped.
Those files are committed to git and are the source of truth. The SQLite
database is only a cache, rebuilt from them with `gpuindex rebuild`, so every
published number can be recomputed from what was actually seen.

**Daily collection.** `.github/workflows/collect.yml` runs once a day at
06:17 UTC, and can also be started by hand from the Actions tab. It runs the
tests, rebuilds the database, takes a snapshot, re-exports
`data/index.csv`, and commits the new files.

## Implied value of one GPU

```
value = Σ_{m=1..H} 730 h × max(0, u × p0 × (1 − d)^m − c) / (1 + r)^(m/12)
```

`p0` is the index price, `d` the monthly price decline, `u` utilisation, `c`
operating cost per GPU-hour, `r` the annual discount rate and `H` the horizon
in months. A month that loses money counts as zero, because the owner can
switch the machine off. No scrap value is added.

Every assumption is a required flag. None has a default, because the
defaults are exactly what a lender would argue about:

```bash
uv run gpuindex value --model "H100 SXM" \
  --utilization 0.7 --opex 0.25 --discount-rate 0.12 --months 36 --decline 0.03
```

The inputs above are illustrative, not estimates. Leave out `--decline` and
it is fitted from the index history (a log-linear least-squares fit). The
fit refuses to run on less than 14 daily points covering 28 days.

## Known limits

- **Asks, not trades.** Listed prices can sit above what actually clears,
  especially for idle supply.
- **One marketplace.** Vast.ai is mostly independent hosts. Hyperscaler and
  neocloud contract prices are not in the data, and they are what large
  borrowers pay.
- **Thin models.** H100 NVL had 8 GPUs on offer in the first snapshot, right
  at the publishing threshold. Read the `gpus` column before reading the
  median.
- **`gpu_frac`.** Some offers report `gpu_frac` below 1, and what it means is
  not yet understood. Those offers are currently included as-is.
- **Terms of use.** Vast.ai's Terms of Use (vast.ai/terms, read 2026-12-28)
  forbid automated collection to compile a dataset or index, and forbid using
  its pricing data for any index or benchmark, unless Vast.ai agrees in a
  separate written agreement. This project relies on such permission, which
  the maintainer reports having from Vast.ai. Keep the written confirmation
  on file.

## Roadmap

1. Add sources: other marketplaces, and resale prices for the hardware itself
   as a separate `kind`.
2. Track the `rented` flag on each offer over time, as a rough measure of
   utilisation.
3. A public page with the chart and the CSV.
