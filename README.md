# gpuindex

An open, reproducible price index for GPU compute, and an estimate of what
the hardware is worth.

Every day it snapshots GPU rental prices on Vast.ai, turns them into a
median price per GPU model, and estimates one GPU's value from the rent it
can earn. It's standard-library Python only, and every number traces back to
the listings it came from.

The full write-up, covering the method and what actually drives the valuation:
[Valuing GPU Collateral from Open Rental Data](https://www.zdzilowska.com/#/projects/gpuindex)

```bash
uv run gpuindex rebuild   # load the saved history
uv run gpuindex collect   # take a new snapshot
uv run gpuindex index     # print the latest index
```

Data from Vast.ai, used with permission.
