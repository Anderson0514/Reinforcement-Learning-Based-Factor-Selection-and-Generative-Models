# Financial Data Engineering

A public demonstration of point-in-time alignment, revision handling, daily-to-monthly return aggregation and input normalization. It is inspired by previous financial data collection work (including news and large-trader positions); the original collectors were not available during preparation. The code here is a new offline demonstration, **not** the original Cnyes/TAIFEX crawler, and it does not make live requests.

## What to inspect

- [`src/pipeline.py`](src/pipeline.py): schema checks, PIT snapshots and normalization.
- [`examples/synthetic_releases.csv`](examples/synthetic_releases.csv): fictional release/revision records.
- [`results/pit_snapshot.csv`](results/pit_snapshot.csv): verifies that unreleased observations are unavailable.
- [`tests/test_pipeline.py`](tests/test_pipeline.py): release and duplicate checks, compounding.

The public demo includes no vendor credentials, original collection endpoint logic, licensed data or proprietary combinations. Input adapters operate on authorized metadata supplied by the caller. See [methods](docs/methods.md).

## Quick start

From this project directory with Python 3.11/3.12:

```bash
python -m pip install -r requirements.txt
python -m examples.demo
python -m pytest -q tests
```

See the committed `results/` for synthetic example outputs. Public demos were prepared with AI assistance; review the [portfolio provenance](../NOTICE.md) before reuse.
