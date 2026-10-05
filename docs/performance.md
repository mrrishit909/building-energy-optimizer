# Performance

Docker stack (one uvicorn process, one worker, Postgres 16) with 20 buildings, 175,200 hourly rows and one week of 1-minute telemetry
(80,550 readings). Reproduce with `make demo && make load-test`.

## Reads: building list, open faults, building state (in rotation), closed loop, 10 s per level

| Concurrency | Requests | Throughput | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|---|
| 1 | 3467 | 346.6 req/s | 2.7 ms | 4.0 ms | 5.3 ms | 0.00% |
| 8 | 4736 | 473.0 req/s | 15.2 ms | 24.0 ms | 27.6 ms | 0.00% |
| 32 | 3844 | 382.8 req/s | 67.2 ms | 82.5 ms | 97.1 ms | 0.00% |

Target: p95 under 750 ms for interactive reads: met.

## Compute

| Work | Time |
|---|---|
| Seed: simulate 22 building-years at 5-minute steps, COPY, detect faults, train the forecast | about 16 s |
| Stream job: simulate a week at 1-minute steps, quality-tag and store 80,550 readings, roll up, re-run fault rules | about 2 s |
| Day-ahead plan: linear program, 673 variables, 577 constraints (HiGHS) | about 10 ms |
| Advance job: 7 days x (plan + 1-minute simulation of the plan and of the fixed schedule) + savings report | about 2 s |

Ingestion uses COPY into a temporary table and `INSERT ... ON CONFLICT DO NOTHING`, so a re-sent batch stores nothing.

Not measured: sustained ingestion from thousands of sensors (the blueprint's high-throughput case), and a time-series store.
A year of 1-minute data for 20 buildings would be about 84 million rows; here only the demo week is kept raw and the rest is hourly.
