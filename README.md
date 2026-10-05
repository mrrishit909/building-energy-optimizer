# Commercial Building Energy Optimization Platform

An energy control plane for a portfolio of buildings: it ingests telemetry, finds equipment faults and prices them, forecasts
tomorrow's demand, plans pre-cooling and battery dispatch inside hard comfort limits, dispatches only what a person approved, and
measures the saving against a weather-normalised baseline.

Built from blueprint 4 of an "Enterprise SaaS + AI" build book as a **vertical slice**: the demo scenario end to end, with the
platform parts real and the rest listed under [Not built](#not-built-and-why).

**The buildings, weather, tariff and faults are simulated. Nothing here has controlled real equipment.**

## Run it

```bash
docker compose up --build        # migrates, seeds (about 20 s), serves http://localhost:8104/ui/
docker compose run --rm test     # 18 tests against a throwaway database
```

Open http://localhost:8104/ui/ and press **Run all steps**, or `make bootstrap demo`. API docs at `/docs`.
Demo tokens (local only): `acme-operator-demo`, `acme-engineer-demo`, `acme-admin-demo`.

## The demo, step by step

1. A simulated office building runs for a week; 80,550 one-minute readings from 8 sensors pass through ingestion. 90 are missing (a network drop-out) and 45 are tagged stuck (a frozen sensor).
2. Fault rules find a chiller delivering 77% of the cooling per kilowatt it should at these outdoor temperatures, sliding since mid-September: 353 kWh, about $56, wasted a day.
3. Tomorrow is a heat wave (40 °C). The learned forecast says 390 kW; the thermal model on the same weather says 511 kW against a typical 388 kW peak. The spike flag takes the larger.
4. A linear program plans 96 quarter-hours: pre-cool overnight, coast through the expensive afternoon, discharge the battery at the peak. Expected cost $835 against $1,099 on the fixed schedule; peak 273 kW against 511 kW.
5. The planned temperature stays between 22.5 and 24.5 °C while occupied. A request to let it rise to 27 °C is refused (`422`) and the attempt is audited.
6. An operator cannot approve control changes (`403`); an engineer approves both schedules. They run for seven days against the real weather, re-planned each midnight: $3,563 against $5,236, peak 361 kW against 519 kW, zero comfort-violation minutes.
7. Measurement and verification: cost saving measured $1,103 ± $292 (true value $1,674); energy saving measured as -1,401 ± 1,678 kWh, which is inside its own error band (true value +1,622 kWh).

## Architecture

```mermaid
flowchart LR
  SIM[building simulator<br/>RC thermal model, chiller, battery, faults] -->|1-minute telemetry| ING
  UI[Web UI] --> API
  subgraph API[FastAPI monolith]
    ING[telemetry-service<br/>+ sensor-quality]
    F[forecast-service]
    O[optimizer<br/>day-ahead LP]
    G[control-gateway<br/>safety envelope + approval]
    MV[mrv-service]
  end
  subgraph W[worker]
    S1[stream job] --> FD[fault-detection]
    S2[advance job<br/>plan, dispatch, simulate, measure]
  end
  API -->|tenant tx, RLS| PG[(PostgreSQL 16)]
  W --> PG
  G -->|approved schedules| SIM
```

| Piece | How it works |
|---|---|
| Simulator | One thermal zone per building (heat capacity + envelope and ventilation losses), a chiller whose efficiency falls with outdoor temperature and with a health factor, electric heat, an economizer damper, a battery, a time-of-use tariff with a demand charge. Four injectable faults. |
| Sensor quality | Each reading is tagged `ok`, `out_of_range` (per-sensor limits) or `stuck` (30 identical samples). Missing minutes are counted. |
| Fault detection | Rules on hourly data: measured chiller COP against the COP expected at that outdoor temperature; outside-air fraction inferred from mixed-air temperature against the damper command; heating and cooling at once; zone sensor against the return-air sensor. Each opens only after several consecutive days and carries a cost per day. |
| Forecast | Gradient boosting on hour, weekday, weather forecast, occupancy and lagged load, with load expressed relative to each building's recent level. Cross-checked by the thermal model. |
| Optimizer | Linear program over cooling power, zone temperature, battery charge / discharge and grid power; hard comfort bounds while occupied; minimises energy cost plus the demand charge on a new peak. Uses the chiller's current health from the fault evidence. |
| Control gateway | A schedule must pass the safety envelope (set-point limits, comfort band, battery rating and state of charge, plant capacity) and be approved by a role that holds `controls:approve`. The band can be narrowed by request, never widened. |
| Savings | Baseline regression on the 56 days before (cooling degree-days, its square, occupancy), with a 95% band from the baseline's own daily error; a saving inside the band is reported as not established. |
| Platform | Row-level security per tenant, Postgres job queue, idempotent ingestion, hash-chained audit log, `/metrics`. |

## Data model

`migrations/002_energy.sql` follows the blueprint (buildings, equipment, sensors, telemetry, tariffs, forecasts, faults,
control_actions, comfort_zones, savings_periods); additions are marked `(+)`: an hourly roll-up, the weather series and the simulator state.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/v1/telemetry:batch` | Batch sensor ingestion with quality tags |
| GET | `/v1/buildings/{id}/state` | Live energy, comfort and equipment state |
| GET | `/v1/buildings/{id}/forecast` | Demand and cost forecast with a spike flag |
| POST | `/v1/buildings/{id}/optimize` | Recommended control schedule (pending approval) |
| POST | `/v1/control-actions/{id}:approve` | Human approval |
| GET | `/v1/faults` | Open faults ranked by dollar impact |
| GET | `/v1/savings` | Measurement and verification report |
| POST | `/v1/simulator:stream` · `/v1/simulator:advance` | (+) Jobs that run the simulated building: stream telemetry, apply approved schedules |

Contract: [`docs/openapi.json`](docs/openapi.json).

## Measured

[`docs/evaluation.md`](docs/evaluation.md) (`python -m be.evaluate`) and [`docs/performance.md`](docs/performance.md).

| Component | Result | Baseline |
|---|---|---|
| Fault detection, 19 seeded episodes | 14 found, 0 false alarms; 14 of 14 that left evidence | "25% above the usual day" alarm: 10 found, 74 false alarms |
| Day-ahead load forecast, last 60 days held out | 6.2% hourly error, 8.6% on the daily peak | same hour last week: 7.3%, 11.7% |
| One week of control (demo building, hot week, degraded chiller) | $3,563 energy cost, 361 kW peak, 0 comfort-violation minutes | fixed schedule, same weather: $5,236, 519 kW |

The five missed faults were on equipment that was not running during the episode (four chillers degrading in winter, one leaking valve
with no cooling load): there is nothing in the data to find until the plant is used.

## The hardest tradeoff

How to prove a saving. A real building cannot be run twice, so savings are measured against a model of what would have happened. Here
the simulator *can* run the week twice, which makes it possible to grade the measurement itself, and it does not grade well: the true
cost saving was $1,674 and the baseline model credited $1,103; the true energy saving was +1,622 kWh and the model reported -1,401,
inside its own ±1,678 band. The baseline was fitted on cooler weeks, and the chiller was degrading the whole time, so it underestimates
what the old schedule would have used in a heat wave. The product therefore reports the band and says "not established" when the
saving is inside it, instead of printing a single confident number. A performance-share contract (the blueprint's pricing idea) would
have paid on $1,103, not $1,674.

A second one: the learned forecast missed the heat-wave peak by 24% because tree models do not extrapolate. The thermal model that the
optimizer already needs is run as a cross-check, and the plan is built on it.

## Threat model (summary)

| Threat | Mitigation here | Gap |
|---|---|---|
| Unsafe or uncomfortable control | Hard comfort bounds in the optimizer, an independent safety envelope before dispatch, approval by a separate role, band can only be narrowed | Open-loop day-ahead plan; a thermostat trims errors, but there is no intra-day re-optimization |
| Spoofed or cross-tenant telemetry | Sensors must belong to the caller's tenant (RLS join); readings outside limits are tagged, not trusted | No device authentication (the blueprint's MQTT/BACnet gateway is not built) |
| Replayed batches | Primary key on (sensor, timestamp); duplicates are ignored and counted | |
| Disputed control decisions | Plans, refusals, approvals and executions are audited with optimizer and detector versions in a hash chain; a refused request is recorded even though its transaction rolls back | No external anchor |

## Not built, and why

- **Real device connectivity (MQTT, BACnet), an edge gateway**: no hardware; the simulator stands in and uses the same ingestion path.
- **A time-series database and a year of 1-minute data for 20 buildings**: history is stored hourly; only the demo week is raw.
- **Closed-loop MPC**: the plan is made once a day and tracked by a thermostat. **Occupancy inference**, **solar forecast**, **event calendars**: not started.
- **Weekend tariffs, multiple zones per building, humidity**: one zone, one tariff, temperature only.
- **Kafka, Redis, OpenTelemetry, Grafana, Terraform, CI, SSO, a Next.js front end**: not needed to prove the slice; no cloud account used.

## Commercial sketch

Buyer: commercial real-estate operators, campuses, hospitals. Pricing shape from the blueprint: per building or per square foot, with
a performance share on verified savings, which is exactly where the measurement error above matters. The UI's "What is it worth?"
panel scales the week's result by an assumed season length and portfolio size, and says that this week is close to a best case.

## Layout

```
core/        platform kit: db + RLS, jobs, audit chain, HTTP, scenario runner, load test
be/          sim (building physics), world (portfolio + faults), faults, forecast, mpc, mv, api, seed, evaluate
migrations/  forward-only SQL          web/   UI, scenario.json, demo.json (recorded run)
tests/       18 tests                  docs/  evaluation.md, performance.md, openapi.json
```
