# MODEL CARD - NURA DemandFlow AI

> **All models in this project are trained on SYNTHETIC DEMONSTRATION DATA.** Their accuracy describes the synthetic
> Chennai world built by `generate_synthetic_data.py`, not NURA Electric Mobility's real operations. Retrain and
> re-measure on real data before using any number below for decisions.

The numbers in this card are from the run on 2026-12-14 (seed 42, 42 days, 200 autos). After you retrain, the
current numbers are always in `models/demand_forecaster_metadata.json`, `models/energy_model_metadata.json` and on the
dashboard's **Model Performance** page.

---

## Model 1 - Zone demand forecaster

| Item | Value |
|---|---|
| File | `models/demand_forecaster.joblib` (+ `demand_forecaster_metadata.json`, `demand_model_comparison.csv`) |
| Trained in | `notebooks/02_demand_forecasting.ipynb` (or `python scripts/train_models.py --only demand`) |
| Predicts | Number of booking **requests** in each of the 18 zones in the next 15, 30 and 60 minutes |
| Unit of prediction | one zone at one 15-minute boundary |
| Algorithms compared | Historical average (baseline), Linear Regression, Random Forest, XGBoost, LightGBM (Poisson objective for the boosted trees) |
| Selection | lowest WAPE on the **validation** days, then refit on train + validation and measured **once** on the test days |
| Uncertainty | LightGBM quantile models give a P10-P90 range for every forecast |
| Used by | the supply-demand calculation and the repositioning optimiser (60-minute forecast) |

**Data split (by time, never shuffled):** days 8-28 train (days 1-7 only provide "last week" lags), days 29-35
validation, days 36-42 test.

**Features (22), all computed only from information available before the forecast time:** zone, hour, time of day
(sin/cos), day of week, weekend flag, requests in the last 15/30/60 min, previous 15 min, 30-min trend, 4-hour rolling
mean, same slot yesterday and last week, next hour yesterday and last week, city-wide requests in the last hour,
long-run zone/slot/day-type average (computed from training days only), rain now and in the previous hour,
temperature, scheduled-event multiplier. The same code (`src/forecasting/features.py`) builds training and live
features, and `tests/test_models.py::test_features_use_only_the_past` checks that future data cannot change them.

**Test results (last 7 days):**

| Horizon | Selected model | MAE | RMSE | WAPE | Baseline WAPE | Best possible WAPE* |
|---|---|---|---|---|---|---|
| 15 min | Linear Regression | 0.66 | 0.96 | 80.1 % | 81.1 % | 76.8 % |
| 30 min | LightGBM | 0.97 | 1.38 | 58.5 % | 61.1 % | 54.6 % |
| 60 min | XGBoost | 1.46 | 2.06 | 44.2 % | 48.4 % | 39.6 % |

\* "Best possible" = error of a perfect model that knows the generator's expected demand. The gap between it and the
actual values is pure randomness (each zone gets about 0.8 requests per 15 minutes on average), so a high WAPE at
15 minutes is expected and not a model failure. At 60 minutes the model closes about half of the gap between the
baseline and the best possible value.

**Limitations**
- Count data is very noisy at zone x 15-minute level. Use the 60-minute forecast (or bigger zones) for decisions.
- The historical-average feature uses all training days, including a row's own day (a small in-sample effect on
  training rows only; validation and test are unaffected).
- Events and weather come from synthetic tables. With real data, add holidays, school calendars, metro disruptions,
  and real weather feeds.
- In the strategy experiments, the optimiser with the simple historical-average forecast performed about as well as
  with the ML forecast (see `EXPERIMENT_RESULTS.md`). Better forecast accuracy does not automatically mean better
  repositioning decisions; measure decision quality, not only MAE.

---

## Model 2 - Supply-demand imbalance (deterministic, not ML)

`src/optimisation/supply_demand.py`. No model is forced here: an operations manager can check every step by hand.

- **Effective supply** per zone = idle autos that can really take a booking (battery ≥ reserve + 10 %, shift not
  ending, not reserved for a scheduled booking) + autos that become free in the zone during the window, weighted by
  the share of the window left when they arrive. Autos on break, charging, low on battery, or ending their shift
  count 0.
- **Trips per auto** in the window = 1 for the first trip + 0.45 for each further trip that fits (after a trip, an
  auto stays in the same zone only about 45 % of the time), using the zone's typical busy minutes per trip.
- **Demand gap** = forecast - effective supply x trips per auto. Positive = expected shortage.
- **Spare autos** = effective supply - forecast / trips per auto (autos that could leave without creating a shortage).

Limitations: neighbouring zones are not counted (border zones look slightly shorter than they are); trips-per-auto is
an average; driver log-offs are not modelled.

---

## Model 3 - Vehicle energy consumption

| Item | Value |
|---|---|
| File | `models/energy_model.joblib` (+ `energy_model_metadata.json`, `energy_model_comparison.csv`) |
| Trained in | `notebooks/03_energy_prediction.ipynb` (or `python scripts/train_models.py --only energy`) |
| Predicts | kWh used by a driving leg -> % battery used, battery left, and safe / not safe |
| Training data | `trip_energy_log.csv`, ~85,000 legs (trips, pickups, repositioning, drives to chargers) |
| Algorithms compared | Physics formula (baseline), Linear Regression, Random Forest, XGBoost |
| Selection | lowest validation MAE; refit on train + validation; test once |

**Features (13):** distance, average speed, congestion, load (driver + passengers), passengers, start SOC, SOH,
battery capacity, temperature, rain, customer-trip flag, the vehicle's own Wh/km over its **earlier** legs, and how
many earlier legs that average is based on.

**Test results (last 7 days, 14,204 legs):**

| Model | MAE (kWh) | RMSE (kWh) | WAPE |
|---|---|---|---|
| XGBoost (selected) | 0.0121 | 0.0250 | 5.26 % |
| Physics formula (baseline) | 0.0141 | 0.0248 | 6.14 % |

A typical repositioning move uses about 0.2-0.6 kWh (3-8 % of the battery), so the error is a few Wh.

**Physics assumptions used by the synthetic generator** (`src/common/energy_physics.py`):

| Factor | Assumption |
|---|---|
| Battery | 7.4 or 8.0 kWh nominal; usable = nominal x SOH (SOH 80-100 %) |
| Base consumption | 52 Wh/km + 1.5 Wh/km auxiliaries |
| Stop-and-go traffic | +14 Wh/km per unit of congestion above 1.0 |
| Aerodynamics | +0.004 x speed² Wh/km |
| Load | +0.045 Wh/km per kg (driver 70 kg, each passenger 70 kg) |
| Battery ageing | x (1 + 0.35 x (1 - SOH)) |
| Heat | +0.3 Wh/km per °C above 32 °C |
| Vehicle differences | hidden factor, about ±5-10 % (motor/tyre wear) |
| Randomness | x lognormal noise, sigma 6 % |
| Result | about 55-90 Wh/km, i.e. roughly 85-120 km of range |
| Charging | 3.3 kW AC at hubs (92 % efficient), opportunity charging stops at 90 %; overnight home/depot charging ~3 kW |

**Safety rule:** a move is only recommended if `SOC now - predicted % used x 1.15 ≥ 15 %` (reserve and margin are
configurable). Drivers below reserve + 12 % are never repositioned; below 25 % they are sent to a charger.

**Limitations:** no elevation, real speed profiles, tyre pressure or payload sensors; the vehicle-history feature
needs about 5 earlier legs before it is personalised.

---

## Repositioning optimiser (not ML)

`src/optimisation/repositioning.py` - mixed-integer programme solved with Google OR-Tools (SCIP), with a greedy
fallback. The objective and constraints are documented in the file header and in notebook 05. Every recommendation
carries a plain-English reason, its distance, time, predicted energy and battery after arrival, and expires after
12 minutes. Recommendations are optional; drivers with a passenger are never considered.

## Intended use

A prototype to show how predictive, EV-aware repositioning could work for a company-managed e-auto fleet, to be
re-validated on NURA's real data (ideally through a controlled pilot) before operational use.

## Out-of-scope use

Any claim about NURA's real performance; automatic dispatch without driver consent; use of the synthetic numbers as
business forecasts.
