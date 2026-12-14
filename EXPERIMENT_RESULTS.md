# EXPERIMENT RESULTS - NURA DemandFlow AI

> **SYNTHETIC DEMONSTRATION DATA - NOT REAL NURA DATA.** Every number below was produced by `python scripts/run_experiments.py` on 2026-12-14 18:41. Re-running the script regenerates this file. Nothing here is a claim about NURA's real fleet.

## Set-up

- Fleet: 200 synthetic e-autos (150 in the *small fleet* scenario), real Chennai zone centres, road distances from osrm_road_network.
- Each run simulates one test-period day (05:00-24:00), minute by minute. Test days were never used to train the models.
- Seeds: [1, 2, 3]. For each seed a fresh demand day is drawn from the generator's expected demand, and **all strategies see the identical request stream, fleet, shifts, traffic and random draws** (driver rejections, cancellations, recommendation acceptance).
- Driver acceptance probability for recommendations: 80%. Battery reserve: 15%.
- Demand forecaster used by C: models/demand_forecaster.joblib (15 min: Linear Regression, 30 min: LightGBM, 60 min: XGBoost).
- Energy model used by C: models/energy_model.joblib (XGBoost).
- Total runtime: 8.4 min.

Strategies:

| Code | Strategy |
|---|---|
| A | No repositioning - drivers wait where the last trip ended (status quo) |
| B | Reactive heuristic - send idle drivers to zones with the biggest *current* shortage (last 15 min), greedy, SOC >= 30 % rule |
| C | **NURA DemandFlow AI** - ML forecast (60 min) + effective supply + EV-aware OR-Tools optimiser |
| C0 | Ablation: C's optimiser but the forecast is replaced by 'next hour = last 15 min x 4' |
| CH | Ablation: C's optimiser with the historical-average forecaster instead of the trained ML model |

Scenarios:

| Key | Description | Date |
|---|---|---|
| weekday_normal | Normal weekday | 2026-10-07 |
| weekend | Weekend day | 2026-10-10 |
| rainy_day | Rainiest test day | 2026-10-12 |
| demand_surge | Weekday with +25% demand | 2026-10-07 |
| small_fleet | Weekday with 150 autos | 2026-10-07 |
| event_day | Special-event day | 2026-10-09 |

## Overall averages (all scenarios and seeds)

| Metric | Better | A: none | B: reactive | C: DemandFlow AI | C0: no forecast | CH: hist-avg forecast |
|---|---|---|---|---|---|---|
| Unserved requests | lower | 406.44 | 370.67 | 324.44 | 376.11 | 319.28 |
| Average customer wait (min) | lower | 6.96 | 6.93 | 6.65 | 6.97 | 6.68 |
| Completed bookings (%) | higher | 61.91 | 64.10 | 67.97 | 63.35 | 67.92 |
| Fleet utilisation (%) | higher | 35.34 | 36.49 | 38.07 | 36.06 | 38.11 |
| Driver idle minutes per hour | lower | 34.40 | 27.17 | 30.03 | 25.24 | 29.67 |
| Empty km (pickup + reposition + charging) | lower | 1,734.23 | 3,918.17 | 2,594.24 | 4,610.09 | 2,750.91 |
| Repositioning km | lower | 0.00 | 2,128.17 | 879.63 | 2,769.89 | 1,007.82 |
| Repositioning energy (kWh) | lower | 0.00 | 141.12 | 57.39 | 182.51 | 65.69 |
| Driver earnings per hour (INR) | higher | 36.60 | 37.96 | 40.26 | 37.34 | 40.16 |
| Battery reserve violations | lower | 0.28 | 0.89 | 0.33 | 1.06 | 0.33 |
| Unnecessary repositioning moves | lower | 0.00 | 171.67 | 88.56 | 213.89 | 99.67 |
| Repositioning moves | - | 0.00 | 451.28 | 198.11 | 627.00 | 226.33 |

## Key findings (computed)

- **Unserved requests:** C 324.4 vs A 406.4 per day (-20.2%). C had fewer unserved requests than A in 18 of 18 scenario-seed pairs.
- **Completed bookings:** C 68.0% vs A 61.9% (+6.1 percentage points).
- **Cost of moving:** C drove 880 repositioning km per day (57.4 kWh); empty km rose +49.6% vs A.
- **Driver earnings per hour:** C INR 40.3 vs A INR 36.6 (+10.0%).
- **C vs B:** unserved 324.4 vs 370.7 (C better in 18 of 18 pairs), repositioning km 880 vs 2128, unnecessary moves 88.6 vs 171.7.
- **Ablation C0: no forecast:** unserved 376.1 vs C 324.4; repositioning km 2770 vs 880.
- **Ablation CH: hist-avg forecast:** unserved 319.3 vs C 324.4; repositioning km 1008 vs 880.
- **Battery reserve violations:** A: none 0.28, B: reactive 0.89, C0: no forecast 1.06, CH: hist-avg forecast 0.33, C: DemandFlow AI 0.33 per day (violations happen when real consumption is higher than the estimate used when the trip was assigned).

## Per-scenario results (mean ± sd over seeds)

### Weekday Normal

| Strategy | unserved | completion_rate_pct | avg_wait_min | empty_km | reposition_km | driver_earnings_per_hour_inr | unnecessary_moves |
|---|---|---|---|---|---|---|---|
| A: none | 334.0 ± 35.0 | 65.2 ± 0.8 | 6.9 ± 0.1 | 1,608.2 ± 51.1 | 0.0 ± 0.0 | 34.7 ± 0.9 | 0.0 ± 0.0 |
| B: reactive | 308.7 ± 43.8 | 66.8 ± 1.4 | 6.8 ± 0.2 | 3,647.4 ± 72.7 | 2,009.4 ± 125.1 | 35.5 ± 0.6 | 187.7 ± 28.6 |
| C: DemandFlow AI | 270.7 ± 32.5 | 70.9 ± 2.0 | 6.5 ± 0.2 | 2,323.8 ± 63.2 | 767.2 ± 45.7 | 37.5 ± 0.6 | 92.7 ± 9.5 |
| C0: no forecast | 311.0 ± 32.4 | 66.0 ± 1.4 | 6.9 ± 0.2 | 4,531.4 ± 215.6 | 2,812.8 ± 143.1 | 34.9 ± 0.4 | 244.7 ± 20.4 |
| CH: hist-avg forecast | 259.0 ± 30.8 | 71.4 ± 1.4 | 6.6 ± 0.3 | 2,535.0 ± 66.3 | 940.2 ± 41.7 | 37.9 ± 0.4 | 112.3 ± 11.7 |

### Weekend

| Strategy | unserved | completion_rate_pct | avg_wait_min | empty_km | reposition_km | driver_earnings_per_hour_inr | unnecessary_moves |
|---|---|---|---|---|---|---|---|
| A: none | 334.0 ± 28.1 | 67.0 ± 2.9 | 6.6 ± 0.1 | 1,940.3 ± 42.0 | 0.0 ± 0.0 | 38.2 ± 2.0 | 0.0 ± 0.0 |
| B: reactive | 275.7 ± 8.7 | 71.0 ± 1.0 | 6.6 ± 0.0 | 4,661.1 ± 168.5 | 2,649.6 ± 161.8 | 40.7 ± 1.6 | 201.3 ± 5.1 |
| C: DemandFlow AI | 222.0 ± 4.4 | 75.6 ± 1.7 | 6.2 ± 0.1 | 3,143.9 ± 80.2 | 1,260.5 ± 94.8 | 43.4 ± 1.5 | 113.7 ± 12.7 |
| C0: no forecast | 273.3 ± 17.4 | 70.3 ± 1.2 | 6.6 ± 0.2 | 5,632.8 ± 206.5 | 3,512.8 ± 122.7 | 40.2 ± 1.3 | 218.7 ± 7.8 |
| CH: hist-avg forecast | 225.0 ± 7.5 | 74.7 ± 1.9 | 6.3 ± 0.2 | 3,439.0 ± 50.5 | 1,486.4 ± 54.7 | 42.6 ± 1.7 | 131.7 ± 17.1 |

### Rainy Day

| Strategy | unserved | completion_rate_pct | avg_wait_min | empty_km | reposition_km | driver_earnings_per_hour_inr | unnecessary_moves |
|---|---|---|---|---|---|---|---|
| A: none | 414.7 ± 21.0 | 60.5 ± 1.1 | 7.2 ± 0.3 | 1,596.6 ± 111.1 | 0.0 ± 0.0 | 33.4 ± 0.4 | 0.0 ± 0.0 |
| B: reactive | 377.7 ± 17.2 | 62.7 ± 1.5 | 7.1 ± 0.1 | 3,493.9 ± 111.6 | 1,863.0 ± 66.2 | 34.7 ± 1.3 | 167.0 ± 17.1 |
| C: DemandFlow AI | 356.0 ± 3.0 | 65.0 ± 1.0 | 6.8 ± 0.3 | 2,304.0 ± 108.3 | 766.8 ± 10.3 | 36.0 ± 1.2 | 92.0 ± 2.6 |
| C0: no forecast | 395.3 ± 24.1 | 61.6 ± 2.1 | 7.2 ± 0.1 | 4,117.1 ± 202.9 | 2,486.0 ± 195.7 | 34.0 ± 1.4 | 232.0 ± 35.6 |
| CH: hist-avg forecast | 345.3 ± 7.6 | 65.4 ± 1.0 | 6.8 ± 0.2 | 2,402.1 ± 178.5 | 846.4 ± 90.0 | 36.2 ± 1.2 | 98.3 ± 3.5 |

### Demand Surge

| Strategy | unserved | completion_rate_pct | avg_wait_min | empty_km | reposition_km | driver_earnings_per_hour_inr | unnecessary_moves |
|---|---|---|---|---|---|---|---|
| A: none | 492.0 ± 8.2 | 60.6 ± 0.9 | 6.9 ± 0.1 | 1,932.9 ± 91.2 | 0.0 ± 0.0 | 38.0 ± 1.3 | 0.0 ± 0.0 |
| B: reactive | 453.7 ± 30.8 | 62.3 ± 0.6 | 6.9 ± 0.1 | 4,226.3 ± 254.2 | 2,215.2 ± 259.6 | 39.3 ± 0.9 | 162.3 ± 8.0 |
| C: DemandFlow AI | 412.7 ± 17.9 | 65.3 ± 0.3 | 6.7 ± 0.1 | 2,780.4 ± 34.0 | 826.3 ± 23.0 | 41.2 ± 1.1 | 76.7 ± 3.8 |
| C0: no forecast | 454.7 ± 30.1 | 62.1 ± 0.4 | 6.9 ± 0.1 | 4,918.3 ± 185.9 | 2,839.2 ± 182.5 | 38.9 ± 1.2 | 205.0 ± 8.5 |
| CH: hist-avg forecast | 404.3 ± 19.4 | 65.4 ± 0.5 | 6.6 ± 0.2 | 2,919.5 ± 98.8 | 955.4 ± 69.8 | 41.1 ± 0.7 | 83.3 ± 7.2 |

### Small Fleet

| Strategy | unserved | completion_rate_pct | avg_wait_min | empty_km | reposition_km | driver_earnings_per_hour_inr | unnecessary_moves |
|---|---|---|---|---|---|---|---|
| A: none | 448.0 ± 41.6 | 56.0 ± 1.0 | 7.1 ± 0.1 | 1,563.5 ± 39.3 | 0.0 ± 0.0 | 39.1 ± 1.4 | 0.0 ± 0.0 |
| B: reactive | 433.7 ± 47.0 | 57.3 ± 2.0 | 7.2 ± 0.1 | 3,554.4 ± 172.3 | 1,914.6 ± 95.8 | 40.1 ± 1.5 | 137.7 ± 6.0 |
| C: DemandFlow AI | 360.3 ± 35.5 | 62.7 ± 1.3 | 7.0 ± 0.3 | 2,389.5 ± 48.6 | 782.5 ± 24.2 | 43.9 ± 1.3 | 73.0 ± 4.4 |
| C0: no forecast | 436.3 ± 49.0 | 56.4 ± 1.7 | 7.3 ± 0.3 | 4,004.2 ± 180.6 | 2,306.2 ± 80.7 | 39.2 ± 1.1 | 157.3 ± 9.9 |
| CH: hist-avg forecast | 361.7 ± 41.6 | 62.7 ± 1.3 | 6.9 ± 0.2 | 2,529.9 ± 86.4 | 927.2 ± 3.3 | 43.8 ± 1.1 | 86.3 ± 7.0 |

### Event Day

| Strategy | unserved | completion_rate_pct | avg_wait_min | empty_km | reposition_km | driver_earnings_per_hour_inr | unnecessary_moves |
|---|---|---|---|---|---|---|---|
| A: none | 416.0 ± 52.1 | 62.1 ± 1.7 | 7.1 ± 0.2 | 1,763.8 ± 99.0 | 0.0 ± 0.0 | 36.2 ± 1.9 | 0.0 ± 0.0 |
| B: reactive | 374.7 ± 76.1 | 64.5 ± 3.2 | 7.0 ± 0.2 | 3,925.8 ± 276.3 | 2,117.3 ± 161.6 | 37.5 ± 0.8 | 174.0 ± 12.1 |
| C: DemandFlow AI | 325.0 ± 65.8 | 68.3 ± 2.7 | 6.7 ± 0.3 | 2,623.8 ± 104.6 | 874.4 ± 63.5 | 39.6 ± 1.1 | 83.3 ± 14.2 |
| C0: no forecast | 386.0 ± 53.7 | 63.7 ± 2.2 | 6.9 ± 0.1 | 4,456.8 ± 105.6 | 2,662.2 ± 37.9 | 36.9 ± 1.4 | 225.7 ± 28.0 |
| CH: hist-avg forecast | 320.3 ± 72.4 | 68.0 ± 3.1 | 6.8 ± 0.3 | 2,679.9 ± 55.9 | 891.3 ± 126.7 | 39.4 ± 0.9 | 86.0 ± 24.0 |

## Charts

![strategy_unserved](reports/figures/strategy_unserved.png)
![strategy_completion_rate_pct](reports/figures/strategy_completion_rate_pct.png)
![strategy_avg_wait_min](reports/figures/strategy_avg_wait_min.png)
![strategy_empty_km](reports/figures/strategy_empty_km.png)
![strategy_fleet_utilisation_pct](reports/figures/strategy_fleet_utilisation_pct.png)
![strategy_driver_earnings_per_hour_inr](reports/figures/strategy_driver_earnings_per_hour_inr.png)
![strategy_reposition_energy_kwh](reports/figures/strategy_reposition_energy_kwh.png)
![strategy_unnecessary_moves](reports/figures/strategy_unnecessary_moves.png)

## Trade-offs and limitations

- Repositioning is not free: every recommended move adds empty kilometres and energy. The optimiser's weights (Settings page / `OptimisationConfig`) decide how many km one extra served booking is worth (currently 30 'km-equivalents').
- 'Unnecessary moves' counts autos that got no booking within 20 minutes of arriving. Some of these are still useful (the auto is in place for the next half hour), so this is a strict measure.
- The world is synthetic. The size of the improvement depends on how unbalanced the synthetic demand is, the pickup radius, and driver acceptance. Real gains must be measured with NURA's own data, ideally with an A/B test (some drivers get recommendations, others do not).
- Positions of moving autos are interpolated between zone points for the simulation; real road routes are only fetched (from OSRM) for the recommendations shown to drivers.
- Forecast accuracy is limited by randomness: with ~1 request per zone per 15 minutes, most of the error is irreducible noise (see notebook 02, 'noise floor').
