"""
Builds the six training/analysis notebooks in notebooks/.

    python scripts/build_notebooks.py      # (re)write the .ipynb files (no outputs)

Then execute them in JupyterLab, or all at once:
    python scripts/run_notebooks.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nb_common import SETUP, build  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"
NB.mkdir(exist_ok=True)
BANNER = "> **SYNTHETIC DEMONSTRATION DATA.** Everything in this notebook uses data produced by `generate_synthetic_data.py`. It is not NURA Electric Mobility's real data."

# =============================================================================
# 01 - DATA EXPLORATION
# =============================================================================
nb01 = [
("md", f"""
# 01 · Data exploration - Chennai e-auto operations

{BANNER}

**Goal of this notebook:** get to know the data before training any model.

We will:
1. load every CSV file and check columns, data types and missing values,
2. look at **when** and **where** customers request autos,
3. look at how many autos are available, busy or charging,
4. look at battery charge (SOC), battery health (SOH) and energy use.

**Why this matters:** a model can only learn patterns that exist in the data. If we see clear daily peaks and
zone differences here, a forecasting model has something real to learn.
"""),
("md", "## 1. Setup\nThis cell finds the project folder so the notebook works whether you open it from the project root or from `notebooks/`."),
("code", SETUP),
("md", """
## 2. Load all files

`DATA_DIR` points to `data/synthetic/`. If a file is missing, run `python generate_synthetic_data.py` first
(see `JUPYTER_TRAINING_GUIDE.md`, Step 3).
"""),
("code", '''
from src.config import DATA_DIR, DATA_LABEL
from src.data_processing.loader import REQUIRED_FILES, check_files

missing = check_files()
assert not missing, f"Missing files: {missing}. Run: python generate_synthetic_data.py"
print(DATA_LABEL)

files = REQUIRED_FILES + ["trip_energy_log.csv", "special_events.csv", "charging_hubs.csv", "zone_travel_matrix.csv"]
data = {f.replace(".csv", ""): pd.read_csv(DATA_DIR / f) for f in files}

# One summary row per file: how many rows/columns and how many missing values
summary = pd.DataFrame([{"file": k, "rows": len(v), "columns": v.shape[1],
                         "missing_values": int(v.isna().sum().sum())} for k, v in data.items()])
summary
'''),
("md", """
### Missing values are expected in some columns

For example, an **unserved** booking has no vehicle, no pickup time and no fare. Those blanks are not errors -
they mean "this never happened". Let's confirm that the blanks in `bookings` line up with the booking status.
"""),
("code", '''
bookings = pd.read_csv(DATA_DIR / "bookings.csv", parse_dates=["request_ts", "pickup_ts", "dropoff_ts"])
print(bookings.dtypes.to_string())
# Share of missing pickup times per status: should be ~0 for completed, 1 for unserved
bookings.groupby("status")["pickup_ts"].apply(lambda s: s.isna().mean()).rename("share_missing_pickup_ts").to_frame()
'''),
("md", "## 3. Booking status - how many requests were served?\nThis history was simulated with **no repositioning** (today's status quo)."),
("code", '''
status = bookings.status.value_counts()
display(status.to_frame("bookings").assign(share_pct=lambda d: (100 * d.bookings / d.bookings.sum()).round(1)))
ax = status.plot.barh(color=["#10B981" if s == "completed" else "#9CA3AF" for s in status.index], figsize=(7, 3))
ax.set_title("Booking outcomes (synthetic history, no repositioning)"); ax.set_xlabel("bookings"); plt.show()
'''),
("md", """
## 4. When do customers request autos?

We count **requests** (not just completed trips). Requests are the true demand - completed trips would hide the
demand we failed to serve.
"""),
("code", '''
bookings["hour"] = bookings.request_ts.dt.hour
bookings["weekday"] = bookings.request_ts.dt.day_name()
bookings["is_weekend"] = bookings.request_ts.dt.dayofweek >= 5
n_days = bookings.request_ts.dt.date.nunique()
n_wkend = bookings.loc[bookings.is_weekend, "request_ts"].dt.date.nunique()

per_hour = (bookings.groupby(["is_weekend", "hour"]).size()
            .div(pd.Series({False: n_days - n_wkend, True: n_wkend}), level=0).unstack(0))
per_hour.columns = ["Weekday", "Weekend"]
ax = per_hour.plot(figsize=(9, 3.5), marker="o", color=["#047857", "#F59E0B"])
ax.set_title("Average booking requests per hour"); ax.set_xlabel("hour of day"); ax.set_ylabel("requests / hour")
plt.show()
'''),
("md", "**What we see:** a morning peak (people leaving home) and a bigger evening peak on weekdays; weekends are flatter and peak later. These are the patterns the forecaster must learn."),
("code", '''
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
by_day = bookings.groupby(bookings.request_ts.dt.date).size().rename("requests").to_frame()
by_day["weekday"] = pd.to_datetime(by_day.index).day_name()
ax = sns.boxplot(data=by_day, x="weekday", y="requests", order=order, color="#A7F3D0")
ax.set_title("Requests per day, by weekday"); plt.xticks(rotation=30); plt.show()
'''),
("md", "## 5. Where do customers request autos?"),
("code", '''
zones = pd.read_csv(DATA_DIR / "zones.csv")
zname = zones.set_index("zone_id").zone_name
heat = bookings[~bookings.is_weekend].pivot_table(index="pickup_zone_id", columns="hour", values="booking_id",
                                                 aggfunc="count", fill_value=0) / (n_days - n_wkend)
heat.index = [f"{z} {zname[z]}" for z in heat.index]
plt.figure(figsize=(13, 6))
sns.heatmap(heat, cmap="Greens", cbar_kws={"label": "requests / hour"})
plt.title("Weekday requests by zone and hour"); plt.xlabel("hour of day"); plt.ylabel(""); plt.show()
'''),
("md", """
**What we see:** residential zones (e.g. Velachery, Anna Nagar) peak in the **morning**, office zones
(Sholinganallur OMR, Perungudi) and commercial zones (T. Nagar) peak in the **evening**. Different zones need
autos at different times - this is exactly why a single fleet-wide number is not enough.
"""),
("code", '''
from shapely import wkt
fig, ax = plt.subplots(figsize=(7, 8))
for z in zones.itertuples():
    poly = wkt.loads(z.polygon_wkt)
    xs, ys = poly.exterior.xy
    ax.fill(xs, ys, alpha=0.15, color="#10B981"); ax.plot(xs, ys, color="#065F46", lw=0.8)
    ax.text(z.lon, z.lat, z.zone_name, fontsize=7, ha="center")
sample = bookings.sample(4000, random_state=1)
ax.scatter(sample.pickup_lon, sample.pickup_lat, s=2, alpha=0.3, color="#111827")
ax.set_title("18 synthetic operating zones (real Chennai centres)\\n+ 4,000 sample pickup points")
ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); plt.show()
'''),
("md", "## 6. Unserved requests - where and when does the status quo fail?"),
("code", '''
bookings["unserved"] = bookings.status.isin(["unserved_no_vehicle", "rejected_by_drivers"])
fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
bookings.groupby("hour").unserved.mean().mul(100).plot.bar(ax=axes[0], color="#F87171")
axes[0].set_title("% of requests unserved, by hour"); axes[0].set_ylabel("%")
u = bookings.groupby("pickup_zone_id").unserved.mean().mul(100).sort_values()
u.index = [zname[z] for z in u.index]
u.plot.barh(ax=axes[1], color="#F87171"); axes[1].set_title("% unserved, by pickup zone")
plt.tight_layout(); plt.show()
'''),
("md", "## 7. Vehicle availability over the day\n`vehicle_locations.csv` has a GPS ping every 15 minutes for every auto on shift, with its status."),
("code", '''
loc = pd.read_csv(DATA_DIR / "vehicle_locations.csv", parse_dates=["timestamp"])
loc["hour"] = loc.timestamp.dt.hour
per_hour_status = loc.groupby(["hour", "status"]).size().unstack(fill_value=0) / (n_days * 4)
ax = per_hour_status.plot.area(figsize=(10, 4), cmap="viridis", alpha=0.85)
ax.set_title("Average number of autos in each state (on-shift only)"); ax.set_ylabel("autos"); plt.show()
'''),
("md", "Many autos are **idle** even during hours when requests go unserved. The autos exist - they are just in the wrong places. That is the opportunity for repositioning."),
("md", "## 8. Battery: charge level (SOC), health (SOH) and charging"),
("code", '''
tele = pd.read_csv(DATA_DIR / "battery_telemetry.csv", parse_dates=["timestamp"])
veh = pd.read_csv(DATA_DIR / "vehicles.csv")
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
tele.soc_pct.plot.hist(bins=40, ax=axes[0], color="#10B981"); axes[0].set_title("SOC readings (%)")
veh.soh_pct.plot.hist(bins=20, ax=axes[1], color="#6366F1"); axes[1].set_title("Battery health SOH (%) by vehicle")
one_day = tele[tele.timestamp.dt.date == tele.timestamp.dt.date.min() + pd.Timedelta(days=10)]
for v in one_day.vehicle_id.unique()[:4]:
    d = one_day[one_day.vehicle_id == v]; axes[2].plot(d.timestamp.dt.hour + d.timestamp.dt.minute / 60, d.soc_pct, label=v)
axes[2].axhline(15, color="red", ls="--", lw=1, label="reserve 15%"); axes[2].legend(fontsize=7)
axes[2].set_title("SOC through one day (4 autos)"); axes[2].set_xlabel("hour")
plt.tight_layout(); plt.show()
'''),
("code", '''
ch = pd.read_csv(DATA_DIR / "charging_sessions.csv", parse_dates=["start_ts", "end_ts"])
ch["duration_h"] = (ch.end_ts - ch.start_ts).dt.total_seconds() / 3600
ch.groupby("session_type").agg(sessions=("session_id", "count"), avg_energy_kwh=("energy_added_kwh", "mean"),
                               avg_duration_h=("duration_h", "mean")).round(2)
'''),
("md", "## 9. Energy use per km\n`trip_energy_log.csv` has one row per driving leg with the energy it used. Congestion (stop-and-go traffic) and passenger load should raise Wh/km."),
("code", '''
legs = pd.read_csv(DATA_DIR / "trip_energy_log.csv")
legs["wh_per_km"] = legs.energy_kwh * 1000 / legs.distance_km
legs = legs[legs.distance_km > 0.5]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
sns.scatterplot(data=legs.sample(5000, random_state=0), x="congestion_index", y="wh_per_km", hue="passengers",
                s=8, alpha=0.5, ax=axes[0], palette="viridis")
axes[0].set_title("Energy per km vs congestion")
legs.groupby("leg_type").wh_per_km.mean().plot.bar(ax=axes[1], color="#10B981")
axes[1].set_title("Average Wh/km by leg type"); plt.tight_layout(); plt.show()
'''),
("md", "## 10. Weather and demand\nRain usually pushes people from walking and two-wheelers into autos."),
("code", '''
weather = pd.read_csv(DATA_DIR / "weather_conditions.csv", parse_dates=["timestamp"])
hourly = bookings.set_index("request_ts").resample("h").size().rename("requests").to_frame()
hourly = hourly.join(weather.set_index("timestamp").rain_mm)
hourly["hour"] = hourly.index.hour
hourly["raining"] = hourly.rain_mm > 1
cmp = hourly[(hourly.hour >= 14) & (hourly.hour <= 21)].groupby("raining").requests.mean()
print("Average requests per hour (14:00-21:00):"); print(cmp.rename({False: "dry", True: "raining"}).round(1))
'''),
("md", """
## 11. Interpretation

- **Demand has strong, learnable structure:** time of day, weekday vs weekend, zone type, rain and events all
  change the number of requests. A model that uses these signals should beat a flat average.
- **The status quo leaves many requests unserved** even when idle autos exist elsewhere in the city - the
  problem is *where* autos wait, not only *how many* autos there are.
- **Battery is rarely the limit** for a 100 km-range e-auto doing ~40 km per shift, but low-SOC autos still
  appear, so every recommendation must check energy before sending an auto across the city.
- **Missing values are meaningful** (e.g. no pickup time for unserved bookings), not data errors.

Next: `02_demand_forecasting.ipynb` - turn these patterns into a forecasting model.
"""),
]

# =============================================================================
# 02 - DEMAND FORECASTING
# =============================================================================
nb02 = [
("md", f"""
# 02 · Model 1 - Zone demand forecasting (15, 30 and 60 minutes ahead)

{BANNER}

**Question the model answers:** *"How many booking requests will each zone receive in the next 15 / 30 / 60 minutes?"*

**Plan**
1. Count requests per zone per 15-minute slot.
2. Create features that only use the **past** (lags, same time yesterday, rain now, scheduled events...).
3. Split the days **in time order**: train → validation → test.
4. Train 5 models: historical average (baseline), Linear Regression, Random Forest, XGBoost, LightGBM.
5. Pick the best model per horizon using the **validation** period, then measure once on the **test** period.
6. Save the chosen models to `models/demand_forecaster.joblib` - the FastAPI backend loads this exact file.
"""),
("code", SETUP),
("md", "## 1. Load the data and count requests per zone per 15 minutes"),
("code", '''
from src.data_processing.loader import load_world
world = load_world()                       # reads data/synthetic/*.csv
counts = world.ctx.demand_counts           # array [15-min slot, zone] of on-demand requests
zone_ids = list(world.zones.zone_id)
print("slots x zones:", counts.shape, "| days:", world.n_days, "| first day:", world.start.date())
print("average requests per zone per 15 min:", counts.mean().round(3))

# Show it as a small table: first 6 slots of day 10 for 5 zones
slot0 = 10 * 96 + 32                       # day 10, 08:00
pd.DataFrame(counts[slot0:slot0 + 6, :5], columns=zone_ids[:5],
             index=pd.date_range(world.start + pd.Timedelta(minutes=slot0 * 15), periods=6, freq="15min"))
'''),
("md", """
Most cells are 0, 1, 2 or 3. **That is important:** with so few requests per cell, a lot of the variation is
pure chance (like rolling dice). No model can predict chance - we will measure how much error is unavoidable
at the end (the "noise floor").

## 2. Features - and how we avoid "cheating" (leakage)

For a forecast made at time **t**, a feature may only use information available **before t**:

| Feature | Meaning |
|---|---|
| `lag_15`, `lag_30`, `lag_60` | requests in the last 15 / 30 / 60 minutes |
| `lag_prev_15`, `trend_30` | is demand rising or falling? |
| `rolling_mean_4h` | average over the last 4 hours |
| `same_slot_yesterday`, `same_slot_last_week` | what happened at this time 1 day / 7 days ago |
| `next_60_yesterday`, `next_60_last_week` | the following hour, 1 day / 7 days ago |
| `hist_mean_15` | long-run average for this zone, time slot and day type (from the **training days only**) |
| `city_lag_60` | requests in the whole city in the last hour |
| `hour`, `slot_sin/cos`, `day_of_week`, `is_weekend` | calendar |
| `rain_mm_now`, `rain_mm_prev_hour`, `temperature_c` | weather observed now |
| `event_multiplier` | scheduled special events (known in advance) |

The targets are `y_15`, `y_30`, `y_60` = requests in the **next** 15 / 30 / 60 minutes.

The feature code lives in `src/forecasting/features.py` and is **shared** with the live system, so the model sees
exactly the same features in training and in production. Let's first compute two lags by hand with pandas and
check they match.
"""),
("code", '''
from src.forecasting.features import FEATURE_COLUMNS, build_training_table

TRAIN_DAYS, VAL_DAYS = 28, 7               # days 1-28 train, 29-35 validation, 36-42 test
table, hist_profile = build_training_table(
    counts, world.start, zone_ids, world.weather.rain_mm.values, world.weather.temperature_c.values,
    world.events, train_slots=TRAIN_DAYS * 96)
print(table.shape); table[["timestamp", "zone_id"] + FEATURE_COLUMNS[:10] + ["y_15", "y_30", "y_60"]].head()
'''),
("code", '''
# Manual check for one zone with pandas .shift(): lag_15 = previous slot, y_30 = this slot + next slot
z = 1                                                # zone Z02
s = pd.Series(counts[:, z])
manual = pd.DataFrame({"slot": np.arange(len(s)), "lag_15": s.shift(1), "lag_60": s.shift(1).rolling(4).sum(),
                       "y_30": s + s.shift(-1)})
check = table[table.zone_code == z].merge(manual, on="slot", suffixes=("", "_manual"))
for col in ["lag_15", "lag_60", "y_30"]:
    assert np.allclose(check[col], check[col + "_manual"]), col
print("Manual pandas features match the shared feature code - and every lag uses only earlier slots.")
'''),
("md", """
## 3. Time-based split (no random shuffling!)

If we shuffled rows randomly, the model could train on 18:15 and be tested on 18:00 of the same day - it would
"know the future". Instead we split by **date**:

- **Train:** days 8-28 (days 1-7 are only used as history for the "last week" features)
- **Validation:** days 29-35 → used to compare models and choose the best one
- **Test:** days 36-42 → used **once** at the end, to report honest performance
"""),
("code", '''
from src.forecasting.training import split_masks
tr, va, te = split_masks(table, TRAIN_DAYS, VAL_DAYS)
print(f"train rows {tr.sum():,} | validation rows {va.sum():,} | test rows {te.sum():,}")
daily = table.groupby(table.timestamp.dt.date).y_15.sum()
colors = ["#10B981" if d < (world.start + pd.Timedelta(days=TRAIN_DAYS)).date() else
          "#F59E0B" if d < (world.start + pd.Timedelta(days=TRAIN_DAYS + VAL_DAYS)).date() else "#EF4444" for d in daily.index]
plt.figure(figsize=(11, 2.8)); plt.bar(range(len(daily)), daily.values, color=colors)
plt.title("Requests per day - green: train, amber: validation, red: test"); plt.xlabel("day"); plt.show()
'''),
("md", """
## 4. How we measure error

- **MAE** (mean absolute error): on average, how many requests off are we? Easy to read.
- **RMSE** (root mean squared error): like MAE but punishes big misses more.
- **WAPE** (weighted absolute percentage error) = total absolute error ÷ total actual requests × 100.
  Normal "percentage error" breaks when the actual value is 0 (division by zero); WAPE does not.
  Lower is better for all three.
"""),
("code", '''
from src.forecasting.models import evaluate, HistoricalAverageModel
print(evaluate(y=[0, 2, 1, 3], p=[0.5, 1.5, 1.0, 2.0]))   # tiny example
'''),
("md", """
## 5. Train the five models for each horizon

- **Historical average (baseline):** "expect the usual amount for this zone and time". Any ML model must beat this.
- **Linear Regression:** a weighted sum of features. Fast and easy to explain, but cannot model curves/interactions.
- **Random Forest:** many decision trees averaged. Handles non-linear patterns.
- **XGBoost / LightGBM:** gradient-boosted trees - each new tree fixes the errors of the previous ones. Usually the
  strongest choice for tabular data. We use a **Poisson** objective because the target is a *count* of events.

This cell takes 1-3 minutes.
"""),
("code", '''
import time
from src.forecasting.training import demand_model_zoo

HORIZONS = [15, 30, 60]
X_cols = FEATURE_COLUMNS
val_rows, fitted = [], {}
for h in HORIZONS:
    y_col = f"y_{h}"
    for name, model in demand_model_zoo(h).items():
        t0 = time.time()
        model.fit(table.loc[tr, X_cols], table.loc[tr, y_col])          # learn on TRAIN only
        pred = np.clip(model.predict(table.loc[va, X_cols]), 0, None)    # counts cannot be negative
        scores = evaluate(table.loc[va, y_col], pred)
        val_rows.append({"horizon_min": h, "model": name, **scores, "train_s": round(time.time() - t0, 1)})
        fitted[(h, name)] = model
        print(f"h={h:>2} min  {name:<20} WAPE {scores['WAPE_pct']:6.2f}%  MAE {scores['MAE']:.3f}")
val_results = pd.DataFrame(val_rows)
val_results.pivot(index="model", columns="horizon_min", values="WAPE_pct").round(2)
'''),
("md", "## 6. Choose the best model per horizon (on validation), retrain on train + validation, test once"),
("code", '''
best_name, final_models, test_rows = {}, {}, []
for h in HORIZONS:
    v = val_results[(val_results.horizon_min == h) & (val_results.model != "Historical average")]
    best_name[h] = v.sort_values("WAPE_pct").iloc[0].model
    model = demand_model_zoo(h)[best_name[h]]
    model.fit(table.loc[tr | va, X_cols], table.loc[tr | va, f"y_{h}"])   # more data for the final model
    final_models[h] = model
    y_true = table.loc[te, f"y_{h}"]
    test_rows.append({"horizon_min": h, "model": best_name[h],
                      **evaluate(y_true, np.clip(model.predict(table.loc[te, X_cols]), 0, None))})
    test_rows.append({"horizon_min": h, "model": "Historical average (baseline)",
                      **evaluate(y_true, HistoricalAverageModel(h).predict(table.loc[te, X_cols]))})
test_results = pd.DataFrame(test_rows)
test_results
'''),
("md", """
### The noise floor: how good could any model be?

The generator knows the **expected** demand (the average before randomness was added). Predicting that exact
expected value is the best any model could do. Its error is the part that is pure chance.
(This hidden file is used **only** for this evaluation - never as a feature.)
"""),
("code", '''
lam = np.load(world_dir := (ROOT / "data/synthetic/hidden_ground_truth/expected_demand_lambda.npy")) * 0.96  # 4% are scheduled
floor = []
for h in HORIZONS:
    k = h // 15
    lam_cum = np.vstack([np.zeros((1, lam.shape[1])), np.cumsum(lam, axis=0)])
    rows = table[te]
    oracle = (lam_cum[rows.slot.values + k, rows.zone_code.values] - lam_cum[rows.slot.values, rows.zone_code.values])
    floor.append({"horizon_min": h, "oracle_WAPE_pct (best possible)": round(evaluate(rows[f"y_{h}"], oracle)["WAPE_pct"], 2),
                  "our_model_WAPE_pct": test_results[(test_results.horizon_min == h) & (test_results.model == best_name[h])].WAPE_pct.iloc[0],
                  "baseline_WAPE_pct": test_results[(test_results.horizon_min == h) & (test_results.model.str.startswith("Historical"))].WAPE_pct.iloc[0]})
pd.DataFrame(floor)
'''),
("md", """
**How to read this:** at 15 minutes even a perfect model has a high WAPE because each zone only gets ~1 request
per 15 minutes - the error is mostly luck. At 60 minutes the counts are bigger and the forecast is more useful.
Our model sits between the baseline and the best possible value.

## 7. Actual vs predicted (test period)
"""),
("code", '''
h = 60
zone = "Z02"
rows = table[te & (table.zone_id == zone)].copy()
rows["pred"] = np.clip(final_models[h].predict(rows[X_cols]), 0, None)
rows["baseline"] = HistoricalAverageModel(h).predict(rows[X_cols])
sel = rows[rows.timestamp < rows.timestamp.min() + pd.Timedelta(days=2)]
plt.figure(figsize=(12, 3.8))
plt.plot(sel.timestamp, sel[f"y_{h}"], label="actual", color="#111827", lw=1)
plt.plot(sel.timestamp, sel.pred, label=f"{best_name[h]}", color="#10B981", lw=2)
plt.plot(sel.timestamp, sel.baseline, label="historical average", color="#F59E0B", lw=1, ls="--")
plt.title(f"Requests in the next {h} min - {zone} ({world.zones.set_index('zone_id').zone_name[zone]}), first 2 test days")
plt.legend(); plt.show()
'''),
("code", '''
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, h in zip(axes, [30, 60]):
    p = np.clip(final_models[h].predict(table.loc[te, X_cols]), 0, None)
    err = p - table.loc[te, f"y_{h}"]
    ax.hist(err, bins=40, color="#10B981"); ax.axvline(0, color="k", lw=1)
    ax.set_title(f"Error distribution, {h} min (prediction - actual)")
plt.tight_layout(); plt.show()
'''),
("md", "## 8. Which features matter?\nTree models can tell us how much each feature was used. (If Linear Regression won a horizon, we show LightGBM's importance for that horizon instead.)"),
("code", '''
h = 60
m = final_models[h] if hasattr(final_models[h], "feature_importances_") else fitted[(h, "LightGBM")]
imp = pd.Series(m.feature_importances_, index=X_cols).sort_values()
imp.plot.barh(figsize=(7, 6), color="#10B981"); plt.title(f"Feature importance ({type(m).__name__}, {h} min)"); plt.show()
'''),
("md", """
## 9. Forecast uncertainty (P10 - P90 range)

A single number hides uncertainty. We train two extra LightGBM **quantile** models per horizon:
P10 (actual demand should be below this 10% of the time) and P90 (below this 90% of the time).
If the range is well calibrated, about 80% of actual values fall between them.
"""),
("code", '''
import lightgbm as lgb
quantile_models = {}
for h in HORIZONS:
    quantile_models[h] = {}
    for q, alpha in (("p10", 0.1), ("p90", 0.9)):
        qm = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=300, learning_rate=0.05,
                               num_leaves=31, random_state=42, verbose=-1)
        qm.fit(table.loc[tr | va, X_cols], table.loc[tr | va, f"y_{h}"])
        quantile_models[h][q] = qm
    lo = quantile_models[h]["p10"].predict(table.loc[te, X_cols])
    hi = quantile_models[h]["p90"].predict(table.loc[te, X_cols])
    y = table.loc[te, f"y_{h}"]
    # counts are whole numbers, so coverage of a range between two decimals is only approximately 80%
    print(f"{h} min: {100 * ((y >= lo) & (y <= hi)).mean():.1f}% of test values inside [P10, P90]  "
          f"(average range width {np.mean(hi - lo):.1f} requests)")
'''),
("md", "## 10. Save the trained models for the backend\nThe artifact is a dictionary with the models, the feature list, the historical profile, metrics and a timestamp. `save_demand` writes `models/demand_forecaster.joblib` plus a readable JSON summary."),
("code", '''
from src.forecasting.models import make_artifact, DemandForecaster
from src.forecasting.training import save_demand
metrics = {h: {"selected_model": best_name[h],
               "validation": {r.model: {"WAPE_pct": r.WAPE_pct, "MAE": r.MAE, "RMSE": r.RMSE}
                              for r in val_results[val_results.horizon_min == h].itertuples()},
               "test": test_results[(test_results.horizon_min == h) & (test_results.model == best_name[h])].iloc[0, 2:].to_dict(),
               "test_baseline": test_results[(test_results.horizon_min == h) & (test_results.model != best_name[h])].iloc[0, 2:].to_dict()}
           for h in HORIZONS}
artifact = make_artifact(final_models, best_name, hist_profile, zone_ids, metrics, quantile_models,
                         notes="trained in notebooks/02_demand_forecasting.ipynb")
save_demand(artifact)
pd.concat([val_results.assign(split="validation"), test_results.assign(split="test")]).to_csv(
    "models/demand_model_comparison.csv", index=False)
print("Saved models/demand_forecaster.joblib")
'''),
("md", "### Check: load the file exactly like the backend does and make a live forecast"),
("code", '''
fc = DemandForecaster.load()                       # same call used by server/services
slot = (world.n_days - 3) * 96 + 72                # 18:00 three days before the end
live = fc.predict_at(counts, slot, world.ctx)
live["zone_name"] = world.zones.zone_name.values
print(fc.info()["model_names"])
live[["zone_id", "zone_name", "pred_15", "pred_30", "pred_60", "p10_60", "p90_60"]].round(2).head(8)
'''),
("md", """
## 11. Interpretation

- Gradient-boosted trees (XGBoost/LightGBM) or Random Forest usually win at 30 and 60 minutes; the gain over the
  historical average is real but modest, because most remaining error is randomness (see the noise floor).
- At 15 minutes the counts are so small that all models are close; Linear Regression can even win there.
- The 60-minute forecast is the most useful for **repositioning** (a driver needs 10-20 minutes to move), so
  the optimiser in notebook 05 uses `pred_60`.
- We used a strict time split and past-only features, so these test numbers are an honest estimate for the
  synthetic world. On NURA's real data the numbers will be different and must be re-measured.
"""),
]

# =============================================================================
# 03 - ENERGY PREDICTION
# =============================================================================
nb03 = [
("md", f"""
# 03 · Model 3 - Energy consumption of a movement

{BANNER}

**Question:** *"If this auto drives this distance now, how much battery will it use - and will it still have more
than the 15% reserve when it arrives?"*

Every repositioning recommendation is checked with this model, so the system never sends an auto somewhere it
cannot safely reach.

**Physics assumptions behind the synthetic data** (see `src/common/energy_physics.py`, documented in `MODEL_CARD.md`):
~52 Wh/km base for an empty e-auto, more in stop-and-go traffic, more with passengers, more with an older battery,
a small heat penalty above 32 °C, and a hidden ±5-10 % efficiency difference between vehicles. The model never sees
this formula - it must learn from measured legs.
"""),
("code", SETUP),
("md", "## 1. Load the driving legs\nEach row is one leg: a customer trip, a pickup, a repositioning move or a drive to a charger."),
("code", '''
from src.config import DATA_DIR
from src.energy_prediction.model import prepare_energy_table, ENERGY_FEATURES, PhysicsBaselineModel
legs = pd.read_csv(DATA_DIR / "trip_energy_log.csv")
print(legs.shape); legs.head()
'''),
("md", """
## 2. Features

Most features come straight from the leg (distance, speed, congestion, load, SOC, SOH, temperature, rain).
One feature needs care: **`vehicle_hist_wh_per_km`** - how efficient *this* auto has been so far.
We compute it from the auto's **earlier legs only** (an expanding average shifted by one leg). Using the current
leg's own energy would be target leakage.
"""),
("code", '''
df = prepare_energy_table(legs)
# Leakage check for one vehicle: the history feature must only use earlier legs
v = df[df.vehicle_id == df.vehicle_id.iloc[0]].sort_values("start_ts").head(8)
manual = (v.energy_kwh * 1000).cumsum().shift(1) / v.distance_km.cumsum().shift(1)
display(pd.DataFrame({"energy_kwh": v.energy_kwh.values, "feature": v.vehicle_hist_wh_per_km.values.round(1),
                      "expanding_mean_of_previous_legs": manual.values.round(1)}))
print("(the first 5 legs use the fleet average because there is too little history)")
df[ENERGY_FEATURES + ["energy_kwh"]].describe().T.round(2)
'''),
("code", '''
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
s = df.sample(6000, random_state=0)
axes[0].scatter(s.distance_km, s.energy_kwh, s=4, alpha=0.4, c=s.congestion_index, cmap="viridis")
axes[0].set_xlabel("distance (km)"); axes[0].set_ylabel("energy (kWh)"); axes[0].set_title("Energy vs distance (colour = congestion)")
(df.groupby("vehicle_id").apply(lambda g: g.energy_kwh.sum() * 1000 / g.distance_km.sum(), include_groups=False)
   .plot.hist(bins=30, ax=axes[1], color="#10B981"))
axes[1].set_title("Average Wh/km per vehicle (vehicles differ!)"); plt.tight_layout(); plt.show()
'''),
("md", "## 3. Time-based split\nSame idea as notebook 02: train on the first 28 days, validate on the next 7, test on the last 7."),
("code", '''
start = df.start_ts.min().normalize()
cut1, cut2 = start + pd.Timedelta(days=28), start + pd.Timedelta(days=35)
tr, va, te = df.start_ts < cut1, (df.start_ts >= cut1) & (df.start_ts < cut2), df.start_ts >= cut2
print(f"train {tr.sum():,}  validation {va.sum():,}  test {te.sum():,}")
'''),
("md", """
## 4. Train and compare

- **Physics formula (baseline):** the documented formula with fleet-average assumptions. It does not know each auto's condition.
- **Linear Regression:** simple, but energy = distance × (several factors) is a *product*, which a straight line handles poorly.
- **Random Forest** and **XGBoost:** can learn products and interactions (e.g. congestion matters more on long legs).
"""),
("code", '''
from src.energy_prediction.training import energy_model_zoo
from src.forecasting.models import evaluate
X, y = ENERGY_FEATURES, "energy_kwh"
rows, fitted = [], {}
for name, model in energy_model_zoo().items():
    model.fit(df.loc[tr, X], df.loc[tr, y])
    fitted[name] = model
    rows.append({"model": name, **evaluate(df.loc[va, y], model.predict(df.loc[va, X]))})
val = pd.DataFrame(rows).set_index("model"); val
'''),
("code", '''
best = val.drop(index="Physics formula").MAE.idxmin()
final = energy_model_zoo()[best].fit(df.loc[tr | va, X], df.loc[tr | va, y])
pred_te = final.predict(df.loc[te, X])
test = pd.DataFrame([{"model": best, **evaluate(df.loc[te, y], pred_te)},
                     {"model": "Physics formula", **evaluate(df.loc[te, y], PhysicsBaselineModel().predict(df.loc[te, X]))}])
pd.concat([val.reset_index().assign(split="validation"), test.assign(split="test")]).to_csv(
    "models/energy_model_comparison.csv", index=False)      # shown on the dashboard's Model Performance page
print("Selected:", best); test
'''),
("code", '''
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].scatter(df.loc[te, y], pred_te, s=3, alpha=0.3, color="#10B981")
lim = [0, df.loc[te, y].quantile(0.995)]; axes[0].plot(lim, lim, "k--", lw=1)
axes[0].set_xlim(lim); axes[0].set_ylim(lim); axes[0].set_xlabel("actual kWh"); axes[0].set_ylabel("predicted kWh")
axes[0].set_title("Actual vs predicted (test)")
(pred_te - df.loc[te, y]).plot.hist(bins=60, ax=axes[1], color="#10B981"); axes[1].set_title("Error (kWh)")
if hasattr(final, "feature_importances_"):
    pd.Series(final.feature_importances_, index=X).sort_values().plot.barh(ax=axes[2], color="#10B981")
    axes[2].set_title("Feature importance")
plt.tight_layout(); plt.show()
'''),
("md", "## 5. Use the model: can auto NV007 safely move 6 km at 45% battery?"),
("code", '''
from src.energy_prediction.model import make_energy_artifact, vehicle_profile_table, EnergyPredictor
from src.energy_prediction.training import save_energy
artifact = make_energy_artifact(final, best, {"selected_model": best, "validation": val.to_dict(orient="index"),
                                               "test": test.iloc[0, 1:].to_dict(), "test_baseline": test.iloc[1, 1:].to_dict()},
                                vehicle_profile_table(df[tr | va]), notes="trained in notebooks/03_energy_prediction.ipynb")
save_energy(artifact)
print("Saved models/energy_model.joblib")

energy = EnergyPredictor.load()            # exactly how the backend loads it
vehicles = pd.read_csv(DATA_DIR / "vehicles.csv").set_index("vehicle_id")
v = vehicles.loc["NV007"]
Xq = energy.build_features(["NV007"], distance_km=6.0, congestion=1.8, soc_pct=45, soh=v.soh_pct / 100,
                           capacity_kwh=v.battery_capacity_kwh, ambient_temp_c=33)
energy.assess(Xq)
'''),
("md", "Now the same auto at **17% battery** - the model should mark the move as **unsafe** because it would end below the 15% reserve (with a 15% safety margin on the prediction)."),
("code", '''
energy.assess(energy.build_features(["NV007"], 6.0, 1.8, 17, v.soh_pct / 100, v.battery_capacity_kwh))
'''),
("md", """
## 6. Interpretation

- The tree model beats the physics formula mainly because it learns **each vehicle's own efficiency** from its
  history - something the generic formula cannot know.
- Remaining error is mostly trip-to-trip randomness (driving style, stops) that no feature describes.
- Errors are a few percent of a small number (a typical repositioning move uses ~0.3-0.6 kWh, ~5-8% battery),
  and every safety check adds a 15% margin on top of the prediction.
- With real NURA telemetry, add features such as elevation, actual speed profile, tyre pressure and payload sensors.
"""),
]

# =============================================================================
# 04 - SUPPLY DEMAND
# =============================================================================
nb04 = [
("md", f"""
# 04 · Supply-demand imbalance - where will autos be short or spare?

{BANNER}

The forecaster tells us **demand**. Now we need **supply**: how many autos can actually serve a booking in each zone
in the next hour?

**Effective supply** (transparent arithmetic, no black box):
- an **idle** auto in the zone counts **1** - if its battery is OK, its shift is not ending and it is not reserved for a scheduled booking;
- an auto that **will become free** in the zone during the window (finishing a trip, arriving from a move) counts
  `(window - minutes until free) / window` - e.g. free in 15 of 60 minutes → 0.75;
- autos on **break, charging, low battery, or ending their shift** count **0**.

Then: `service capacity = effective supply × trips per auto` and `demand gap = forecast - service capacity`.
"""),
("code", SETUP),
("code", '''
from src.data_processing.loader import load_world
from src.forecasting.models import DemandForecaster
from src.optimisation.supply_demand import effective_supply, imbalance_table
from src.simulation.experiments import default_scenarios, run_one, scenario_requests, fleet_for, load_lambda
from src.optimisation.strategies import NoRepositioning

world = load_world()
fc = DemandForecaster.load(world=world)
print("Forecaster:", fc.source)
sc = default_scenarios(world)["weekday_normal"]
print("Test day:", (world.start + pd.Timedelta(days=sc.day)).date())
'''),
("md", "## 1. Run the simulator (status quo) until 08:00 on a test weekday and take a snapshot"),
("code", '''
from src.simulation.engine import FleetSimulator
req = scenario_requests(world, sc, seed=1, lam=load_lambda())
sim = FleetSimulator(world.ctx, world.vehicles, world.shifts, req, sc.day * 1440 + 5 * 60, (sc.day + 1) * 1440,
                     strategy=NoRepositioning(), seed=1001)
t_8am = sc.day * 1440 + 8 * 60
sim.run(until=t_8am)
snap = sim.snapshot()
snap.status.value_counts().to_frame("autos")
'''),
("md", "## 2. Effective supply per zone"),
("code", '''
H = 60
sup = effective_supply(sim, sim.t, horizon=H)
sup.insert(1, "zone_name", world.zones.zone_name.values)
sup.round(2)
'''),
("md", "## 3. Combine with the 60-minute forecast"),
("code", '''
forecast = fc.predict_at(sim.demand_counts, sim.t // 15, world.ctx)
imb = imbalance_table(sim, sim.t, forecast, horizon=H)
cols = ["zone_name", "forecast_demand", "effective_supply", "trips_per_auto", "service_capacity",
        "demand_gap", "expected_shortage", "surplus_autos", "expected_pickup_eta_min", "status"]
imb[cols].sort_values("demand_gap", ascending=False).round(2)
'''),
("code", '''
d = imb.sort_values("demand_gap")
colors = ["#EF4444" if g > 0.75 else "#10B981" if s >= 1 else "#9CA3AF" for g, s in zip(d.demand_gap, d.surplus_autos)]
plt.figure(figsize=(9, 5)); plt.barh(d.zone_name, d.demand_gap, color=colors); plt.axvline(0, color="k", lw=1)
plt.title("Demand gap at 08:00 (next 60 min)  -  red: shortage, green: spare autos"); plt.xlabel("forecast - capacity"); plt.show()
'''),
("code", '''
from shapely import wkt
fig, ax = plt.subplots(figsize=(7, 8))
col = {"shortage": "#EF4444", "surplus": "#10B981", "balanced": "#D1D5DB"}
for z, st in zip(world.zones.itertuples(), imb.status):
    xs, ys = wkt.loads(z.polygon_wkt).exterior.xy
    ax.fill(xs, ys, color=col[st], alpha=0.45); ax.plot(xs, ys, color="white", lw=1)
    ax.text(z.lon, z.lat, z.zone_name, fontsize=7, ha="center")
idle = snap[snap.status == "idle"]
ax.scatter(idle.lon, idle.lat, s=10, color="#111827", label="idle autos")
ax.legend(); ax.set_title("Zone status at 08:00 (red short, green spare)"); plt.show()
'''),
("md", "## 4. How the picture changes through the day"),
("code", '''
times = {"07:30": 7.5, "09:00": 9, "13:00": 13, "17:30": 17.5, "19:00": 19}
gaps = {}
for label, hh in times.items():
    sim.run(until=sc.day * 1440 + int(hh * 60))
    f = fc.predict_at(sim.demand_counts, sim.t // 15, world.ctx)
    gaps[label] = imbalance_table(sim, sim.t, f, horizon=H).set_index("zone_name").demand_gap
gap_df = pd.DataFrame(gaps)
plt.figure(figsize=(8, 6)); sns.heatmap(gap_df, cmap="RdYlGn_r", center=0, annot=True, fmt=".1f")
plt.title("Demand gap by zone and time (positive = shortage)"); plt.show()
'''),
("md", """
## 5. Limitations of these supply assumptions

- **Neighbouring zones are ignored.** An idle auto 2 km away across a zone border could serve a request, but we
  count it only in its own zone. This makes border zones look a bit shorter than they are.
- **"Trips per auto" is an average.** We use the typical busy time per trip in the zone and assume an auto stays
  in the zone after a trip ~45% of the time. Real behaviour varies by hour.
- **Forecasts are uncertain** (see P10-P90 in notebook 02). A small positive gap may just be noise, so the
  optimiser only acts on gaps that justify the cost of moving.
- **Driver behaviour is not modelled in supply** - a driver may log off early or decline a booking.

## 6. Interpretation

The gap table turns "the city is busy" into a precise list: *which* zones will be short, by *how many* autos, and
*which* zones can spare autos without becoming short themselves. Notebook 05 uses exactly this table.
"""),
]

# =============================================================================
# 05 - OPTIMISATION
# =============================================================================
nb05 = [
("md", f"""
# 05 · Coordinated driver repositioning with OR-Tools

{BANNER}

**The problem:** if every idle driver independently drives to "the busiest zone", they all arrive at the same place
and create a new surplus there. We need **one central decision** for all drivers at once.

**Decision:** for every eligible idle driver *d* and every short zone *z*: move (1) or not (0).

**Objective - minimise the total cost** (weights in `src/config.py → OptimisationConfig`):

| Cost term | Weight | Meaning |
|---|---|---|
| expected unserved requests (all zones, after the moves) | `w_unserved` = 30 | the main goal |
| empty kilometres | `w_distance` = 1 | 1 point ≈ 1 km |
| kWh used repositioning | `w_energy` = 2 | battery is precious |
| minutes of driving | `w_eta` = 0.1 | driver time |
| per move | `w_move` = 2 | do not move for a tiny gain |
| autos above a destination's need | `w_overflow` = 4 | no herding |

So a move happens only if it is expected to save more unserved requests than it costs in km, energy and time.

**Hard rules (constraints):** one destination per driver · only idle, eligible drivers (no passenger, enough shift
left, no scheduled pickup soon, battery OK) · predicted battery on arrival ≥ 15% reserve (with a 15% margin) ·
max 8 km / 25 min · autos leaving a zone ≤ that zone's spare autos · autos sent to a zone ≤ its shortage + 1.
"""),
("code", SETUP),
("code", '''
from src.config import get_config
from src.data_processing.loader import load_world
from src.forecasting.models import DemandForecaster
from src.energy_prediction.model import EnergyPredictor
from src.optimisation.supply_demand import imbalance_table
from src.optimisation.repositioning import eligible_drivers, candidate_moves, optimise, to_recommendations, greedy_heuristic
from src.optimisation.strategies import NoRepositioning, ReactiveHeuristic
from src.simulation.engine import FleetSimulator
from src.simulation.experiments import default_scenarios, scenario_requests, load_lambda

world = load_world()
fc, energy = DemandForecaster.load(world=world), EnergyPredictor.load()
print("Forecaster:", fc.source, "\\nEnergy model:", energy.source)
cfg = world.ctx.config
oc, bc = cfg.optimisation, cfg.battery
'''),
("md", "## 1. A realistic moment: 07:30 on a test weekday (status quo so far)"),
("code", '''
sc = default_scenarios(world)["weekday_normal"]
req = scenario_requests(world, sc, seed=1, lam=load_lambda())
sim = FleetSimulator(world.ctx, world.vehicles, world.shifts, req, sc.day * 1440 + 300, (sc.day + 1) * 1440,
                     strategy=NoRepositioning(), seed=1001)
sim.run(until=sc.day * 1440 + 7 * 60 + 30)
t, H = sim.t, oc.horizon_min
imb = imbalance_table(sim, t, fc.predict_at(sim.demand_counts, t // 15, world.ctx), H)
imb[["zone_name", "forecast_demand", "effective_supply", "demand_gap", "surplus_autos", "status"]].round(2)
'''),
("md", "## 2. Which drivers may be moved? (and why the others may not)"),
("code", '''
drivers = eligible_drivers(sim, t, oc, bc)
print(drivers.eligible.value_counts().rename({True: "eligible", False: "not eligible"}).to_string())
drivers[~drivers.eligible].exclusion_reason.value_counts().to_frame("drivers")
'''),
("md", "## 3. Candidate moves with predicted energy (unsafe moves are removed)"),
("code", '''
cand = candidate_moves(sim, t, drivers[drivers.eligible], imb, energy, oc, H)
print(f"{len(cand)} safe candidate (driver, zone) pairs")
cand.assign(to=lambda d: world.zones.zone_name.values[d.to_idx]).head(10)[
    ["vehicle_id", "to", "km", "eta_min", "energy_kwh", "battery_pct_used", "remaining_soc_pct", "is_safe", "arrival_weight"]].round(2)
'''),
("md", "## 4. Solve with OR-Tools (SCIP mixed-integer solver)"),
("code", '''
res = optimise(sim, t, imb, cand, oc, H)
print(f"method: {res['method']} | status: {res['status']} | objective: {res['objective']} | time: {res['solve_ms']} ms")
recs = to_recommendations(sim, t, res, imb, H)
rec_df = pd.DataFrame(recs)
rec_df[["vehicle_id" if "vehicle_id" in rec_df else "vehicle_idx", "from_zone_name", "dest_zone_name", "distance_km",
        "travel_time_min", "energy_kwh", "soc_now_pct", "soc_after_pct", "action"]] if len(rec_df) else rec_df
'''),
("code", '''
for r in recs[:3]:
    print("•", sim.vehicle_ids[r["vehicle_idx"]], "->", r["dest_zone_name"]); print("  ", r["reason"]); print()
'''),
("md", "## 5. Check every hard constraint in code"),
("code", '''
a = res["assignments"]
assert a.vehicle_idx.is_unique, "a driver got two destinations"
assert a.is_safe.all() and (a.remaining_soc_pct >= bc.min_reserve_pct).all(), "battery reserve violated"
assert (a.km <= oc.max_reposition_km).all() and (a.eta_min <= oc.max_reposition_eta_min).all()
out = a.groupby("from_idx").size()
assert all(out[z] <= np.floor(imb.surplus_autos.iloc[z] + 1e-6) for z in out.index), "zone stripped below need"
into = a.groupby("to_idx").size()
max_in = np.ceil(imb.expected_shortage / imb.trips_per_auto) + 1
assert all(into[z] <= max_in.iloc[z] for z in into.index), "too many autos sent to one zone"
statuses = [sim.status[v] for v in a.vehicle_idx]
assert all(s == 1 for s in statuses), "only IDLE autos (no passenger) may be moved"
print("All hard constraints satisfied for", len(a), "moves.")
print("Destinations:", into.rename(lambda z: imb.zone_name.iloc[z]).to_dict())
'''),
("md", "## 6. Compare with the simple reactive heuristic (Strategy B) and the greedy fallback"),
("code", '''
b_recs = ReactiveHeuristic().decide(sim, t)
b_dest = pd.Series([world.zones.zone_name.iloc[r["dest_zone_idx"]] for r in b_recs]).value_counts()
move_cost = (oc.w_distance * cand.km + oc.w_energy * cand.energy_kwh + oc.w_eta * cand.eta_min + oc.w_move).values
max_out = np.floor(imb.surplus_autos.values + 1e-6).astype(int)
g_sel = greedy_heuristic(cand, imb.forecast_demand.values, imb.trips_per_auto.values, imb.effective_supply.values,
                         max_out, max_in.astype(int).values, move_cost, oc)
comparison = pd.DataFrame({
    "B reactive heuristic": [len(b_recs), round(sum(r["distance_km"] for r in b_recs), 1), b_dest.to_dict()],
    "C OR-Tools optimiser": [len(a), round(a.km.sum(), 1), into.rename(lambda z: imb.zone_name.iloc[z]).to_dict()],
    "C greedy fallback": [len(g_sel), round(cand.iloc[g_sel].km.sum(), 1), cand.iloc[g_sel].groupby("to_idx").size().rename(lambda z: imb.zone_name.iloc[z]).to_dict()],
}, index=["moves", "total km", "destinations"])
comparison
'''),
("md", "B only looks at the last 15 minutes, so it chases demand that has already happened. C looks at the next hour, counts autos about to become free, and weighs each move's cost."),
("md", "## 7. What do the weights do?\nRaising `w_unserved` makes the system more willing to move drivers; lowering it makes it cautious."),
("code", '''
import copy
rows = []
for w in [5, 15, 30, 60, 120]:
    oc2 = copy.deepcopy(oc); oc2.w_unserved = w
    r = optimise(sim, t, imb, cand, oc2, H)
    rows.append({"w_unserved": w, "moves": len(r["assignments"]), "km": round(r["assignments"].km.sum(), 1) if len(r["assignments"]) else 0})
pd.DataFrame(rows)
'''),
("md", "## 8. A real road route for one recommendation (OpenStreetMap + OSRM)"),
("code", '''
from src.routing.osrm import get_route, REPOSITION_LABEL
if recs:
    r = recs[0]; v = r["vehicle_idx"]
    route = get_route((sim.lat[v], sim.lon[v]), (r["dest_lat"], r["dest_lon"]), congestion=1.6)
    print(REPOSITION_LABEL)
    print(f"source: {route['source']} | verified road route: {route['verified_road_route']} | "
          f"{route['distance_km']} km | ~{route['duration_min']} min"); print(route["note"])
    g = np.array(route["geometry"])
    plt.figure(figsize=(6, 6)); plt.plot(g[:, 1], g[:, 0], "--", color="#10B981", lw=2, label="suggested repositioning route")
    plt.scatter([g[0, 1]], [g[0, 0]], color="#111827", zorder=3, label="driver now")
    plt.scatter([r["dest_lon"]], [r["dest_lat"]], color="#10B981", s=160, marker="*", zorder=3, label="high-demand waiting area")
    plt.legend(); plt.title(REPOSITION_LABEL, fontsize=8); plt.show()
'''),
("md", """
## 9. Interpretation

- The optimiser moves **only some** idle drivers, to **several** different zones, and never more than a zone's
  expected shortage - this is the "do not send everyone to the same place" rule working.
- Every move is explained (forecast, supply, shortage, distance, energy, battery after arrival).
- The reactive heuristic typically recommends more moves, because it reacts to the last 15 minutes and ignores
  autos that are about to become free.
- The greedy fallback gives similar - but not always identical - answers. It is used only if the solver fails or
  times out, so the system always returns safe recommendations.
- Whether these decisions actually help must be tested over a full day with randomness: that is notebook 06.
"""),
]

# =============================================================================
# 06 - SIMULATION AND EVALUATION
# =============================================================================
nb06 = [
("md", f"""
# 06 · Simulation and evaluation - does DemandFlow AI actually help?

{BANNER}

We run the same synthetic day three (or more) times - once per strategy - and compare the results.

| Strategy | What it does |
|---|---|
| **A** No repositioning | drivers wait where the last trip ended (status quo) |
| **B** Reactive heuristic | idle drivers go to zones with the biggest *current* shortage (last 15 min) |
| **C** DemandFlow AI | ML forecast + effective supply + EV-aware OR-Tools optimiser |
| C0 / CH (ablations) | C's optimiser without a forecast / with the historical-average forecast |

**Fairness:** all strategies get the same request stream, the same fleet and shifts, the same traffic and weather,
and the same random draws for driver rejections, cancellations and acceptance. Days come from the **test period**.

By default this notebook runs a **quick** version (2 scenarios × 1 seed, ~2 minutes). The full experiment
(6 scenarios × 3 seeds) runs with `python scripts/run_experiments.py` (~10-15 minutes); if its results exist,
section 4 loads them.
"""),
("code", SETUP),
("code", '''
from src.data_processing.loader import load_world
from src.forecasting.models import DemandForecaster
from src.energy_prediction.model import EnergyPredictor
from src.simulation.experiments import run_experiments, default_scenarios, METRIC_INFO

world = load_world()
fc, energy = DemandForecaster.load(world=world), EnergyPredictor.load()
print("Forecaster:", fc.source); print("Energy model:", energy.source)
pd.DataFrame([{"key": k, "label": s.label, "date": (world.start + pd.Timedelta(days=s.day)).date(),
               "demand x": s.demand_scale, "fleet x": s.fleet_scale} for k, s in default_scenarios(world).items()])
'''),
("md", "## 1. Quick run"),
("code", '''
QUICK_SCENARIOS = ["weekday_normal", "rainy_day"]
quick = run_experiments(world, fc, energy, QUICK_SCENARIOS, strategies=("A", "B", "C"), seeds=(1,))
cols = ["scenario", "strategy", "requests", "completed", "completion_rate_pct", "unserved", "avg_wait_min",
        "fleet_utilisation_pct", "avg_idle_min_per_driver_hour", "empty_km", "reposition_km",
        "reposition_energy_kwh", "repositioning_moves", "unnecessary_moves", "driver_earnings_per_hour_inr",
        "battery_reserve_violations"]
quick[cols]
'''),
("md", "## 2. Hour-by-hour view of one day: where does C help?"),
("code", '''
from src.simulation.experiments import scenario_requests, fleet_for, run_one, load_lambda
from src.optimisation.strategies import make_strategy
sc = default_scenarios(world)["weekday_normal"]
req, veh = scenario_requests(world, sc, 1, load_lambda()), fleet_for(world, sc, 1)
hourly = {}
for s in ["A", "B", "C"]:
    sim = run_one(world, sc, make_strategy(s, fc, energy), 1, req, veh)
    b = sim.bookings_frame()
    b["hour"] = (b.request_minute // 60) % 24
    hourly[s] = b.groupby("hour").status.apply(lambda x: x.isin(["unserved_no_vehicle", "rejected_by_drivers"]).sum())
hourly = pd.DataFrame(hourly)
hourly.plot.bar(figsize=(12, 3.8), color=["#9CA3AF", "#F59E0B", "#10B981"])
plt.title("Unserved requests by hour - A vs B vs C (same demand)"); plt.ylabel("unserved"); plt.show()
'''),
("md", "## 3. Comparative charts (quick run)"),
("code", '''
metrics = ["unserved", "avg_wait_min", "empty_km", "driver_earnings_per_hour_inr"]
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
for ax, m in zip(axes, metrics):
    sns.barplot(data=quick, x="scenario", y=m, hue="strategy", ax=ax, palette=["#9CA3AF", "#F59E0B", "#10B981"])
    ax.set_title(f"{METRIC_INFO[m][0]}\\n({METRIC_INFO[m][1]} is better)", fontsize=9); ax.set_xlabel("")
    ax.legend(fontsize=6) if m == metrics[0] else ax.get_legend().remove()
plt.tight_layout(); plt.show()
'''),
("md", "## 4. Full experiment results (from `scripts/run_experiments.py`)"),
("code", '''
full_path = ROOT / "reports" / "experiment_results.csv"
if full_path.exists():
    full = pd.read_csv(full_path)
    print(f"{len(full)} runs: {full.scenario.nunique()} scenarios x {full.seed.nunique()} seeds x {full.strategy.nunique()} strategies")
    overall = full.groupby("strategy")[list(METRIC_INFO)].mean().T.round(2)
    overall.insert(0, "better", [METRIC_INFO[m][1] for m in overall.index])
    display(overall)
    pivot = full.pivot_table(index=["scenario", "seed"], columns="strategy", values="unserved")
    if {"A_no_repositioning", "C_demandflow_ai"} <= set(pivot.columns):
        wins = (pivot["C_demandflow_ai"] < pivot["A_no_repositioning"]).mean() * 100
        print(f"C had fewer unserved requests than A in {wins:.0f}% of scenario-seed pairs")
else:
    print("Run `python scripts/run_experiments.py` to create the full results.")
'''),
("code", '''
if full_path.exists():
    sub = full[full.strategy.isin(["A_no_repositioning", "B_reactive_heuristic", "C_demandflow_ai"])]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    sns.barplot(data=sub, x="scenario", y="unserved", hue="strategy", ax=axes[0], palette=["#9CA3AF", "#F59E0B", "#10B981"])
    axes[0].set_title("Unserved requests per day (mean ± 95% CI over seeds)"); axes[0].tick_params(axis="x", rotation=20)
    sns.scatterplot(data=full, x="reposition_km", y="unserved", hue="strategy", style="strategy", s=60, ax=axes[1])
    axes[1].set_title("Trade-off: repositioning km vs unserved requests (each dot = one day)")
    plt.tight_layout(); plt.show()
'''),
("md", """
## 5. Trade-offs and limitations

- **Moving costs something.** C adds empty kilometres and some energy. The weights decide how many km one extra
  served booking is worth; change them on the Settings page or in `src/config.py`.
- **B moves a lot.** Reacting to the last 15 minutes sends autos to demand that has often already been served or
  lost, which creates many "unnecessary" moves (no booking within 20 minutes of arriving).
- **Forecast quality is not everything.** The ablation CH (historical-average forecast) can be close to C: with
  ~1 request per zone per 15 minutes, a lot of the decision value comes from coordinated, battery-aware
  optimisation over a 60-minute window, not only from a few points of extra forecast accuracy. This is an honest
  finding of the synthetic experiment and worth re-checking with real data.
- **Synthetic world.** The size of the improvement depends on synthetic choices (zone sizes, pickup radius,
  acceptance rate). The real benefit for NURA must be measured with real data, ideally with a controlled pilot.

## 6. Interpretation

Read `EXPERIMENT_RESULTS.md` for the full, auto-generated summary. In the synthetic world, coordinated,
forecast-driven repositioning (C) serves more customers than doing nothing (A) and does so with far fewer
kilometres than the reactive heuristic (B) - while never planning a move that breaks the battery reserve.
"""),
]

for name, cells in [("01_data_exploration", nb01), ("02_demand_forecasting", nb02), ("03_energy_prediction", nb03),
                    ("04_supply_demand_analysis", nb04), ("05_repositioning_optimisation", nb05),
                    ("06_simulation_and_evaluation", nb06)]:
    build(cells, NB / f"{name}.ipynb")
    print("wrote", NB / f"{name}.ipynb")
