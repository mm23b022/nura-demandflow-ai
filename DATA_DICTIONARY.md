# DATA DICTIONARY

> **SYNTHETIC DEMONSTRATION DATA - NOT REAL NURA DATA.** Produced by `python generate_synthetic_data.py` (seed 42). Nothing here describes NURA Electric Mobility's real fleet, customers or operations.

Datatypes are read from the files; timestamps are local Chennai time (IST) without a timezone suffix. Regenerate this file with `python scripts/build_data_dictionary.py`.

Other files: `zones.geojson` (zone polygons for maps), `dataset_manifest.json` (row counts, seed, history KPIs), `hidden_ground_truth/expected_demand_lambda.npy` (expected demand before randomness - evaluation only, never a model input).

## zones.csv

The 18 operating zones. Centres are real Chennai neighbourhood locations; boundaries are Voronoi cells clipped to an approximate service area. Demand levels and zone types are synthetic assumptions.

Rows: 18

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `zone_id` | string | - | Zone identifier (Z01-Z18) |
| `zone_name` | string | - | Chennai neighbourhood the zone is centred on |
| `lat` | float64 | degrees | Zone centre latitude (WGS84) |
| `lon` | float64 | degrees | Zone centre longitude (WGS84) |
| `zone_type` | string | - | transit / residential / office / commercial / event - drives the daily demand profile |
| `demand_weight` | float64 | relative | Relative demand level used by the generator |
| `has_charging_hub` | bool | bool | True if a charging hub is located in the zone |
| `polygon_wkt` | string | WKT | Zone boundary polygon (lon lat order) |
| `area_km2` | float64 | km² | Zone area |
| `h3_res7` | string | H3 index | Uber H3 cell (resolution 7) containing the zone centre |

## zone_travel_matrix.csv

Zone-centre to zone-centre road distance and free-flow driving time.

Rows: 324

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `from_zone_id` | string | - | Origin zone |
| `to_zone_id` | string | - | Destination zone |
| `road_distance_km` | float64 | km | Road distance (OSRM on OpenStreetMap), or labelled estimate |
| `freeflow_duration_min` | float64 | min | Free-flow car driving time from OSRM; the simulator slows it for autos and traffic |
| `source` | string | - | osrm_road_network = real road network; fallback_estimate = straight line x 1.35 |

## charging_hubs.csv

Charging hubs (synthetic locations near zone centres).

Rows: 6

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `hub_id` | string | - | Hub identifier |
| `zone_id` | string | - | Zone of the hub |
| `lat` | float64 | degrees | Latitude |
| `lon` | float64 | degrees | Longitude |
| `n_chargers` | int64 | count | Chargers at the hub |
| `charger_power_kw` | float64 | kW | Power per charger |

## vehicles.csv

The 200 synthetic electric autos.

Rows: 200

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `vehicle_id` | string | - | Vehicle identifier (NV001...) |
| `model` | string | - | Synthetic model name with nominal battery size |
| `battery_capacity_kwh` | float64 | kWh | Nominal battery capacity |
| `soh_pct` | float64 | % | Battery State of Health (usable / nominal capacity) |
| `commission_year` | int64 | year | Year the auto joined the fleet |
| `odometer_start_km` | float64 | km | Odometer at the start of the data period |
| `home_hub_id` | string | - | Charging hub normally used |
| `assigned_driver_id` | string | - | Driver who uses this auto |
| `efficiency_factor_hidden` | float64 | ratio | HIDDEN ground-truth energy efficiency multiplier. Never used as a model feature; the energy model must learn it from history. |
| `home_zone_id` | string | - | Where the driver starts each shift (driver's home zone) |

## drivers.csv

The 200 synthetic drivers (no real names).

Rows: 200

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `driver_id` | string | - | Driver identifier |
| `display_name` | string | - | Placeholder name |
| `vehicle_id` | string | - | Assigned auto |
| `shift_type` | string | - | early (06:00) / general (10:00) / late (14:30) |
| `experience_years` | int64 | years | Driving experience |
| `rating` | float64 | 1-5 | Customer rating |
| `reposition_acceptance_propensity` | float64 | 0-1 | How willing the driver is to accept suggestions (informational) |
| `home_zone_id` | string | - | Home zone |
| `weekly_off_day` | int64 | 0-6 | Weekly day off (0 = Monday) |

## driver_shifts.csv

One row per driver per working day.

Rows: 6,989

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `shift_id` | string | - | Shift identifier |
| `driver_id` | string | - | Driver |
| `vehicle_id` | string | - | Auto used |
| `date` | string | date | Working day |
| `planned_start_ts` | datetime | timestamp | Planned start |
| `planned_end_ts` | datetime | timestamp | Planned end |
| `break_start_ts` | datetime | timestamp | Planned break start (outside peaks) |
| `break_end_ts` | datetime | timestamp | Planned break end |
| `actual_start_ts` | datetime | timestamp | When the driver came online in the simulation |
| `actual_end_ts` | datetime | timestamp | When the driver went offline (after finishing any trip) |
| `trips_completed` | int64 | count | Trips completed in the shift |

## bookings.csv

Every booking REQUEST (served or not) - the true demand. Outcomes come from simulating the fleet with no repositioning (status quo).

Rows: 61,547

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `booking_id` | string | - | Booking identifier |
| `request_ts` | datetime | timestamp | When the customer asked for an auto (for scheduled bookings: the requested pickup time) |
| `pickup_zone_id` | string | - | Pickup zone |
| `drop_zone_id` | string | - | Drop zone |
| `pickup_lat` | float64 | degrees | Pickup latitude |
| `pickup_lon` | float64 | degrees | Pickup longitude |
| `drop_lat` | float64 | degrees | Drop latitude |
| `drop_lon` | float64 | degrees | Drop longitude |
| `trip_distance_km` | float64 | km | Road distance of the customer trip |
| `passengers` | int64 | count | 1-3 passengers |
| `customer_patience_min` | float64 | min | How long this customer is willing to wait (drives cancellations) |
| `booking_type` | string | - | on_demand or scheduled |
| `scheduled_lead_min` | int64 | min | How far in advance a scheduled booking was made (0 for on-demand) |
| `pickup_h3_res9` | string | H3 index | H3 cell (resolution 9) of the pickup point |
| `status` | string | - | completed / cancelled_by_customer / unserved_no_vehicle / rejected_by_drivers / open_at_sim_end |
| `vehicle_id` | string | - | Auto that took the booking (blank if none) |
| `driver_id` | string | - | Driver (blank if none) |
| `driver_rejections` | int64 | count | Drivers who declined the booking before it was assigned or dropped |
| `assigned_ts` | datetime | timestamp | When a vehicle was assigned |
| `pickup_eta_min` | float64 | min | Estimated time to reach the customer |
| `pickup_distance_km` | float64 | km | Empty distance driven to the pickup |
| `pickup_ts` | datetime | timestamp | When the customer was picked up |
| `dropoff_ts` | datetime | timestamp | When the trip ended |
| `customer_wait_min` | float64 | min | Request to pickup |
| `trip_duration_min` | float64 | min | Pickup to drop-off |
| `fare_inr` | float64 | INR | Synthetic fare: 50 for first 1.8 km + 18/km |
| `energy_kwh` | float64 | kWh | Energy used on the customer trip |

## scheduled_bookings.csv

Bookings made in advance (about 4%). A vehicle is committed 45 minutes before pickup.

Rows: 2,458

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `scheduled_id` | string | - | Identifier |
| `booking_id` | string | - | Matching row in bookings.csv |
| `created_ts` | datetime | timestamp | When the booking was made |
| `scheduled_pickup_ts` | datetime | timestamp | Requested pickup time |
| `pickup_zone_id` | string | - | Pickup zone |
| `drop_zone_id` | string | - | Drop zone |
| `assigned_vehicle_id` | string | - | Committed auto |
| `assigned_driver_id` | string | - | Committed driver |
| `final_status` | string | - | Outcome |

## vehicle_locations.csv

GPS ping every 15 minutes for every auto on shift.

Rows: 252,304

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `timestamp` | datetime | timestamp | Ping time |
| `vehicle_id` | string | - | Auto |
| `lat` | float64 | degrees | Latitude (positions while driving are interpolated between zone points) |
| `lon` | float64 | degrees | Longitude |
| `zone_id` | string | - | Current (or origin) zone |
| `status` | string | - | idle / to_pickup / on_trip / repositioning / to_charger / charge_queue / charging / break |
| `soc_pct` | float64 | % | Battery state of charge |

## battery_telemetry.csv

Battery reading every 30 minutes for every auto on shift.

Rows: 126,210

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `timestamp` | datetime | timestamp | Reading time |
| `vehicle_id` | string | - | Auto |
| `soc_pct` | float64 | % | State of charge |
| `soh_pct` | float64 | % | State of health |
| `battery_temp_c` | float64 | °C | Pack temperature (ambient + load/charging heat) |
| `pack_voltage_v` | float64 | V | Pack voltage (~48-56 V) |
| `odometer_km` | float64 | km | Odometer |
| `energy_used_cum_kwh` | float64 | kWh | Energy used since the start of the data |
| `status` | string | - | Vehicle status |

## charging_sessions.csv

Charging events: opportunity charging at hubs during shifts, and overnight home/depot charging.

Rows: 7,027

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `session_id` | string | - | Identifier |
| `vehicle_id` | string | - | Auto |
| `hub_id` | string | - | Hub, or HOME-<zone> for overnight charging |
| `zone_id` | string | - | Zone |
| `start_soc_pct` | float64 | % | SOC at start |
| `end_soc_pct` | float64 | % | SOC at end |
| `energy_added_kwh` | float64 | kWh | Energy added to the battery |
| `session_type` | string | - | opportunity / overnight_home_or_depot |
| `start_ts` | datetime | timestamp | Start |
| `end_ts` | datetime | timestamp | End |

## traffic_conditions.csv

Traffic per zone every 15 minutes (a proxy, not measured data).

Rows: 72,576

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `timestamp` | datetime | timestamp | Slot start |
| `zone_id` | string | - | Zone |
| `congestion_index` | float64 | ratio | 1.0 = free flow; 2.0 = trips take twice as long |
| `avg_speed_kmph` | float64 | km/h | Typical auto speed = 26 / congestion |
| `road_condition` | string | - | normal / waterlogged (heavy rain in low-lying zones) |

## weather_conditions.csv

City-wide hourly weather (synthetic, Sept-Oct style).

Rows: 1,008

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `timestamp` | datetime | timestamp | Hour |
| `temperature_c` | float64 | °C | Air temperature |
| `humidity_pct` | float64 | % | Relative humidity |
| `rain_mm` | float64 | mm/h | Rainfall |
| `condition` | string | - | clear / cloudy / drizzle / rain / heavy_rain |

## special_events.csv

Synthetic special events that raise local demand (known in advance).

Rows: 8

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `event_id` | string | - | Event |
| `event_name` | string | - | Description (synthetic) |
| `zone_id` | string | - | Affected zone |
| `start_ts` | datetime | timestamp | Effect start |
| `end_ts` | datetime | timestamp | Effect end |
| `demand_multiplier` | float64 | ratio | Demand multiplier in the zone |
| `phase` | string | - | before / during / after the event |

## trip_energy_log.csv

One row per driving leg - the training data for the energy model.

Rows: 85,237

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `leg_id` | string | - | Identifier |
| `vehicle_id` | string | - | Auto |
| `leg_type` | string | - | trip / pickup / reposition / to_charger |
| `start_ts` | datetime | timestamp | Leg start |
| `from_zone_id` | string | - | Origin zone |
| `to_zone_id` | string | - | Destination zone |
| `distance_km` | float64 | km | Distance driven |
| `duration_min` | float64 | min | Driving time |
| `avg_speed_kmph` | float64 | km/h | Average speed |
| `congestion_index` | float64 | ratio | Average congestion on the leg |
| `passengers` | int64 | count | Passengers on board |
| `load_kg` | float64 | kg | Driver + passengers |
| `start_soc_pct` | float64 | % | SOC at leg start |
| `soh` | float64 | 0-1 | Battery health |
| `battery_capacity_kwh` | float64 | kWh | Nominal capacity |
| `ambient_temp_c` | float64 | °C | Air temperature |
| `rain_mm` | float64 | mm/h | Rain |
| `energy_kwh` | float64 | kWh | Energy actually used (target of Model 3) |
