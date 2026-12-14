"""
Write DATA_DICTIONARY.md from the actual CSV files (datatypes are read from the data,
descriptions come from the table below).   python scripts/build_data_dictionary.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA_DIR, DATA_LABEL  # noqa: E402

D = {
    "zones.csv": ("The 18 operating zones. Centres are real Chennai neighbourhood locations; boundaries are Voronoi cells clipped to an approximate service area. Demand levels and zone types are synthetic assumptions.", {
        "zone_id": ("-", "Zone identifier (Z01-Z18)"), "zone_name": ("-", "Chennai neighbourhood the zone is centred on"),
        "lat": ("degrees", "Zone centre latitude (WGS84)"), "lon": ("degrees", "Zone centre longitude (WGS84)"),
        "zone_type": ("-", "transit / residential / office / commercial / event - drives the daily demand profile"),
        "demand_weight": ("relative", "Relative demand level used by the generator"),
        "has_charging_hub": ("bool", "True if a charging hub is located in the zone"),
        "polygon_wkt": ("WKT", "Zone boundary polygon (lon lat order)"), "area_km2": ("km²", "Zone area"),
        "h3_res7": ("H3 index", "Uber H3 cell (resolution 7) containing the zone centre")}),
    "zone_travel_matrix.csv": ("Zone-centre to zone-centre road distance and free-flow driving time.", {
        "from_zone_id": ("-", "Origin zone"), "to_zone_id": ("-", "Destination zone"),
        "road_distance_km": ("km", "Road distance (OSRM on OpenStreetMap), or labelled estimate"),
        "freeflow_duration_min": ("min", "Free-flow car driving time from OSRM; the simulator slows it for autos and traffic"),
        "source": ("-", "osrm_road_network = real road network; fallback_estimate = straight line x 1.35")}),
    "charging_hubs.csv": ("Charging hubs (synthetic locations near zone centres).", {
        "hub_id": ("-", "Hub identifier"), "zone_id": ("-", "Zone of the hub"), "lat": ("degrees", "Latitude"),
        "lon": ("degrees", "Longitude"), "n_chargers": ("count", "Chargers at the hub"),
        "charger_power_kw": ("kW", "Power per charger")}),
    "vehicles.csv": ("The 200 synthetic electric autos.", {
        "vehicle_id": ("-", "Vehicle identifier (NV001...)"), "model": ("-", "Synthetic model name with nominal battery size"),
        "battery_capacity_kwh": ("kWh", "Nominal battery capacity"), "soh_pct": ("%", "Battery State of Health (usable / nominal capacity)"),
        "commission_year": ("year", "Year the auto joined the fleet"), "odometer_start_km": ("km", "Odometer at the start of the data period"),
        "home_hub_id": ("-", "Charging hub normally used"), "home_zone_id": ("-", "Where the driver starts each shift (driver's home zone)"),
        "assigned_driver_id": ("-", "Driver who uses this auto"),
        "efficiency_factor_hidden": ("ratio", "HIDDEN ground-truth energy efficiency multiplier. Never used as a model feature; the energy model must learn it from history.")}),
    "drivers.csv": ("The 200 synthetic drivers (no real names).", {
        "driver_id": ("-", "Driver identifier"), "display_name": ("-", "Placeholder name"), "vehicle_id": ("-", "Assigned auto"),
        "shift_type": ("-", "early (06:00) / general (10:00) / late (14:30)"), "experience_years": ("years", "Driving experience"),
        "rating": ("1-5", "Customer rating"), "reposition_acceptance_propensity": ("0-1", "How willing the driver is to accept suggestions (informational)"),
        "home_zone_id": ("-", "Home zone"), "weekly_off_day": ("0-6", "Weekly day off (0 = Monday)")}),
    "driver_shifts.csv": ("One row per driver per working day.", {
        "shift_id": ("-", "Shift identifier"), "driver_id": ("-", "Driver"), "vehicle_id": ("-", "Auto used"), "date": ("date", "Working day"),
        "planned_start_ts": ("timestamp", "Planned start"), "planned_end_ts": ("timestamp", "Planned end"),
        "break_start_ts": ("timestamp", "Planned break start (outside peaks)"), "break_end_ts": ("timestamp", "Planned break end"),
        "actual_start_ts": ("timestamp", "When the driver came online in the simulation"),
        "actual_end_ts": ("timestamp", "When the driver went offline (after finishing any trip)"),
        "trips_completed": ("count", "Trips completed in the shift")}),
    "bookings.csv": ("Every booking REQUEST (served or not) - the true demand. Outcomes come from simulating the fleet with no repositioning (status quo).", {
        "booking_id": ("-", "Booking identifier"), "request_ts": ("timestamp", "When the customer asked for an auto (for scheduled bookings: the requested pickup time)"),
        "pickup_zone_id": ("-", "Pickup zone"), "drop_zone_id": ("-", "Drop zone"),
        "pickup_lat": ("degrees", "Pickup latitude"), "pickup_lon": ("degrees", "Pickup longitude"),
        "drop_lat": ("degrees", "Drop latitude"), "drop_lon": ("degrees", "Drop longitude"),
        "trip_distance_km": ("km", "Road distance of the customer trip"), "passengers": ("count", "1-3 passengers"),
        "customer_patience_min": ("min", "How long this customer is willing to wait (drives cancellations)"),
        "booking_type": ("-", "on_demand or scheduled"), "scheduled_lead_min": ("min", "How far in advance a scheduled booking was made (0 for on-demand)"),
        "pickup_h3_res9": ("H3 index", "H3 cell (resolution 9) of the pickup point"),
        "status": ("-", "completed / cancelled_by_customer / unserved_no_vehicle / rejected_by_drivers / open_at_sim_end"),
        "vehicle_id": ("-", "Auto that took the booking (blank if none)"), "driver_id": ("-", "Driver (blank if none)"),
        "driver_rejections": ("count", "Drivers who declined the booking before it was assigned or dropped"),
        "assigned_ts": ("timestamp", "When a vehicle was assigned"), "pickup_eta_min": ("min", "Estimated time to reach the customer"),
        "pickup_distance_km": ("km", "Empty distance driven to the pickup"), "pickup_ts": ("timestamp", "When the customer was picked up"),
        "dropoff_ts": ("timestamp", "When the trip ended"), "customer_wait_min": ("min", "Request to pickup"),
        "trip_duration_min": ("min", "Pickup to drop-off"), "fare_inr": ("INR", "Synthetic fare: 50 for first 1.8 km + 18/km"),
        "energy_kwh": ("kWh", "Energy used on the customer trip")}),
    "scheduled_bookings.csv": ("Bookings made in advance (about 4%). A vehicle is committed 45 minutes before pickup.", {
        "scheduled_id": ("-", "Identifier"), "booking_id": ("-", "Matching row in bookings.csv"), "created_ts": ("timestamp", "When the booking was made"),
        "scheduled_pickup_ts": ("timestamp", "Requested pickup time"), "pickup_zone_id": ("-", "Pickup zone"), "drop_zone_id": ("-", "Drop zone"),
        "assigned_vehicle_id": ("-", "Committed auto"), "assigned_driver_id": ("-", "Committed driver"), "final_status": ("-", "Outcome")}),
    "vehicle_locations.csv": ("GPS ping every 15 minutes for every auto on shift.", {
        "timestamp": ("timestamp", "Ping time"), "vehicle_id": ("-", "Auto"), "lat": ("degrees", "Latitude (positions while driving are interpolated between zone points)"),
        "lon": ("degrees", "Longitude"), "zone_id": ("-", "Current (or origin) zone"), "status": ("-", "idle / to_pickup / on_trip / repositioning / to_charger / charge_queue / charging / break"),
        "soc_pct": ("%", "Battery state of charge")}),
    "battery_telemetry.csv": ("Battery reading every 30 minutes for every auto on shift.", {
        "timestamp": ("timestamp", "Reading time"), "vehicle_id": ("-", "Auto"), "soc_pct": ("%", "State of charge"), "soh_pct": ("%", "State of health"),
        "battery_temp_c": ("°C", "Pack temperature (ambient + load/charging heat)"), "pack_voltage_v": ("V", "Pack voltage (~48-56 V)"),
        "odometer_km": ("km", "Odometer"), "energy_used_cum_kwh": ("kWh", "Energy used since the start of the data"), "status": ("-", "Vehicle status")}),
    "charging_sessions.csv": ("Charging events: opportunity charging at hubs during shifts, and overnight home/depot charging.", {
        "session_id": ("-", "Identifier"), "vehicle_id": ("-", "Auto"), "hub_id": ("-", "Hub, or HOME-<zone> for overnight charging"),
        "zone_id": ("-", "Zone"), "start_soc_pct": ("%", "SOC at start"), "end_soc_pct": ("%", "SOC at end"),
        "energy_added_kwh": ("kWh", "Energy added to the battery"), "session_type": ("-", "opportunity / overnight_home_or_depot"),
        "start_ts": ("timestamp", "Start"), "end_ts": ("timestamp", "End")}),
    "traffic_conditions.csv": ("Traffic per zone every 15 minutes (a proxy, not measured data).", {
        "timestamp": ("timestamp", "Slot start"), "zone_id": ("-", "Zone"), "congestion_index": ("ratio", "1.0 = free flow; 2.0 = trips take twice as long"),
        "avg_speed_kmph": ("km/h", "Typical auto speed = 26 / congestion"), "road_condition": ("-", "normal / waterlogged (heavy rain in low-lying zones)")}),
    "weather_conditions.csv": ("City-wide hourly weather (synthetic, Sept-Oct style).", {
        "timestamp": ("timestamp", "Hour"), "temperature_c": ("°C", "Air temperature"), "humidity_pct": ("%", "Relative humidity"),
        "rain_mm": ("mm/h", "Rainfall"), "condition": ("-", "clear / cloudy / drizzle / rain / heavy_rain")}),
    "special_events.csv": ("Synthetic special events that raise local demand (known in advance).", {
        "event_id": ("-", "Event"), "event_name": ("-", "Description (synthetic)"), "zone_id": ("-", "Affected zone"),
        "start_ts": ("timestamp", "Effect start"), "end_ts": ("timestamp", "Effect end"),
        "demand_multiplier": ("ratio", "Demand multiplier in the zone"), "phase": ("-", "before / during / after the event")}),
    "trip_energy_log.csv": ("One row per driving leg - the training data for the energy model.", {
        "leg_id": ("-", "Identifier"), "vehicle_id": ("-", "Auto"), "leg_type": ("-", "trip / pickup / reposition / to_charger"),
        "start_ts": ("timestamp", "Leg start"), "from_zone_id": ("-", "Origin zone"), "to_zone_id": ("-", "Destination zone"),
        "distance_km": ("km", "Distance driven"), "duration_min": ("min", "Driving time"), "avg_speed_kmph": ("km/h", "Average speed"),
        "congestion_index": ("ratio", "Average congestion on the leg"), "passengers": ("count", "Passengers on board"),
        "load_kg": ("kg", "Driver + passengers"), "start_soc_pct": ("%", "SOC at leg start"), "soh": ("0-1", "Battery health"),
        "battery_capacity_kwh": ("kWh", "Nominal capacity"), "ambient_temp_c": ("°C", "Air temperature"), "rain_mm": ("mm/h", "Rain"),
        "energy_kwh": ("kWh", "Energy actually used (target of Model 3)")}),
}


def main():
    lines = ["# DATA DICTIONARY", "", f"> **{DATA_LABEL}.** Produced by `python generate_synthetic_data.py` (seed 42). "
             "Nothing here describes NURA Electric Mobility's real fleet, customers or operations.", "",
             "Datatypes are read from the files; timestamps are local Chennai time (IST) without a timezone suffix. "
             "Regenerate this file with `python scripts/build_data_dictionary.py`.", "",
             "Other files: `zones.geojson` (zone polygons for maps), `dataset_manifest.json` (row counts, seed, "
             "history KPIs), `hidden_ground_truth/expected_demand_lambda.npy` (expected demand before randomness - "
             "evaluation only, never a model input).", ""]
    for f, (desc, cols) in D.items():
        df = pd.read_csv(DATA_DIR / f, nrows=2000)
        lines += [f"## {f}", "", desc, "", f"Rows: {sum(1 for _ in open(DATA_DIR / f)) - 1:,}", "",
                  "| Column | Type | Unit | Meaning |", "|---|---|---|---|"]
        for c in df.columns:
            dt = str(df[c].dtype)
            if c.endswith("_ts") or c == "timestamp":
                dt = "datetime"
            elif dt in ("object", "str", "string"):
                dt = "string"
            unit, meaning = cols.get(c, ("-", ""))
            lines.append(f"| `{c}` | {dt} | {unit} | {meaning} |")
        missing = set(df.columns) - set(cols)
        assert not missing, f"{f}: undocumented columns {missing}"
        lines.append("")
    (ROOT / "DATA_DICTIONARY.md").write_text("\n".join(lines))
    print("wrote DATA_DICTIONARY.md")


if __name__ == "__main__":
    main()
