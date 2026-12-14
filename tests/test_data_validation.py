"""Validate the generated synthetic dataset: schema, ranges and cross-file consistency."""
import numpy as np
import pandas as pd
import pytest
from shapely import wkt
from shapely.geometry import Point

from src.config import DATA_DIR
from src.data_processing.loader import REQUIRED_FILES, check_files

STATUSES = {"completed", "cancelled_by_customer", "unserved_no_vehicle", "rejected_by_drivers", "open_at_sim_end"}


@pytest.fixture(scope="module")
def bookings():
    return pd.read_csv(DATA_DIR / "bookings.csv", parse_dates=["request_ts", "assigned_ts", "pickup_ts", "dropoff_ts"])


def test_all_required_files_exist():
    assert check_files() == []
    for f in ["trip_energy_log.csv", "special_events.csv", "zones.geojson", "dataset_manifest.json",
              "_SYNTHETIC_DATA_NOTICE.txt"]:
        assert (DATA_DIR / f).exists(), f


def test_minimum_sizes(world, bookings):
    assert len(world.vehicles) >= 200 and len(world.drivers) >= 200
    assert 10 <= len(world.zones) <= 20
    assert 30 <= world.n_days <= 60
    assert len(bookings) >= 50_000


def test_synthetic_label_present(world):
    assert "SYNTHETIC" in world.manifest["data_label"]
    assert "SYNTHETIC" in (DATA_DIR / "_SYNTHETIC_DATA_NOTICE.txt").read_text()


def test_booking_status_values(bookings):
    assert set(bookings.status.unique()) <= STATUSES
    assert (bookings.status == "unserved_no_vehicle").sum() > 0, "some bookings must stay unserved"


def test_completed_booking_timeline(bookings):
    c = bookings[bookings.status == "completed"]
    assert c[["vehicle_id", "pickup_ts", "dropoff_ts", "fare_inr", "energy_kwh"]].notna().all().all()
    assert (c.dropoff_ts > c.pickup_ts).all()
    od = c[c.booking_type == "on_demand"]           # scheduled ones are assigned before their pickup time
    assert (od.assigned_ts >= od.request_ts).all()
    assert (c.fare_inr > 0).all() and (c.energy_kwh > 0).all()
    od = c[c.booking_type == "on_demand"]
    assert (od.pickup_ts >= od.request_ts).all()


def test_unserved_have_no_vehicle_or_trip(bookings):
    u = bookings[bookings.status == "unserved_no_vehicle"]
    assert u.pickup_ts.isna().all() and (u.fare_inr == 0).all()


def test_ranges(bookings):
    assert bookings.trip_distance_km.between(0.5, 60).all()
    assert bookings.passengers.between(1, 3).all()
    tele = pd.read_csv(DATA_DIR / "battery_telemetry.csv")
    assert tele.soc_pct.between(0, 100).all() and tele.soh_pct.between(75, 100).all()
    loc = pd.read_csv(DATA_DIR / "vehicle_locations.csv")
    assert loc.lat.between(12.85, 13.15).all() and loc.lon.between(80.05, 80.32).all()


def test_zone_ids_consistent(world, bookings):
    zids = set(world.zones.zone_id)
    assert set(bookings.pickup_zone_id) <= zids and set(bookings.drop_zone_id) <= zids


def test_pickups_inside_their_zone(world, bookings):
    polys = {z.zone_id: wkt.loads(z.polygon_wkt) for z in world.zones.itertuples()}
    s = bookings.sample(500, random_state=0)
    inside = [polys[z].buffer(0.002).contains(Point(lon, lat)) for z, lat, lon in zip(s.pickup_zone_id, s.pickup_lat, s.pickup_lon)]
    assert np.mean(inside) > 0.99


def test_charging_sessions_add_energy():
    ch = pd.read_csv(DATA_DIR / "charging_sessions.csv", parse_dates=["start_ts", "end_ts"])
    assert (ch.end_ts >= ch.start_ts).all()
    assert (ch.end_soc_pct >= ch.start_soc_pct).all() and (ch.energy_added_kwh >= 0).all()


def test_demand_has_daily_pattern(bookings):
    by_hour = bookings.groupby(bookings.request_ts.dt.hour).size()
    assert by_hour.loc[7:9].mean() > 3 * by_hour.loc[1:3].mean()
    assert by_hour.loc[17:20].mean() > by_hour.loc[12:14].mean()


def test_weekend_differs_from_weekday(bookings):
    b = bookings.assign(h=bookings.request_ts.dt.hour, wk=bookings.request_ts.dt.dayofweek >= 5)
    days = b.groupby("wk").request_ts.apply(lambda s: s.dt.date.nunique())
    morning = b[b.h.between(7, 9)].groupby("wk").size() / days
    assert morning[True] < morning[False]


def test_reproducible_generation(tmp_path):
    """Same seed -> identical bookings (short 3-day run, no network)."""
    from src.config import get_config
    from src.data_generation.generate import generate_dataset
    out = []
    for k in range(2):
        cfg = get_config(); cfg.generator.n_days = 3; cfg.generator.n_vehicles = 40
        d = tmp_path / f"r{k}"
        generate_dataset(d, cfg, use_osrm=False, log=lambda *a: None)
        out.append(pd.read_csv(d / "bookings.csv"))
    pd.testing.assert_frame_equal(out[0], out[1])
