"""
Central configuration for NURA DemandFlow AI.

Everything that a user may want to change (paths, seeds, fleet size, battery
reserve, optimisation weights) lives here so that the generator, notebooks,
simulation and backend all read the SAME values.

Values can be overridden with environment variables (see .env.example).

ALL DATA PRODUCED BY THIS PROJECT IS SYNTHETIC DEMONSTRATION DATA.
It does not represent NURA Electric Mobility's real fleet or operations.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

# --------------------------------------------------------------------------
# Paths. PROJECT_ROOT is found from this file, so imports work from anywhere
# (project root, notebooks/ folder, tests, backend).
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    """Very small .env loader (no extra dependency). Existing env vars win."""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

DATA_DIR = Path(os.getenv("NURA_DATA_DIR", PROJECT_ROOT / "data" / "synthetic"))
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = Path(os.getenv("NURA_MODELS_DIR", PROJECT_ROOT / "models"))
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATA_LABEL = "SYNTHETIC DEMONSTRATION DATA - NOT REAL NURA DATA"
DATASET_VERSION = "synthetic-v1.0"

# OSRM routing service. The public demo server is fine for a prototype;
# for production, self-host OSRM with a Chennai/Tamil Nadu OSM extract.
OSRM_URL = os.getenv("OSRM_URL", "https://router.project-osrm.org")
OSRM_TIMEOUT_S = float(os.getenv("OSRM_TIMEOUT_S", "6"))
ROUTING_ENABLED = os.getenv("ROUTING_ENABLED", "true").lower() == "true"


@dataclass
class GeneratorConfig:
    """Settings for the synthetic data generator."""
    seed: int = int(os.getenv("NURA_SEED", "42"))
    start_date: str = os.getenv("NURA_START_DATE", "2026-09-01")
    n_days: int = int(os.getenv("NURA_N_DAYS", "42"))           # 6 weeks
    n_vehicles: int = int(os.getenv("NURA_FLEET_SIZE", "200"))
    # Average daily booking requests across the whole city (before weather/event effects)
    city_daily_requests: float = float(os.getenv("NURA_DAILY_REQUESTS", "1450"))
    location_ping_minutes: int = 15      # vehicle_locations.csv sampling interval
    telemetry_minutes: int = 30          # battery_telemetry.csv sampling interval
    scheduled_share: float = 0.04        # share of bookings made in advance


@dataclass
class BatteryConfig:
    """Battery and charging assumptions (documented in MODEL_CARD.md)."""
    min_reserve_pct: float = float(os.getenv("NURA_MIN_RESERVE_PCT", "15"))   # never plan below this
    charge_trigger_pct: float = 25.0     # idle vehicle goes to charge below this
    charge_target_pct: float = 90.0      # opportunity charging stops here
    charger_power_kw: float = 3.3        # typical e-auto AC charger
    charger_efficiency: float = 0.92
    chargers_per_hub: int = 10
    energy_safety_margin: float = 0.15   # +15 % margin on predicted energy when checking safety


@dataclass
class DispatchConfig:
    """How the (simulated) booking dispatcher behaves. Same for every strategy."""
    max_pickup_eta_min: float = 18.0      # no vehicle within this ETA -> request unserved
    request_retry_min: int = 3            # an unmatched request keeps searching this long
    driver_reject_prob: float = 0.04      # driver declines an offered booking
    driver_accept_reposition_prob: float = float(os.getenv("NURA_ACCEPT_PROB", "0.8"))
    intra_zone_km: float = 1.8            # average pickup distance inside one zone
    auto_speed_factor: float = 1.15       # autos are a bit slower than OSRM car durations


@dataclass
class OptimisationConfig:
    """Weights and limits for the repositioning optimiser (Strategy C)."""
    horizon_min: int = 60                 # look-ahead window used for repositioning (uses the 60-min forecast)
    reposition_interval_min: int = 5      # how often the optimiser runs in simulation
    min_idle_min_before_move: float = 3.0 # do not move a driver who just became idle
    max_reposition_km: float = 8.0
    max_reposition_eta_min: float = 25.0
    min_shift_left_min: float = 40.0      # do not move a driver about to finish the shift
    recommendation_ttl_min: float = 12.0  # recommendation expiry
    max_share_of_shortage: float = 1.0    # send at most this x expected shortage to a zone
    # Objective weights (all configurable from the Settings page / API)
    # Unit: "1 point ~ 1 empty km". A lost booking is worth ~30 empty km to the business.
    w_unserved: float = 30.0              # cost per expected unserved request
    w_distance: float = 1.0               # cost per empty km
    w_energy: float = 2.0                 # cost per kWh used repositioning
    w_eta: float = 0.1                    # cost per minute of empty driving (driver time)
    w_move: float = 2.0                   # fixed cost per movement (avoid needless moves)
    w_overflow: float = 4.0               # cost per auto sent above a destination's need
    solver_time_limit_s: float = 2.0


@dataclass
class RevenueConfig:
    """Documented synthetic revenue model (NOT NURA's real tariff)."""
    base_fare_inr: float = 50.0           # covers first base_km
    base_km: float = 1.8
    per_km_inr: float = 18.0
    driver_share: float = 0.50            # share of fare counted as driver earnings


@dataclass
class AppConfig:
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    dispatch: DispatchConfig = field(default_factory=DispatchConfig)
    optimisation: OptimisationConfig = field(default_factory=OptimisationConfig)
    revenue: RevenueConfig = field(default_factory=RevenueConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def get_config() -> AppConfig:
    return AppConfig()
