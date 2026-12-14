"""
Physically plausible energy model for a 3-wheeler electric auto.

This is the "ground truth" used by the SYNTHETIC generator and simulator.
The ML energy model (Model 3) never sees this formula - it only sees trips and
their measured energy, and must learn the relationship from data.

Assumptions (documented in MODEL_CARD.md):
- Usable battery: 7.4 or 8.0 kWh nominal x State of Health (SOH).
- Base consumption ~52 Wh/km for an empty auto at moderate city speed.
- Stop-and-go traffic adds ~14 Wh/km per unit of congestion above free flow.
- Aerodynamic drag grows with speed^2 (small at auto speeds).
- Each kg of passenger load adds ~0.045 Wh/km.
- Older batteries (lower SOH) waste a bit more energy (internal resistance).
- Hot weather (>32 C) adds a small cooling / efficiency penalty.
- Each vehicle has a hidden efficiency factor (+/- ~8 %) for motor/tyre wear.
Result: ~55-90 Wh/km -> roughly 85-120 km of range on a full battery,
which is in the range reported for Indian e-autos.
"""
from __future__ import annotations

import numpy as np

FREE_FLOW_SPEED_KMPH = 26.0     # typical auto cruising speed in Chennai without congestion
PASSENGER_KG = 70.0
DRIVER_KG = 70.0


def energy_wh_per_km(avg_speed_kmph, congestion, load_kg, soh, ambient_temp_c, vehicle_factor=1.0):
    """Mean energy use per km (Wh/km). Works with numpy arrays."""
    avg_speed_kmph = np.asarray(avg_speed_kmph, dtype=float)
    base = 52.0
    aero = 0.004 * avg_speed_kmph ** 2
    stop_go = 14.0 * np.clip(np.asarray(congestion, dtype=float) - 1.0, 0, None)
    load = 0.045 * np.asarray(load_kg, dtype=float)
    heat = 0.3 * np.clip(np.asarray(ambient_temp_c, dtype=float) - 32.0, 0, None)
    aux = 1.5
    wh_km = (base + aero + stop_go + load + heat + aux) * (1.0 + 0.35 * (1.0 - np.asarray(soh, dtype=float)))
    return wh_km * vehicle_factor


def true_energy_kwh(distance_km, avg_speed_kmph, congestion, load_kg, soh, ambient_temp_c,
                    vehicle_factor=1.0, rng: np.random.Generator | None = None, noise_sigma=0.06):
    """Energy actually consumed (kWh), with random trip-to-trip variation."""
    e = np.asarray(distance_km, dtype=float) * energy_wh_per_km(
        avg_speed_kmph, congestion, load_kg, soh, ambient_temp_c, vehicle_factor) / 1000.0
    if rng is not None:
        e = e * rng.lognormal(0.0, noise_sigma, size=np.shape(e))
    return e


def nominal_energy_kwh(distance_km, congestion=1.4, load_kg=DRIVER_KG, soh=0.92, ambient_temp_c=31.0):
    """
    Simple physics estimate used by the booking DISPATCHER (same for every
    strategy). It does not know each vehicle's hidden efficiency factor.
    """
    speed = FREE_FLOW_SPEED_KMPH / np.asarray(congestion, dtype=float)
    return np.asarray(distance_km, dtype=float) * energy_wh_per_km(speed, congestion, load_kg, soh, ambient_temp_c) / 1000.0
