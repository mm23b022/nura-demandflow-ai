import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running test (notebooks, full simulations)")
    config.addinivalue_line("markers", "e2e: needs a running server + built frontend")


@pytest.fixture(scope="session")
def world():
    from src.data_processing.loader import load_world
    return load_world()


@pytest.fixture(scope="session")
def models(world):
    from src.energy_prediction.model import EnergyPredictor
    from src.forecasting.models import DemandForecaster
    return DemandForecaster.load(world=world), EnergyPredictor.load()


@pytest.fixture(scope="session")
def morning_sim(world):
    """Status-quo simulation of a test weekday, stopped at 07:30."""
    from src.optimisation.strategies import NoRepositioning
    from src.simulation.engine import FleetSimulator
    from src.simulation.experiments import default_scenarios, load_lambda, scenario_requests
    sc = default_scenarios(world)["weekday_normal"]
    req = scenario_requests(world, sc, 1, load_lambda())
    sim = FleetSimulator(world.ctx, world.vehicles, world.shifts, req, sc.day * 1440 + 300, (sc.day + 1) * 1440,
                         strategy=NoRepositioning(), seed=1001)
    sim.run(until=sc.day * 1440 + 450)
    return sim
