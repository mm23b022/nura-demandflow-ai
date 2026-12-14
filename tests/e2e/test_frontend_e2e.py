"""
Browser test of the built dashboard (all 8 pages + key interactions).
Needs: the backend running on http://localhost:8000 with web/dist built, and Playwright + Chromium:
    pip install playwright && playwright install chromium
Run:  pytest tests/e2e -m e2e
"""
import os

import pytest

pytestmark = pytest.mark.e2e
BASE = os.getenv("NURA_E2E_URL", "http://localhost:8000")
PAGES = ["/", "/map", "/forecast", "/repositioning", "/vehicles", "/lab", "/models", "/settings"]


def _server_up():
    import requests
    try:
        return requests.get(f"{BASE}/api/health", timeout=3).status_code == 200
    except Exception:
        return False


@pytest.fixture(scope="module")
def page():
    pw = pytest.importorskip("playwright.sync_api")
    if not _server_up():
        pytest.skip("backend not running on " + BASE)
    with pw.sync_playwright() as p:
        exe = os.getenv("CHROME_PATH")
        browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.errors = errors
        yield pg
        browser.close()


@pytest.mark.parametrize("path", PAGES)
def test_page_renders_without_errors(page, path):
    page.goto(BASE + path, wait_until="networkidle")
    page.wait_for_timeout(1500)
    assert page.locator("h1").first.is_visible()
    assert "SYNTHETIC DATA" in page.content()
    assert not page.errors, page.errors


def test_navigation_links(page):
    page.goto(BASE + "/", wait_until="networkidle")
    for label, h1 in [("Live Demand Map", "Live Chennai Demand Map"), ("Model Performance", "Model Performance"),
                      ("Executive Overview", "Executive Overview")]:
        page.get_by_role("link", name=label).click()
        page.wait_for_timeout(800)
        assert page.locator("h1").first.inner_text() == h1


def test_energy_calculator(page):
    page.goto(BASE + "/vehicles", wait_until="networkidle")
    page.get_by_role("button", name="Predict energy").click()
    page.wait_for_selector("text=Battery after", timeout=10000)


def test_lab_run(page):
    page.goto(BASE + "/lab", wait_until="networkidle")
    page.get_by_role("button", name="B · Reactive heuristic").click()     # keep A and C only (faster)
    page.get_by_role("button", name="Run simulation").click()
    page.wait_for_selector("text=Live movement of simulated autos", timeout=180000)
    assert page.locator(".leaflet-container").count() >= 2
