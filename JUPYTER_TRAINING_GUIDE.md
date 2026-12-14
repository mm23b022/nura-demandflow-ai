# JUPYTER TRAINING GUIDE - train the NURA DemandFlow AI models yourself

This guide assumes you know basic Python but have not run a professional ML project before.
Follow the steps in order. Every command is written out in full. Copy and paste them.

> All data in this project is **SYNTHETIC DEMONSTRATION DATA**. It is not NURA's real data.

**Commands for your operating system**

- Lines marked **Windows** are for *PowerShell* (Start menu → type "PowerShell").
- Lines marked **macOS / Linux** are for *Terminal*.
- Everything else is the same on all systems.

---

## STEP 1 - Software you need

| Software | Version | Why | Get it |
|---|---|---|---|
| Python | **3.12 or 3.13** (tested on 3.13) | runs everything | https://www.python.org/downloads/ - on Windows tick **"Add python.exe to PATH"** during install |
| JupyterLab | installed in Step 2 | runs the notebooks | (comes from `requirements.txt`) |
| VS Code (recommended) | latest | editor; can also open notebooks | https://code.visualstudio.com/ + the *Python* and *Jupyter* extensions |
| Node.js | **20 or newer** (tested on 22) | only for the dashboard | https://nodejs.org/ (LTS) |
| Git | any | only if you want version control | https://git-scm.com/ |

**Computer:** 8 GB RAM is enough (16 GB is more comfortable), about 3 GB of free disk space (the Python packages
are the biggest part), any modern 2-core CPU. No GPU is needed - these models train on a CPU in a few minutes.
Internet is needed to install packages, and (optionally) for real road routes from OSRM and for map tiles.

Check that Python works:

```bash
python --version        # Windows (or:  py --version)
python3 --version       # macOS / Linux
```

You should see `Python 3.12.x` or `Python 3.13.x`.

---

## STEP 2 - Set up a virtual environment

A *virtual environment* is a private folder of Python packages just for this project, so it cannot break other
projects on your computer.

**1. Open a terminal in the project folder** (the folder that contains `README.md`):

```bash
cd path/to/nura-demandflow-ai
```

**2. Create the environment** (one time only):

```bash
python -m venv .venv          # Windows
python3 -m venv .venv         # macOS / Linux
```

**3. Activate it** (every time you open a new terminal):

```powershell
.venv\Scripts\Activate.ps1    # Windows PowerShell
```

If Windows says *"running scripts is disabled"*, run this once and then try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

```bash
source .venv/bin/activate     # macOS / Linux
```

When it works, your prompt starts with `(.venv)`.

**4. Install the packages** (one time; takes 3-10 minutes):

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**5. Register the environment as a Jupyter kernel** (one time), so notebooks use these packages:

```bash
python -m ipykernel install --user --name nura --display-name "Python 3 (nura)"
```

**6. Start JupyterLab:**

```bash
jupyter lab
```

Your browser opens. In the left panel, open the `notebooks` folder. When a notebook asks for a kernel, choose
**"Python 3 (nura)"**. To stop JupyterLab later, press `Ctrl + C` in the terminal.

---

## STEP 3 - Prepare the dataset

The project already ships with the generated data in `data/synthetic/`. You only need this step if the folder is
empty or you want new data.

**Generate (or regenerate) all data** - about 1-2 minutes:

```bash
python generate_synthetic_data.py
```

Options:

```bash
python generate_synthetic_data.py --days 30 --fleet 150 --seed 7   # different size / random seed
python generate_synthetic_data.py --no-osrm                        # work offline (distances become labelled estimates)
```

**Where the files go:** `data/synthetic/` - 16 CSV files plus `zones.geojson`, `dataset_manifest.json`,
`_SYNTHETIC_DATA_NOTICE.txt` and the folder `hidden_ground_truth/`.

**Check that it worked.** The script prints a table of files and row counts at the end. You should see roughly:

```
bookings.csv          ~61,500 rows
vehicles.csv              200 rows
drivers.csv               200 rows
zones.csv                  18 rows
trip_energy_log.csv   ~85,000 rows
vehicle_locations.csv ~250,000 rows
```

You can also run the data tests:

```bash
python -m pytest tests/test_data_validation.py
```

All tests should pass. The same seed always produces exactly the same data (this is tested too).

**Important:** if you regenerate the data, retrain the models (Step 5) so they match the new data.

---

## STEP 4 - Notebook order

Run the notebooks **in this order**. In each one, use **Run → Run All Cells** (or `Shift + Enter` cell by cell to
follow along).

| # | Notebook | What it does | Time |
|---|---|---|---|
| 1 | `01_data_exploration.ipynb` | Looks at the data: demand by hour, zone, weekday; battery; energy | < 1 min |
| 2 | `02_demand_forecasting.ipynb` | **Trains Model 1** and saves `models/demand_forecaster.joblib` | 1-3 min |
| 3 | `03_energy_prediction.ipynb` | **Trains Model 3** and saves `models/energy_model.joblib` | 1 min |
| 4 | `04_supply_demand_analysis.ipynb` | Effective supply and shortage/surplus per zone | < 1 min |
| 5 | `05_repositioning_optimisation.ipynb` | Builds and solves the OR-Tools optimiser | < 1 min |
| 6 | `06_simulation_and_evaluation.ipynb` | Compares strategies A, B, C in simulation | 1-2 min |

Notebooks 4, 5 and 6 load the models saved by 2 and 3, so run 2 and 3 first.

You can also run all six automatically from the terminal:

```bash
python scripts/run_notebooks.py
```

---

## STEP 5 - Training each model

### Model 1 - Demand forecasting (`02_demand_forecasting.ipynb`)

**What goes in:** the booking requests in `bookings.csv`, counted per zone per 15 minutes (on-demand requests only;
scheduled bookings are known in advance). Plus weather (`weather_conditions.csv`) and events
(`special_events.csv`).

**What comes out:** for each of the 18 zones, the expected number of requests in the next 15, 30 and 60 minutes,
plus a P10-P90 range.

**Why these algorithms:**
- *Historical average* is the baseline - "expect the usual". If a model cannot beat this, it is useless.
- *Linear Regression* is simple and explainable.
- *Random Forest*, *XGBoost* and *LightGBM* are tree models that handle curves and interactions (for example: rain
  matters more in the evening). XGBoost and LightGBM use a **Poisson** objective, which is designed for counts.
- No deep learning: with ~60,000 rows of tabular data, tree models are faster, easier to explain and usually as
  accurate.

**The important code sections:**

| Section | What it does |
|---|---|
| 1. Load data | `load_world()` reads all CSVs; `counts` is the table of requests per 15 min x zone |
| 2. Features | `build_training_table()` creates lag features. A manual pandas check proves they only use the past |
| 3. Split | days 8-28 train, 29-35 validation, 36-42 test - by date, never random |
| 4. Metrics | MAE, RMSE, WAPE explained with a tiny example |
| 5. Train | a loop trains 5 models x 3 horizons on the **train** days and scores them on **validation** |
| 6. Select + test | best validation WAPE wins; it is retrained on train + validation and scored **once** on test |
| 7-8. Charts | actual vs predicted, errors, feature importance |
| 9. Uncertainty | quantile models for P10 / P90 |
| 10. Save | `save_demand(artifact)` writes `models/demand_forecaster.joblib` |

**What output to expect** (numbers on the synthetic data, seed 42):

```
h=60 min  Historical average   WAPE ~46.8%
h=60 min  XGBoost              WAPE ~43.5%
...
Saved models/demand_forecaster.joblib
```

**How to read the metrics:**
- **MAE 1.46 at 60 min** = on average the forecast is about 1.5 requests away from the real number for one zone in
  one hour.
- **WAPE 44%** = total error is 44% of total requests. This sounds high, but each zone only gets a few requests per
  hour, so a lot of it is pure chance. The notebook shows the **noise floor**: even a perfect model would have about
  40% WAPE here. What matters is that the model is clearly better than the baseline and moves toward that floor.
- **Bias** near 0% = the model does not systematically predict too high or too low.
- If validation and test scores are very different, the model may be overfitting, or the test period may be unusual.

### Model 3 - Energy consumption (`03_energy_prediction.ipynb`)

**What goes in:** `trip_energy_log.csv` - one row per driving leg with distance, speed, traffic, passengers,
battery state and the energy actually used.

**What comes out:** kWh for a planned movement → % of battery used → battery left → safe or not safe against the
15% reserve (with a 15% safety margin).

**Why these algorithms:** the physics formula is the baseline; Linear Regression struggles because energy is a
*product* (distance × per-km factors); Random Forest and XGBoost learn products, interactions, and - through the
`vehicle_hist_wh_per_km` feature - each vehicle's own efficiency.

**Important code sections:** feature preparation (with a leakage check showing the vehicle-history feature only
uses earlier legs), time split, training 4 models, test evaluation, a worked example ("can NV007 move 6 km at 45%
battery?"), and saving with `save_energy(artifact)`.

**Expected output:** XGBoost or Random Forest wins with an MAE around 0.012 kWh (about 5% WAPE), better than the
physics formula (about 6%).

---

## STEP 6 - Where the models are saved and how the backend loads them

| File | Written by | Contains |
|---|---|---|
| `models/demand_forecaster.joblib` | notebook 02 / `scripts/train_models.py` | 3 models (15/30/60 min), 6 quantile models, feature list, historical profile, metrics, timestamp |
| `models/demand_forecaster_metadata.json` | same | readable summary of the above |
| `models/demand_model_comparison.csv` | same | validation + test scores of every model |
| `models/energy_model.joblib` | notebook 03 / script | model, feature list, per-vehicle efficiency profile, metrics |
| `models/energy_model_metadata.json`, `energy_model_comparison.csv` | same | summaries |

The backend loads them in `server/services/state.py`:

```python
DemandForecaster.load(MODELS_DIR / "demand_forecaster.joblib", world=...)
EnergyPredictor.load(MODELS_DIR / "energy_model.joblib")
```

These are the same calls the notebooks use in their "load it like the backend does" check, so if the notebook check
works, the backend will work.

**If the files are missing**, the app still runs in **DEMO MODE**: a historical-average forecaster and the physics
energy formula. The dashboard shows a blue "DEMO MODE" badge so you always know which models are in use.

---

## STEP 7 - Connect your trained models to the application

1. Train in Jupyter (notebooks 02 and 03). This overwrites the files in `models/`.
2. Start (or keep running) the backend:

   ```bash
   uvicorn server.main:app --reload --port 8000
   ```

3. Load the new files, without restarting, in one of two ways:
   - Dashboard → **Settings & Data** → **Reload models from models/**, or
   - macOS / Linux: `curl -X POST http://localhost:8000/api/models/reload`
   - Windows PowerShell: `Invoke-RestMethod -Method Post http://localhost:8000/api/models/reload`

   (Restarting the backend also loads them.)

4. Check **Model Performance** in the dashboard: the "Trained" time should match your training run.

How the backend uses them:
- **Forecasts:** every API call that needs demand (`/api/forecast`, `/api/map`, `/api/supply-demand`, the optimiser)
  builds features for the current simulated time with the same `compute_features()` function used in training, then
  calls your model.
- **Energy:** `/api/energy/predict`, the vehicle page, and every repositioning candidate call
  `EnergyPredictor.assess()`, which uses your model to compute kWh, % used, battery left and safe / not safe.

---

## STEP 8 - Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'xgboost'` (or any package) | The virtual environment is not active, or the notebook uses the wrong kernel. Activate `.venv` (Step 2.3) and run `pip install -r requirements.txt`. In Jupyter choose **Kernel → Change Kernel → Python 3 (nura)**. |
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root folder. Notebooks fix this automatically in their first cell - make sure you ran that cell. |
| `FileNotFoundError ... bookings.csv` / "Missing files" | Generate the data: `python generate_synthetic_data.py`. |
| Wrong paths / "cannot find data/synthetic" | Open notebooks from the project's `notebooks/` folder. The setup cell walks up to the folder that contains `src/`. If you moved files, set `NURA_DATA_DIR` in a `.env` file (see `.env.example`). |
| Jupyter kernel dies / "Kernel restarting" | Usually memory. Close other notebooks (**Kernel → Shut Down All Kernels**), then rerun. If it keeps happening, see "Memory problems". |
| Kernel "Python 3 (nura)" not listed | Run `python -m ipykernel install --user --name nura --display-name "Python 3 (nura)"` with the environment active, then restart JupyterLab. |
| Model-loading error (`... is not a NURA demand forecaster artifact`, or unpickling errors) | The file was saved with a different package version or is from another project. Retrain with notebooks 02/03 in this environment. Do not mix versions of scikit-learn/XGBoost/LightGBM between training and serving. |
| XGBoost / LightGBM install fails on **macOS** | Install OpenMP: `brew install libomp`, then `pip install -r requirements.txt` again. |
| LightGBM install fails on **Windows** | Make sure you use 64-bit Python 3.12/3.13 from python.org; upgrade pip (`python -m pip install --upgrade pip`). If it still fails, install the "Microsoft Visual C++ Redistributable (x64)". |
| OR-Tools install fails | Use 64-bit Python 3.12 or 3.13. 32-bit Python is not supported. |
| Memory problems | Close other programs; train fewer trees (edit `n_estimators` in `src/forecasting/training.py`); or generate a smaller dataset: `python generate_synthetic_data.py --days 30 --fleet 150`. |
| Version conflicts (`pip` complains) | Start fresh: delete the `.venv` folder, create it again (Step 2), and install only `requirements.txt` into it. |
| Routes show "ESTIMATE" in orange | The OSRM server was not reachable. The app falls back to clearly labelled estimates. Check your internet, or self-host OSRM and set `OSRM_URL` in `.env`. |
| Map tiles do not load | The dashboard uses OpenStreetMap tiles; check your internet. For heavy use, set your own tile server with `VITE_TILE_URL` in `web/.env`. |

---

## STEP 9 - Retraining after changes

Whenever you change the data or the feature code:

```bash
# 1. activate the environment
.venv\Scripts\Activate.ps1          # Windows
source .venv/bin/activate           # macOS / Linux

# 2. regenerate the data (optional: new seed / size)
python generate_synthetic_data.py --seed 42

# 3. retrain - either run notebooks 02 and 03 in JupyterLab, or:
python scripts/train_models.py

# 4. (optional) re-run every notebook and the strategy experiments
python scripts/run_notebooks.py
python scripts/run_experiments.py   # ~10-15 min, rewrites EXPERIMENT_RESULTS.md

# 5. check everything still works
python -m pytest -m "not slow"

# 6. load the new models into the running app (or press the button on Settings & Data)
curl -X POST http://localhost:8000/api/models/reload                        # macOS / Linux
Invoke-RestMethod -Method Post http://localhost:8000/api/models/reload      # Windows PowerShell
```

To deploy the updated models, copy the `models/` folder (and `data/synthetic/` if you regenerated it) to the server
and press **Reload models**, or restart the backend.
