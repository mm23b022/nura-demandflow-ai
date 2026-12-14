"""Write EXPERIMENT_RESULTS.md, summary CSV and charts from simulation results (no hand-typed numbers)."""
from __future__ import annotations

import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DATA_LABEL, FIGURES_DIR, PROJECT_ROOT, REPORTS_DIR, get_config  # noqa: E402
from src.simulation.experiments import METRIC_INFO, default_scenarios, overall_table, summarise  # noqa: E402

COLORS = {"A_no_repositioning": "#8A9099", "B_reactive_heuristic": "#D9A441", "C_demandflow_ai": "#10B981",
          "C0_optimiser_no_forecast": "#5B8DEF", "CH_optimiser_hist_avg_forecast": "#9B7BD9"}
SHORT = {"A_no_repositioning": "A: none", "B_reactive_heuristic": "B: reactive", "C_demandflow_ai": "C: DemandFlow AI",
         "C0_optimiser_no_forecast": "C0: no forecast", "CH_optimiser_hist_avg_forecast": "CH: hist-avg forecast"}


def _bar_chart(res, metric, path):
    order = [s for s in COLORS if s in res.strategy.unique()]
    scen = list(dict.fromkeys(res.scenario))
    g = res.groupby(["scenario", "strategy"])[metric]
    mean, sd = g.mean(), g.std().fillna(0)
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=130)
    w = 0.8 / len(order)
    for i, s in enumerate(order):
        x = np.arange(len(scen)) + i * w - 0.4 + w / 2
        ax.bar(x, [mean.get((sc, s), np.nan) for sc in scen], w * 0.92, yerr=[sd.get((sc, s), 0) for sc in scen],
               color=COLORS[s], label=SHORT[s], capsize=2, error_kw={"elinewidth": 0.8, "alpha": 0.6})
    ax.set_xticks(np.arange(len(scen)))
    ax.set_xticklabels([sc.replace("_", " ") for sc in scen])
    ax.set_title(f"{METRIC_INFO[metric][0]}  ({METRIC_INFO[metric][1]} is better)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=len(order), fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.1))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _pct(a, b):
    return (b - a) / a * 100 if a else float("nan")


def write_report(res: pd.DataFrame, world, forecaster, energy, runtime_s: float = 0.0):
    REPORTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summ = summarise(res)
    summ.to_csv(REPORTS_DIR / "experiment_summary.csv")
    figs = []
    for m in ["unserved", "completion_rate_pct", "avg_wait_min", "empty_km", "fleet_utilisation_pct",
              "driver_earnings_per_hour_inr", "reposition_energy_kwh", "unnecessary_moves"]:
        p = FIGURES_DIR / f"strategy_{m}.png"
        _bar_chart(res, m, p)
        figs.append(p)
    ov = overall_table(res)
    order = [c for c in COLORS if c in ov.columns]
    ov = ov[["metric", "better"] + order]
    ov.to_csv(REPORTS_DIR / "experiment_overall.csv")
    A, B, C = "A_no_repositioning", "B_reactive_heuristic", "C_demandflow_ai"
    o = res.groupby("strategy")[list(METRIC_INFO)].mean()
    per = res.pivot_table(index=["scenario", "seed"], columns="strategy", values="unserved")
    c_beats_a = int((per[C] < per[A]).sum()) if C in per and A in per else 0
    c_beats_b = int((per[C] < per[B]).sum()) if C in per and B in per else 0
    n_pairs = len(per)
    scs = default_scenarios(world)
    cfg = get_config()

    lines = [
        "# EXPERIMENT RESULTS - NURA DemandFlow AI",
        "",
        f"> **{DATA_LABEL}.** Every number below was produced by `python scripts/run_experiments.py` on "
        f"{datetime.now():%Y-%m-%d %H:%M}. Re-running the script regenerates this file. Nothing here is a claim about "
        "NURA's real fleet.",
        "",
        "## Set-up",
        "",
        f"- Fleet: {world.vehicles.shape[0]} synthetic e-autos (150 in the *small fleet* scenario), real Chennai zone "
        f"centres, road distances from {world.ctx.matrix_source}.",
        "- Each run simulates one test-period day (05:00-24:00), minute by minute. Test days were never used to train the models.",
        f"- Seeds: {sorted(res.seed.unique().tolist())}. For each seed a fresh demand day is drawn from the generator's expected "
        "demand, and **all strategies see the identical request stream, fleet, shifts, traffic and random draws** "
        "(driver rejections, cancellations, recommendation acceptance).",
        f"- Driver acceptance probability for recommendations: {cfg.dispatch.driver_accept_reposition_prob:.0%}. "
        f"Battery reserve: {cfg.battery.min_reserve_pct:.0f}%.",
        f"- Demand forecaster used by C: {forecaster.source.replace(str(PROJECT_ROOT) + '/', '')} ({', '.join(f'{k} min: {v}' for k, v in forecaster.a['model_names'].items())}).",
        f"- Energy model used by C: {energy.source.replace(str(PROJECT_ROOT) + '/', '')} ({energy.a.get('model_name')}).",
        f"- Total runtime: {runtime_s / 60:.1f} min.",
        "",
        "Strategies:",
        "",
        "| Code | Strategy |",
        "|---|---|",
        "| A | No repositioning - drivers wait where the last trip ended (status quo) |",
        "| B | Reactive heuristic - send idle drivers to zones with the biggest *current* shortage (last 15 min), greedy, SOC >= 30 % rule |",
        "| C | **NURA DemandFlow AI** - ML forecast (60 min) + effective supply + EV-aware OR-Tools optimiser |",
        "| C0 | Ablation: C's optimiser but the forecast is replaced by 'next hour = last 15 min x 4' |",
        "| CH | Ablation: C's optimiser with the historical-average forecaster instead of the trained ML model |",
        "",
        "Scenarios:",
        "",
        "| Key | Description | Date |",
        "|---|---|---|",
    ]
    for k, sc in scs.items():
        if k in res.scenario.unique():
            lines.append(f"| {k} | {sc.label} | {(world.start + pd.Timedelta(days=sc.day)).date()} |")
    lines += ["", "## Overall averages (all scenarios and seeds)", "", "| Metric | Better | " +
              " | ".join(SHORT.get(s, s) for s in ov.columns[2:]) + " |",
              "|---|---|" + "---|" * (len(ov.columns) - 2)]
    for m, row in ov.iterrows():
        lines.append(f"| {row.metric} | {row.better} | " + " | ".join(f"{row[s]:,.2f}" for s in ov.columns[2:]) + " |")

    lines += ["", "## Key findings (computed)", ""]
    if A in o.index and C in o.index:
        lines.append(f"- **Unserved requests:** C {o.loc[C, 'unserved']:.1f} vs A {o.loc[A, 'unserved']:.1f} per day "
                     f"({_pct(o.loc[A, 'unserved'], o.loc[C, 'unserved']):+.1f}%). C had fewer unserved requests than A in "
                     f"{c_beats_a} of {n_pairs} scenario-seed pairs.")
        lines.append(f"- **Completed bookings:** C {o.loc[C, 'completion_rate_pct']:.1f}% vs A {o.loc[A, 'completion_rate_pct']:.1f}% "
                     f"({o.loc[C, 'completion_rate_pct'] - o.loc[A, 'completion_rate_pct']:+.1f} percentage points).")
        lines.append(f"- **Cost of moving:** C drove {o.loc[C, 'reposition_km']:.0f} repositioning km per day "
                     f"({o.loc[C, 'reposition_energy_kwh']:.1f} kWh); empty km rose {_pct(o.loc[A, 'empty_km'], o.loc[C, 'empty_km']):+.1f}% vs A.")
        lines.append(f"- **Driver earnings per hour:** C INR {o.loc[C, 'driver_earnings_per_hour_inr']:.1f} vs A INR "
                     f"{o.loc[A, 'driver_earnings_per_hour_inr']:.1f} ({_pct(o.loc[A, 'driver_earnings_per_hour_inr'], o.loc[C, 'driver_earnings_per_hour_inr']):+.1f}%).")
    if B in o.index and C in o.index:
        lines.append(f"- **C vs B:** unserved {o.loc[C, 'unserved']:.1f} vs {o.loc[B, 'unserved']:.1f} "
                     f"(C better in {c_beats_b} of {n_pairs} pairs), repositioning km {o.loc[C, 'reposition_km']:.0f} vs "
                     f"{o.loc[B, 'reposition_km']:.0f}, unnecessary moves {o.loc[C, 'unnecessary_moves']:.1f} vs {o.loc[B, 'unnecessary_moves']:.1f}.")
    for s in ("C0_optimiser_no_forecast", "CH_optimiser_hist_avg_forecast"):
        if s in o.index and C in o.index:
            lines.append(f"- **Ablation {SHORT[s]}:** unserved {o.loc[s, 'unserved']:.1f} vs C {o.loc[C, 'unserved']:.1f}; "
                         f"repositioning km {o.loc[s, 'reposition_km']:.0f} vs {o.loc[C, 'reposition_km']:.0f}.")
    lines.append(f"- **Battery reserve violations:** " + ", ".join(
        f"{SHORT[s]} {o.loc[s, 'battery_reserve_violations']:.2f}" for s in o.index if s in SHORT) +
        " per day (violations happen when real consumption is higher than the estimate used when the trip was assigned).")

    lines += ["", "## Per-scenario results (mean ± sd over seeds)", ""]
    key_metrics = ["unserved", "completion_rate_pct", "avg_wait_min", "empty_km", "reposition_km",
                   "driver_earnings_per_hour_inr", "unnecessary_moves"]
    for sc in dict.fromkeys(res.scenario):
        lines += [f"### {sc.replace('_', ' ').title()}", "", "| Strategy | " + " | ".join(key_metrics) + " |",
                  "|---|" + "---|" * len(key_metrics)]
        sub = res[res.scenario == sc]
        for s in [x for x in COLORS if x in sub.strategy.unique()]:
            ss = sub[sub.strategy == s]
            cells = [f"{ss[m].mean():,.1f} ± {ss[m].std():.1f}" if len(ss) > 1 else f"{ss[m].mean():,.1f}" for m in key_metrics]
            lines.append(f"| {SHORT[s]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Charts", ""] + [f"![{p.stem}](reports/figures/{p.name})" for p in figs]
    lines += ["", "## Trade-offs and limitations", "",
              "- Repositioning is not free: every recommended move adds empty kilometres and energy. The optimiser's "
              "weights (Settings page / `OptimisationConfig`) decide how many km one extra served booking is worth "
              f"(currently {cfg.optimisation.w_unserved:.0f} 'km-equivalents').",
              "- 'Unnecessary moves' counts autos that got no booking within 20 minutes of arriving. Some of these are still "
              "useful (the auto is in place for the next half hour), so this is a strict measure.",
              "- The world is synthetic. The size of the improvement depends on how unbalanced the synthetic demand is, the "
              "pickup radius, and driver acceptance. Real gains must be measured with NURA's own data, ideally with an A/B "
              "test (some drivers get recommendations, others do not).",
              "- Positions of moving autos are interpolated between zone points for the simulation; real road routes are only "
              "fetched (from OSRM) for the recommendations shown to drivers.",
              "- Forecast accuracy is limited by randomness: with ~1 request per zone per 15 minutes, most of the error is "
              "irreducible noise (see notebook 02, 'noise floor').",
              ""]
    (PROJECT_ROOT / "EXPERIMENT_RESULTS.md").write_text("\n".join(lines))
    (REPORTS_DIR / "experiment_overall.json").write_text(json.dumps(
        {"generated_at": datetime.now().isoformat(timespec="seconds"), "overall": o.round(3).to_dict(orient="index")},
        indent=2))
    return lines
