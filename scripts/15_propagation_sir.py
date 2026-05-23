"""Propagation growth modeling: logistic fit on aggregate daily rumor spread,
and per-rumor exponential growth rate / doubling-time on the top-20 rumors.

Runs entirely from already-written outputs/ files, no GPU needed.
Outputs:
  - outputs/tables/propagation_sir.json      (logistic params + per-rumor rates)
  - outputs/figures/propagation_sir_fit.png  (aggregate fit visualization)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from src.paths import FIGURES, TABLES
from src.utils import get_logger

log = get_logger("propagation_sir")


def logistic(t, K, r, t0):
    """Cumulative logistic growth: K / (1 + exp(-r (t - t0)))."""
    return K / (1.0 + np.exp(-r * (t - t0)))


def aggregate_fit():
    """Fit a logistic curve to the daily rumor-volume time series."""
    df = pd.read_csv(TABLES / "cross_signals.csv", parse_dates=["date"])
    df = df.dropna(subset=["n_rumors", "spread"]).sort_values("date").reset_index(drop=True)
    if df.empty:
        log.warning("no rumor rows in cross_signals.csv; skipping aggregate fit")
        return None

    df["t"] = (df["date"] - df["date"].min()).dt.days.astype(float)
    df["cum_spread"] = df["spread"].cumsum()

    t = df["t"].to_numpy()
    y = df["cum_spread"].to_numpy()
    K0 = float(y.max()) * 1.05
    r0 = 0.3
    t0_0 = float(t[np.argmax(np.gradient(y))])
    try:
        popt, _ = curve_fit(logistic, t, y, p0=[K0, r0, t0_0], maxfev=20000)
        K, r, t0 = [float(x) for x in popt]
    except Exception as e:
        log.warning(f"logistic fit failed: {e}")
        return None

    yhat = logistic(t, K, r, t0)
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    doubling_days = float(np.log(2) / r) if r > 0 else float("nan")
    peak_date = df["date"].min() + pd.Timedelta(days=t0)

    return {
        "carrying_capacity_K": K,
        "intrinsic_growth_rate_r_per_day": r,
        "inflection_day_offset": t0,
        "inflection_date": str(peak_date.date()),
        "doubling_time_days": doubling_days,
        "r2": r2,
        "_curve": (t, y, yhat),
        "_start": df["date"].min(),
    }


def per_rumor_rates():
    """Compute exponential growth rate and doubling time per top-20 rumor
    from the already-aggregated propagation CSV.

    r (per day) = ln(n_total) / (duration_hours / 24)
    """
    df = pd.read_csv(TABLES / "rumor_top20_propagation.csv")
    df = df[df["duration_hours"] > 0].copy()
    df["growth_rate_per_day"] = np.log(df["n_total"].clip(lower=1)) / (df["duration_hours"] / 24.0)
    df["doubling_time_days"] = np.log(2) / df["growth_rate_per_day"]
    return df[[
        "rumor_code", "rumor_text", "n_total", "duration_hours",
        "growth_rate_per_day", "doubling_time_days",
    ]].sort_values("growth_rate_per_day", ascending=False)


def plot_fit(fit: dict, path: Path):
    t, y, yhat = fit["_curve"]
    start = fit["_start"]
    dates = [start + pd.Timedelta(days=int(x)) for x in t]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(dates, y, "o-", color="#444", label="observed cumulative spread", markersize=3)
    ax.plot(dates, yhat, "-", color="crimson",
            label=f"logistic fit (r={fit['intrinsic_growth_rate_r_per_day']:.3f}/day, "
                  f"doubling={fit['doubling_time_days']:.1f}d, R²={fit['r2']:.3f})")
    ax.axvline(pd.to_datetime(fit["inflection_date"]), color="steelblue",
               linestyle="--", alpha=0.6, label=f"inflection {fit['inflection_date']}")
    ax.set_xlabel("date")
    ax.set_ylabel("cumulative propagation events")
    ax.set_title("Aggregate rumor-spread logistic fit (SI-type growth)")
    ax.legend()
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    fit = aggregate_fit()
    per = per_rumor_rates()

    if fit is not None:
        plot_fit(fit, FIGURES / "propagation_sir_fit.png")
        log.info(f"logistic fit: r={fit['intrinsic_growth_rate_r_per_day']:.3f}/day, "
                 f"doubling={fit['doubling_time_days']:.1f}d, R²={fit['r2']:.3f}, "
                 f"inflection={fit['inflection_date']}")

    per.to_csv(TABLES / "propagation_per_rumor_rates.csv", index=False, encoding="utf-8-sig")

    out = {
        "aggregate": None if fit is None else {
            k: v for k, v in fit.items() if not k.startswith("_")
        },
        "per_rumor_top10_by_growth_rate": per.head(10).to_dict(orient="records"),
        "median_growth_rate_per_day": float(per["growth_rate_per_day"].median()),
        "median_doubling_time_days": float(per["doubling_time_days"].median()),
    }
    with open(TABLES / "propagation_sir.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log.info(f"wrote {TABLES / 'propagation_sir.json'}")


if __name__ == "__main__":
    main()
