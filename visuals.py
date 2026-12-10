"""Create three figures from the audited results tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def build_visuals(output: Path) -> None:
    hours = pd.read_csv(output / "hour_kpis.csv")
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.7), sharex=True)
    axes[0].bar(hours.pickup_hour, hours.trip_count, color="#327a71")
    axes[0].set(ylabel="Trips in sample", title="Taxi trips by pickup hour")
    axes[1].plot(hours.pickup_hour, hours.avg_trip_min, color="#245b89", marker="o", markersize=3)
    axes[1].set(xlabel="Pickup hour (local time)", ylabel="Mean trip minutes", xticks=range(0, 24, 2))
    save(fig, output / "hourly_trends.png")

    metrics = pd.read_csv(output / "metrics.csv").query("split == 'test'")
    fig, ax = plt.subplots(figsize=(8, 2.7))
    names = metrics.model.map({"route_median": "Historical route median", "ridge": "Ridge", "random_forest": "Random forest"})
    bars = ax.barh(names, metrics.mae_min, color=["#768694", "#327a71"][:len(metrics)])
    ax.bar_label(bars, fmt="%.2f min", padding=6)
    ax.invert_yaxis()
    ax.set(xlim=(0, metrics.mae_min.max()*1.25), xlabel="Mean absolute error in minutes (lower is better)",
           title="Model versus baseline on the held-out week")
    save(fig, output / "test_model_comparison.png")

    boroughs = pd.read_csv(output / "test_borough_errors.csv").sort_values("mae")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    labels = [f"{row.pickup_borough} (n={row.trips:,})" for row in boroughs.itertuples()]
    bars = ax.barh(labels, boroughs.mae, color="#416b95")
    ax.bar_label(bars, fmt="%.2f min", padding=6)
    ax.set(xlim=(0, boroughs.mae.max()*1.23), xlabel="Mean absolute error in minutes",
           title="Prediction error by pickup borough")
    save(fig, output / "borough_error.png")


def save(fig, target: Path) -> None:
    fig.tight_layout()
    fig.savefig(target, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
