"""Reproduce the data audit, SQL summaries, and chronological model evaluation."""
from pathlib import Path
from urllib.request import urlretrieve
import hashlib
import json
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from visuals import build_visuals

ROOT = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv"
INPUT = ROOT / "data" / "taxis.csv"
OUT = ROOT / "results"
CATEGORY = ["pickup_borough", "dropoff_borough", "pickup_zone", "dropoff_zone"]
NUMERIC = ["pickup_hour", "weekend", "day_of_week"]
TARGET = "duration_min"


def clean(raw):
    cleaned = raw.drop_duplicates().copy()
    count_unique = len(cleaned)
    for col in ["pickup", "dropoff"]:
        cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")
    cleaned[TARGET] = (cleaned.dropoff - cleaned.pickup).dt.total_seconds().div(60)
    cleaned = cleaned.dropna(subset=["pickup", "dropoff", *CATEGORY])
    count_complete = len(cleaned)
    cleaned = cleaned.loc[cleaned[TARGET].between(1, 120)].copy()
    cleaned["pickup_hour"] = cleaned.pickup.dt.hour
    cleaned["day_of_week"] = cleaned.pickup.dt.dayofweek
    cleaned["weekend"] = cleaned.day_of_week.ge(5).astype(int)
    cleaned = cleaned.sort_values("pickup").reset_index(drop=True)
    audit = {"source_rows": len(raw), "duplicates_removed": len(raw)-count_unique,
             "missing_timestamp_or_location": count_unique-count_complete,
             "outside_1_to_120_minutes": count_complete-len(cleaned), "retained": len(cleaned)}
    assert sum(list(audit.values())[1:]) == audit["source_rows"]
    return cleaned, audit


def time_split(frame):
    # Boundaries fall on calendar days. All observations for a day stay together.
    dates = sorted(frame.pickup.dt.normalize().unique())
    validate_at, test_at = dates[int(.60*len(dates))], dates[int(.80*len(dates))]
    train = frame[frame.pickup.lt(validate_at)]
    valid = frame[frame.pickup.ge(validate_at) & frame.pickup.lt(test_at)]
    test = frame[frame.pickup.ge(test_at)]
    assert max(train.pickup) < min(valid.pickup) and max(valid.pickup) < min(test.pickup)
    return train, valid, test


def baseline(training, scoring):
    route = training.groupby(["pickup_borough", "dropoff_borough"])[TARGET].agg(["median", "size"])
    reliable = route.loc[route["size"].ge(10), "median"]
    lookup = scoring.set_index(["pickup_borough", "dropoff_borough"]).index
    return reliable.reindex(lookup).fillna(training[TARGET].median()).to_numpy()


def fitted(name, data):
    features = ColumnTransformer([
        ("location", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORY),
        ("time", StandardScaler(), NUMERIC),
    ])
    algorithm = Ridge(alpha=10) if name == "ridge" else RandomForestRegressor(
        n_estimators=120, max_depth=12, min_samples_leaf=8, random_state=42, n_jobs=-1
    )
    return make_pipeline(features, algorithm).fit(data[CATEGORY + NUMERIC], data[TARGET])


def score(actual, predicted):
    return {"mae_min": mean_absolute_error(actual, predicted),
            "rmse_min": float(np.sqrt(mean_squared_error(actual, predicted)))}


def main():
    INPUT.parent.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if not INPUT.exists():
        urlretrieve(SOURCE, INPUT)
    frame, audit = clean(pd.read_csv(INPUT))
    audit["source_sha256"] = hashlib.sha256(INPUT.read_bytes()).hexdigest()
    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n")

    with sqlite3.connect(":memory:") as db:
        frame.to_sql("trips", db, index=False)
        queries = (ROOT / "analysis.sql").read_text().strip().rstrip(";").split(";")
        for name, query in zip(["route_kpis", "hour_kpis"], queries, strict=True):
            pd.read_sql_query(query, db).to_csv(OUT / f"{name}.csv", index=False)

    train, validation, test = time_split(frame)
    names = ["route_median", "ridge", "random_forest"]
    validation_rows = []
    for name in names:
        predicted = baseline(train, validation) if name == "route_median" else fitted(name, train).predict(validation[CATEGORY + NUMERIC])
        validation_rows.append({"split": "validation", "model": name, **score(validation[TARGET], predicted)})
    winner = min(validation_rows, key=lambda row: row["mae_min"])["model"]
    refit = pd.concat([train, validation])
    baseline_test = baseline(refit, test)
    winner_test = baseline_test if winner == "route_median" else fitted(winner, refit).predict(test[CATEGORY + NUMERIC])
    test_rows = [{"split": "test", "model": name, **score(test[TARGET], predictions)}
                 for name, predictions in [("route_median", baseline_test), (winner, winner_test)]]
    pd.DataFrame(validation_rows + test_rows).drop_duplicates().to_csv(OUT / "metrics.csv", index=False)

    detail = test[["pickup_borough", "dropoff_borough", "pickup_hour", TARGET]].copy()
    detail["prediction_min"] = winner_test
    detail["absolute_error"] = (detail[TARGET] - detail.prediction_min).abs()
    detail["signed_error"] = detail.prediction_min - detail[TARGET]
    summary = detail.groupby("pickup_borough").agg(trips=(TARGET, "size"), mae=("absolute_error", "mean"),
                                                  bias=("signed_error", "mean")).reset_index()
    summary.query("trips >= 20").round(3).to_csv(OUT / "test_borough_errors.csv", index=False)
    detail.to_csv(OUT / "test_predictions.csv", index=False)
    sizes = {name: {"rows": len(part), "first": str(part.pickup.min()), "last": str(part.pickup.max())}
             for name, part in [("train", train), ("validation", validation), ("test", test)]}
    (OUT / "split.json").write_text(json.dumps({"winner": winner, "splits": sizes}, indent=2) + "\n")

    routes = pd.read_csv(OUT / "route_kpis.csv").head(7).iloc[::-1]
    labels = routes.pickup_borough + " → " + routes.dropoff_borough
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    axes[0].barh(labels, routes.pct_over_30_min, color="#26756e")
    axes[0].set(title="Routes with frequent 30+ minute trips", xlabel="Trips at least 30 minutes (%)")
    axes[1].scatter(detail[TARGET], detail.prediction_min, s=8, alpha=.25, color="#244f7c")
    limit = max(detail[TARGET].max(), detail.prediction_min.max())
    axes[1].plot([0, limit], [0, limit], color="#a55b41", linestyle="--", linewidth=1)
    axes[1].set(title="Held-out predictions", xlabel="Actual minutes", ylabel="Predicted minutes")
    fig.tight_layout()
    fig.savefig(OUT / "overview.png", dpi=150)
    plt.close(fig)
    build_visuals(OUT)


if __name__ == "__main__":
    main()
