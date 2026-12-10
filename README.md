# New York Taxi Trip Duration & Route Performance

**Question:** How accurately can a dispatcher estimate trip duration when pickup and destination are known, and where should the estimate be treated with extra caution?

## Results

![Route summary and held-out predictions](results/overview.png)

- Audited 6,433 observed taxi trips and retained 6,328 after location and duration checks.
- Among borough pairs with at least 40 observations, 61.29% of Queens-to-Brooklyn trips lasted 30 minutes or longer (62 trips).
- The random forest selected on validation had a 6.24-minute mean absolute error on 1,361 later trips. A route-median benchmark had a 6.53-minute error. The improvement was about 18 seconds per trip on average.
- The model had 5.68-minute error for Manhattan pickups (1,122 trips) and 10.23 minutes for Brooklyn pickups (72 trips). Test borough results exclude groups smaller than 20 trips.

## Additional visual analysis

- [Trip volumes and average duration by hour](results/hourly_trends.png)
- [Held-out model versus historical baseline](results/test_model_comparison.png)
- [Error by pickup borough, with sample counts](results/borough_error.png)

[Open the two-page project report (PDF)](NYC_Taxi_Analytics_Report.pdf)

## Reproduce

Python 3.10 or later:

```sh
python3 -m pip install -r requirements.txt
python3 run.py
```

The script downloads the [taxi trip CSV maintained in seaborn-data](https://github.com/mwaskom/seaborn-data/blob/master/taxis.csv) if no local copy exists. For an offline run, download that file separately into `data/taxis.csv`. The audited input fingerprint is in `results/data_audit.json`.

- `analysis.sql` has the SQLite route and hour summaries.
- `run.py` builds the audit, features, chronological split, baseline and models, evaluation files, and chart.
- `Taxi_Duration_Analytics.ipynb` walks through the workflow and reads the generated outputs.
- `results/` contains audit counts, validation/test scores, route and hour KPIs, and borough error breakdowns.

## Evaluation design

Use only pickup time and pickup/drop-off locations. Destination is assumed known at prediction time. The recorded drop-off timestamp defines the target and is excluded from the features. Actual distance, fare, and tips are also excluded. Select between a historical route median, Ridge and Random Forest using validation error. Refit the chosen approach through March 24 and measure performance on March 25–31, 2019.

## Decision and limits

Use the historical route median as the default until the modest model improvement is confirmed on a broader sample. Flag high-error pickup boroughs for review and report group sample sizes alongside error estimates. This historical sample covers about one month, so the results do not establish current or citywide accuracy.
