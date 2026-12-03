"""
Carbon Clock
============
Forecasts the cleanest hours on the PJM grid (the grid serving New Jersey) so EV drivers
and households know when to run flexible loads such as EV charging and dishwashers.

Data: EIA Hourly Electric Grid Monitor -> Download Data ->
      Balancing Authority/Regional Files -> PJM  (PJM.xlsx)
The script uses pjm_carbon.csv if it exists. Otherwise it builds that file from PJM.xlsx.

Setup:
    pip install pandas numpy matplotlib scikit-learn openpyxl

Run:
    python carbon_clock.py                    # saves charts to ./carbon_clock_output
    python carbon_clock.py --show             # also opens each chart in a window
    python carbon_clock.py --data path/to/pjm_carbon.csv --test-start 2026-08-01
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

np.seterr(divide="ignore", over="ignore", invalid="ignore")  # silence NumPy matmul false alarms on Apple-chip Macs

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

TARGET = "carbon intensity"
FEATURES = ["hour", "dayofweek", "isweekend", "month", "carbon intensity yesterday"]
LBS_TO_GRAMS = 453.6
EV_POWER_KW = 7.2        # typical Level 2 home charger (U.S. DOT: 7-19 kW)
RUN_HOURS = 2            # 2 hours of charging adds ~50 miles of range
CHARGES_PER_YEAR = 250   # 5 charges/week * 50 weeks
STRATEGIES = ["Charge immediately (6:00PM)", "Fixed rule (avg pattern)",
              "Carbon Clock forecast", "Ideal results"]


# ---------------------------------------------------------------- helpers
def hour_label(ts):
    """'6 PM' style label that works on Windows, macOS and Linux."""
    return ts.strftime("%I %p").lstrip("0")


def save_fig(fig, name, out_dir, show):
    import matplotlib.pyplot as plt
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"  [chart saved] {path}")
    if show:
        plt.show()
    plt.close(fig)


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def best_start(values, run_hours):
    """Index of the start hour whose run_hours-long block has the lowest total."""
    values = np.asarray(values)
    totals = [values[i:i + run_hours].sum() for i in range(len(values) - run_hours + 1)]
    return int(np.argmin(totals))


# ---------------------------------------------------------------- 1. data
def load_data(csv_path, xlsx_path):
    section("1. Loading, preparing and checking the data")

    if not os.path.exists(csv_path):
        if os.path.exists(xlsx_path):
            print(f"Building {csv_path} from {xlsx_path} (this can take a minute)...")
            raw = pd.read_excel(xlsx_path, sheet_name="Published Hourly Data")
            raw[["UTC time", "CO2 Emissions Intensity for Consumed Electricity"]].to_csv(csv_path, index=False)
            print(f"Saved {csv_path}")
        else:
            sys.exit(f"Neither {csv_path} nor {xlsx_path} was found. Download PJM.xlsx from the EIA "
                     "Hourly Electric Grid Monitor, or pass --data with the path to pjm_carbon.csv.")

    df = pd.read_csv(csv_path)
    df.columns = ["time", TARGET]
    df[TARGET] = df[TARGET] * LBS_TO_GRAMS  # lbs CO2/kWh -> g CO2/kWh
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").sort_index()
    df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")

    first, last = df[TARGET].first_valid_index(), df[TARGET].last_valid_index()
    print("First hour with CO2 data:", first)
    print("Last hour with CO2 data: ", last)
    print("Duplicate hours:", int(df.index.duplicated().sum()))

    df = df[df.index >= first]
    print("Missing hours after CO2 data begins:", int(df[TARGET].isna().sum()))
    print(df[TARGET].describe().round(1).to_string())
    return df


# ---------------------------------------------------------------- 2. patterns
def plot_patterns(df, out_dir, show):
    import matplotlib.pyplot as plt
    section("2. Which times of day are cleanest?")

    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["isweekend"] = (df["dayofweek"] >= 5).astype(int)

    by_hour = df.groupby(["hour", "isweekend"])[TARGET].mean().unstack()
    by_hour.columns = ["Weekday", "Weekend"]

    fig, ax = plt.subplots()
    by_hour.plot(ax=ax, title="Average PJM carbon intensity by hour (Eastern Time)")
    ax.set_ylabel("g CO₂ per kWh")
    ax.set_xlabel("Hour of day")
    save_fig(fig, "01_avg_by_hour.png", out_dir, show)

    print("Cleanest weekday hour:", by_hour["Weekday"].idxmin(),
          "| Dirtiest weekday hour:", by_hour["Weekday"].idxmax())


# ---------------------------------------------------------------- 3. model
def train_models(df, test_start, out_dir, show):
    import matplotlib.pyplot as plt
    section("3. Predicting each hour's carbon intensity")

    df["month"] = df.index.month
    df["carbon intensity yesterday"] = df[TARGET].shift(freq=pd.Timedelta(hours=24))
    model_df = df.dropna()
    print("Rows for modeling:", len(model_df))

    train = model_df[model_df.index < test_start]
    test = model_df[model_df.index >= test_start].copy()
    if len(train) == 0 or len(test) == 0:
        sys.exit(f"--test-start {test_start} leaves an empty train or test set. Pick a date inside the data.")
    print(f"Train: {len(train)} hours | Test: {len(test)} hours (test starts {test_start})")

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    baseline_mae = mean_absolute_error(y_test, test["carbon intensity yesterday"])

    lin = LinearRegression().fit(X_train, y_train)
    lin_mae = mean_absolute_error(y_test, lin.predict(X_test))

    print("Training random forest (may take a minute)...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, y_train)
    rf_mae = mean_absolute_error(y_test, rf.predict(X_test))

    results = pd.DataFrame({"Model": ["Baseline (same as yesterday)", "Linear regression", "Random forest"],
                            "MAE (g CO2/kWh)": [baseline_mae, lin_mae, rf_mae]}).round(1)
    print(results.to_string(index=False))

    # Use whichever trained model did best
    best_name, best_model = ("Linear Regression", lin) if lin_mae <= rf_mae else ("Random Forest", rf)
    print(f"Best model: {best_name}")
    test["predicted"] = best_model.predict(X_test)

    week = test.iloc[:168]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(week.index, week[TARGET], label="Actual")
    ax.plot(week.index, week["predicted"], label=f"Predicted ({best_name})")
    ax.set_title("First week of test period: actual vs. predicted carbon intensity")
    ax.set_ylabel("g CO2 per kWh")
    ax.legend()
    save_fig(fig, "02_first_week_forecast.png", out_dir, show)

    avg_by_hour = train.groupby("hour")[TARGET].mean()  # average pattern from training data ONLY
    return test, avg_by_hour


# ---------------------------------------------------------------- 4. scheduling
def simulate(test, avg_by_hour, window_hours, start_hour=18, run_hours=RUN_HOURS, power=EV_POWER_KW):
    """Grade each strategy on each night using the ACTUAL carbon intensity of the hours it picked."""
    rows = []
    first_day = test.index.min().normalize()
    last_day = test.index.max().normalize()
    for day in pd.date_range(first_day, last_day, freq="D"):
        start_time = day + pd.Timedelta(hours=start_hour)
        window = test.loc[start_time: start_time + pd.Timedelta(hours=window_hours - 1)]
        if len(window) != window_hours:  # skip nights with missing hours or DST changes
            continue
        actual = window[TARGET].values
        starts = {
            STRATEGIES[0]: 0,
            STRATEGIES[1]: best_start(avg_by_hour.reindex(window["hour"]).values, run_hours),
            STRATEGIES[2]: best_start(window["predicted"].values, run_hours),
            STRATEGIES[3]: best_start(actual, run_hours),
        }
        for name, s in starts.items():
            rows.append({"day": day.date(), "strategy": name, "start hour": int(window["hour"].iloc[s]),
                         "grams CO2": actual[s:s + run_hours].sum() * power})
    return pd.DataFrame(rows)


def scheduling(test, avg_by_hour, out_dir, show):
    import matplotlib.pyplot as plt
    section("4. Does the forecast lead to cleaner charging? (plug in 6 PM, done by 7 AM)")

    sched = simulate(test, avg_by_hour, window_hours=13)
    if sched.empty:
        print("No complete 6 PM - 6 AM nights in the test period.")
        return None, None
    print("Nights tested:", sched["day"].nunique())

    avg_grams = sched.groupby("strategy")["grams CO2"].mean().loc[STRATEGIES]
    immediate = avg_grams[STRATEGIES[0]]
    summary = pd.DataFrame({"Avg g CO2 per run": avg_grams.round(0),
                            "Saved vs. charging immediately": (1 - avg_grams / immediate).map("{:.1%}".format)})
    print(summary.to_string())

    saved = immediate - avg_grams["Carbon Clock forecast"]
    print(f"\nCarbon Clock saves about {saved:.0f} g of CO2 per charge")
    print(f"One driver, {CHARGES_PER_YEAR} charges/year: about {saved * CHARGES_PER_YEAR / 1000:.1f} kg CO2 saved")
    print(f"100 drivers: about {saved * CHARGES_PER_YEAR * 100 / 1e6:.1f} metric tons CO2 saved per year")

    wide = sched.pivot(index="day", columns="strategy", values="grams CO2")
    cc_extra = wide["Carbon Clock forecast"] - wide["Ideal results"]
    fixed_extra = wide["Fixed rule (avg pattern)"] - wide["Ideal results"]
    print(f"\nCarbon Clock picked the best possible hours on {(cc_extra < 0.5).mean():.0%} of nights")
    print(f"Fixed rule picked the best possible hours on {(fixed_extra < 0.5).mean():.0%} of nights")

    for label, extra in [("Carbon Clock", cc_extra), ("fixed rule", fixed_extra)]:
        worst = extra.idxmax()
        print(f"\nWorst night for {label}: {worst}")
        print(sched[sched["day"] == worst][["strategy", "start hour", "grams CO2"]].round(0).to_string(index=False))

    # Look closer at the fixed rule's worst night
    worst_fixed = fixed_extra.idxmax()
    start = pd.Timestamp(worst_fixed, tz="America/New_York") + pd.Timedelta(hours=18)
    night = test.loc[start: start + pd.Timedelta(hours=12)]
    labels = [hour_label(t) for t in night.index]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(labels, night[TARGET], marker="o", label=f"Actual ({worst_fixed})")
    ax.plot(labels, night["predicted"], marker="o", label="Carbon Clock forecast")
    ax.plot(labels, avg_by_hour.reindex(night["hour"]).values, marker="o", linestyle="--",
            label="Average pattern (fixed rule)")
    ax.set_title(f"Night of {worst_fixed}: why the fixed rule did badly")
    ax.set_ylabel("g CO2 per kWh")
    ax.legend()
    save_fig(fig, "03_fixed_rule_worst_night.png", out_dir, show)

    possible = wide[STRATEGIES[0]] - wide["Ideal results"]
    if possible.sum() > 0:
        print(f"\nCarbon Clock captured {(wide[STRATEGIES[0]] - wide['Carbon Clock forecast']).sum() / possible.sum():.0%}"
              " of the possible savings")
        print(f"Fixed rule captured {(wide[STRATEGIES[0]] - wide['Fixed rule (avg pattern)']).sum() / possible.sum():.0%}"
              " of the possible savings")
    return sched, wide


# ---------------------------------------------------------------- 5. flexibility
def flexibility(test, avg_by_hour, out_dir, show):
    import matplotlib.pyplot as plt
    section("5. Does more flexibility unlock bigger savings?")

    deadlines = [(4, "by 10:00PM"), (7, "by 1:00AM"), (13, "by 7:00AM"), (24, "by 6:00PM next day")]
    rows = []
    for hours, label in deadlines:
        s = simulate(test, avg_by_hour, hours)
        if s.empty:
            continue
        avg = s.groupby("strategy")["grams CO2"].mean()
        imm = avg[STRATEGIES[0]]
        for strat in STRATEGIES[1:]:
            rows.append({"deadline": label, "strategy": strat, "saved %": (1 - avg[strat] / imm) * 100})
    if not rows:
        print("Not enough complete days to test.")
        return

    flex = pd.DataFrame(rows).pivot(index="deadline", columns="strategy", values="saved %")
    flex = flex.reindex([d for _, d in deadlines if d in flex.index]).round(1)
    print(flex.to_string())

    fig, ax = plt.subplots(figsize=(9, 4))
    flex.plot(kind="bar", ax=ax, rot=0, title="CO2 saved vs. charging at 6:00PM, by deadline")
    ax.set_ylabel("% CO2 saved")
    ax.set_xlabel("Charge must finish...")
    save_fig(fig, "04_flexibility.png", out_dir, show)


# ---------------------------------------------------------------- 6. demo
def recommend(test, night, out_dir, show, window_hours=13, run_hours=RUN_HOURS):
    import matplotlib.pyplot as plt
    start_time = pd.Timestamp(night, tz="America/New_York") + pd.Timedelta(hours=18)
    window = test.loc[start_time: start_time + pd.Timedelta(hours=window_hours - 1)]
    if len(window) < run_hours:
        print(f"No forecast available for the night of {night}.")
        return
    s = best_start(window["predicted"].values, run_hours)
    chosen = window.iloc[s:s + run_hours]
    labels = [hour_label(t) for t in window.index]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(labels, window["predicted"], marker="o", label="Carbon Clock forecast")
    ax.plot(labels, window[TARGET], marker="o", alpha=0.5, label="Actual (revealed later)")
    ax.axvspan(s - 0.5, s + run_hours - 0.5, color="green", alpha=0.2, label="Recommended charging time")
    ax.set_title(f"Carbon Clock recommendation for the night of {night}")
    ax.set_ylabel("g CO2 per kWh")
    ax.legend()
    save_fig(fig, "05_demo_recommendation.png", out_dir, show)

    first = window[TARGET].iloc[:run_hours].sum()
    print(f"Recommendation: start charging at {hour_label(chosen.index[0])} "
          f"(set the charging delay to {s} hours)")
    print(f"Actual result: {(first - chosen[TARGET].sum()) / first:.1%} less CO2 than charging at 6 PM")


def demo(test, wide, out_dir, show, night=None):
    section("6. Demo: plug in at 6 PM, need 2 hours of charging by 7 AM")
    if night is None:
        if wide is None:
            print("No nights available for the demo.")
            return
        nightly = (wide[STRATEGIES[0]] - wide["Carbon Clock forecast"]) / wide[STRATEGIES[0]] * 100
        night = (nightly - nightly.mean()).abs().idxmin()  # a typical night, not the best one
        print(f"Average nightly savings: {nightly.mean():.1f}%")
        print(f"Most typical night: {night} ({nightly[night]:.1f}% saved)")
    recommend(test, str(night), out_dir, show)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Carbon Clock: find the cleanest hours to charge an EV on the PJM grid.")
    p.add_argument("--data", default="pjm_carbon.csv", help="path to pjm_carbon.csv (default: ./pjm_carbon.csv)")
    p.add_argument("--xlsx", default="PJM.xlsx", help="path to EIA PJM.xlsx, used only if the CSV is missing")
    p.add_argument("--test-start", default="2026-08-01", help="first date of the test period (YYYY-MM-DD)")
    p.add_argument("--demo-night", default=None, help="night to run the demo for (YYYY-MM-DD); default: a typical night")
    p.add_argument("--out", default="carbon_clock_output", help="folder for saved charts")
    p.add_argument("--show", action="store_true", help="open each chart in a window as well as saving it")
    args = p.parse_args()

    if not args.show:
        matplotlib.use("Agg")  # no display needed; works on servers and in terminals
    os.makedirs(args.out, exist_ok=True)

    df = load_data(args.data, args.xlsx)
    plot_patterns(df, args.out, args.show)
    test, avg_by_hour = train_models(df, args.test_start, args.out, args.show)
    _, wide = scheduling(test, avg_by_hour, args.out, args.show)
    flexibility(test, avg_by_hour, args.out, args.show)
    demo(test, wide, args.out, args.show, args.demo_night)
    print(f"\nDone. Charts are in ./{args.out}")


if __name__ == "__main__":
    main()