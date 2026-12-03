"""Carbon Clock web demo: run locally with `streamlit run app.py`."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression

TARGET = "carbon intensity"
FEATURES = ["hour", "dayofweek", "isweekend", "month", "carbon intensity yesterday"]
TEST_START = "2026-08-01"
EV_POWER_KW = 7.2

st.set_page_config(page_title="Carbon Clock", page_icon="⚡", layout="wide")


def hour_label(ts):
    return ts.strftime("%I %p").lstrip("0")


def best_start(values, run_hours):
    values = np.asarray(values)
    totals = [values[i:i + run_hours].sum() for i in range(len(values) - run_hours + 1)]
    return int(np.argmin(totals))


@st.cache_data
def load_and_train():
    df = pd.read_csv("pjm_carbon.csv")
    df.columns = ["time", TARGET]
    df[TARGET] = df[TARGET] * 453.6  # lbs -> grams CO2 per kWh
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").sort_index()
    df.index = df.index.tz_localize("UTC").tz_convert("America/New_York")
    df = df[df.index >= df[TARGET].first_valid_index()]

    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["isweekend"] = (df["dayofweek"] >= 5).astype(int)
    df["month"] = df.index.month
    df["carbon intensity yesterday"] = df[TARGET].shift(freq=pd.Timedelta(hours=24))
    df = df.dropna()

    train = df[df.index < TEST_START]
    test = df[df.index >= TEST_START].copy()
    model = LinearRegression().fit(train[FEATURES], train[TARGET])
    test["predicted"] = model.predict(test[FEATURES])
    by_hour = df.groupby(["hour", "isweekend"])[TARGET].mean().unstack()
    by_hour.columns = ["Weekday", "Weekend"]
    return test, by_hour


test, by_hour = load_and_train()

st.title("⚡ Carbon Clock")
st.write(
    "When you charge your EV changes how much CO₂ the charge causes. Carbon Clock uses machine "
    "learning on PJM grid data (the grid serving New Jersey) to forecast each hour's carbon "
    "intensity and recommend the cleanest time to charge."
)

st.sidebar.header("Your charging session")
days = sorted({d.date() for d in test.index})
night = st.sidebar.selectbox("Night (test period the model never saw)", days[:-1], index=min(40, len(days) - 2))
plug_in = st.sidebar.slider("Plug-in hour", 0, 23, 18, format="%d:00")
hours_needed = st.sidebar.slider("Hours of charging needed", 1, 6, 2)
window = st.sidebar.slider("Must finish within (hours)", hours_needed, 24, 13,
                           help="The model forecasts up to 24 hours ahead.")
st.sidebar.caption(f"{hours_needed} h on a 7.2 kW charger ≈ {hours_needed * 25} miles of range")

start_time = pd.Timestamp(night, tz="America/New_York") + pd.Timedelta(hours=plug_in)
win = test.loc[start_time: start_time + pd.Timedelta(hours=window - 1)]

if len(win) < hours_needed:
    st.warning("Not enough data for that window. Try another night or a shorter window.")
    st.stop()

s = best_start(win["predicted"].values, hours_needed)
ideal = best_start(win[TARGET].values, hours_needed)
grams_now = win[TARGET].iloc[:hours_needed].sum() * EV_POWER_KW
grams_cc = win[TARGET].iloc[s:s + hours_needed].sum() * EV_POWER_KW
grams_ideal = win[TARGET].iloc[ideal:ideal + hours_needed].sum() * EV_POWER_KW

c1, c2, c3 = st.columns(3)
c1.metric("Recommended start", hour_label(win.index[s]), f"delay {s} h", delta_color="off")
c2.metric("CO₂ if you charge right away", f"{grams_now / 1000:.2f} kg")
c3.metric("CO₂ with Carbon Clock", f"{grams_cc / 1000:.2f} kg",
          f"{(grams_cc - grams_now) / grams_now:+.1%}", delta_color="inverse")
st.caption(f"Best possible with perfect hindsight: {grams_ideal / 1000:.2f} kg "
           f"(start at {hour_label(win.index[ideal])}).")

fig, ax = plt.subplots(figsize=(12, 4))
labels = [hour_label(t) for t in win.index]
ax.plot(labels, win["predicted"], marker="o", label="Carbon Clock forecast")
ax.plot(labels, win[TARGET], marker="o", alpha=0.5, label="Actual (revealed later)")
ax.axvspan(s - 0.5, s + hours_needed - 0.5, color="green", alpha=0.2, label="Recommended charging time")
ax.set_ylabel("g CO₂ per kWh")
ax.set_title(f"Forecast for {night}, plugging in at {hour_label(start_time)}")
ax.tick_params(axis="x", rotation=45)
ax.legend()
st.pyplot(fig)

with st.expander("Average carbon intensity by hour of day"):
    st.line_chart(by_hour)
    st.write("Weekends are cleaner than weekdays. The grid is dirtiest around 9 PM and cleanest around 4 AM.")

st.caption("Data: U.S. EIA Hourly Electric Grid Monitor (PJM). Model: linear regression trained on data before Aug 2026.")