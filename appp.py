"""Fuji-Q Operations Dashboard v2: a small-scale trial (proof of concept).

REAL data:    7-day weather forecast from Open-Meteo (free public source) and Japanese holidays.
EXAMPLE data: past visitor numbers (simulated), ride status, staffing numbers.
The crowd prediction is a machine-learning model. Because I do not have real park history,
it is trained on SIMULATED history. Upload real history in the sidebar to retrain it.
"""
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

try:
    import holidays as _hol
except ImportError:
    _hol = None

st.set_page_config(page_title="Fuji-Q Operations Dashboard", page_icon="🎢", layout="wide")

LAT, LON = 35.4877, 138.7800  # Fuji-Q Highland, Fujiyoshida
FEATURES = ["weekday", "is_weekend", "is_holiday", "month", "temp_max", "rain_prob", "wind"]
FEATURE_NAMES = {
    "weekday": "Day of the week", "is_weekend": "Weekend", "is_holiday": "Holiday",
    "month": "Season (month)", "temp_max": "Temperature", "rain_prob": "Rain chance", "wind": "Wind",
}


# ---------------------------------------------------------------- calendar and features
@st.cache_data
def holiday_set():
    years = range(2022, 2029)
    if _hol is not None:
        return set(_hol.Japan(years=years).keys())
    return {date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 2), date(2027, 1, 3), date(2027, 1, 11)}


def add_features(df):
    d = pd.to_datetime(df["date"])
    hs = holiday_set()
    out = df.copy()
    out["weekday"] = d.dt.weekday
    out["is_weekend"] = (d.dt.weekday >= 5).astype(int)
    out["is_holiday"] = d.dt.date.map(lambda x: int(x in hs))
    out["month"] = d.dt.month
    return out


# ---------------------------------------------------------------- simulated history
@st.cache_data
def simulated_history():
    """Made-up daily history (Apr 2023 to Nov 2026). It follows common-sense patterns only."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"date": pd.date_range("2023-04-01", "2026-11-30")})
    doy = df["date"].dt.dayofyear.to_numpy()
    df["temp_max"] = 14 + 12 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 3, len(df))
    df["rain_prob"] = np.clip(rng.beta(1.2, 2.5, len(df)) * 100, 0, 100)
    df["wind"] = rng.gamma(3.0, 1.6, len(df))
    df = add_features(df)
    season = {1: 1.0, 2: 0.85, 3: 1.05, 4: 1.1, 5: 1.2, 6: 0.85, 7: 1.1, 8: 1.45, 9: 0.95, 10: 1.1, 11: 1.15, 12: 0.9}
    v = 11000 * df["month"].map(season)
    v *= 1 + 0.3 * df["is_weekend"] + 0.35 * df["is_holiday"]
    v *= np.clip(1 - 0.015 * (df["temp_max"] - 20).abs(), 0.6, 1.0)
    v *= np.where(df["rain_prob"] > 60, 0.7, 1.0) * np.where(df["wind"] > 10, 0.85, 1.0)
    df["visitors"] = np.clip(v * rng.normal(1, 0.07, len(df)), 1500, 28000).round()
    return df


@st.cache_resource
def train_model(hist: pd.DataFrame):
    """Train on the past, test on the most recent 6 months."""
    hist = hist.sort_values("date")
    cut = hist["date"].max() - pd.DateOffset(months=6)
    train, test = hist[hist["date"] <= cut], hist[hist["date"] > cut]

    def make():
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=0, n_jobs=-1)

    check = make().fit(train[FEATURES], train["visitors"])
    mae = float(np.mean(np.abs(check.predict(test[FEATURES]) - test["visitors"])))
    typical = float(hist["visitors"].mean())
    final = make().fit(hist[FEATURES], hist["visitors"])
    imp = pd.Series(final.feature_importances_, index=FEATURES).sort_values(ascending=False)
    return final, mae, typical, imp


# ---------------------------------------------------------------- weather
@st.cache_data(ttl=1800)
def get_weather():
    params = {
        "latitude": LAT, "longitude": LON, "timezone": "Asia/Tokyo", "forecast_days": 7,
        "daily": "temperature_2m_max,precipitation_probability_max,wind_speed_10m_max",
        "wind_speed_unit": "ms",
    }
    try:
        d = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=10).json()["daily"]
        df = pd.DataFrame({"date": pd.to_datetime(d["time"]), "temp_max": d["temperature_2m_max"],
                           "rain_prob": d["precipitation_probability_max"], "wind": d["wind_speed_10m_max"]})
        return df.fillna(0), True
    except Exception:
        t = pd.Timestamp(date.today())
        return pd.DataFrame({
            "date": [t + pd.Timedelta(days=i) for i in range(7)],
            "temp_max": [14, 12, 10, 15, 17, 13, 11], "rain_prob": [10, 30, 70, 20, 0, 50, 80],
            "wind": [4, 6, 11, 5, 3, 8, 12]}), False


# ---------------------------------------------------------------- business rules
def crowd_level(pct):
    return "Low" if pct < 40 else "Moderate" if pct < 60 else "High" if pct < 80 else "Very high"


def weather_alerts(r):
    a = []
    if r["wind"] >= 10:
        a.append(("wind", "Strong wind: outdoor rides may stop"))
    if r["rain_prob"] > 60:
        a.append(("rain", "Heavy rain likely: rides may pause"))
    if r["temp_max"] >= 33:
        a.append(("heat", "Hot day: prepare water and shade for guests"))
    if r["temp_max"] <= 2:
        a.append(("cold", "Very cold: check for ice on paths and rides"))
    return a


def staff_needed(visitors, typical, base, floor):
    return max(round(base * floor), round(base * visitors / typical))


def prep_notes(level, alerts, visitors, typical):
    n = []
    if level in ("High", "Very high"):
        n += ["Open extra ticket gates and entrance lanes", "Add staff at popular rides to guide queues"]
    if level == "Very high":
        n.append("Plan extra guest information points and restaurant staff")
    if level == "Low":
        n.append("Good day for training or planned maintenance work")
    kinds = {k for k, _ in alerts}
    if "wind" in kinds:
        n.append("Prepare ride-closure notices and guest messages early")
    if "rain" in kinds:
        n.append("Prepare rain information and covered waiting areas")
    if "heat" in kinds:
        n.append("Add water points and rest areas")
    if "cold" in kinds:
        n.append("Check paths and ride platforms for ice before opening")
    return n or ["Normal operation"]


def guest_message(kinds, rides, d, lang):
    names = ", ".join(rides)
    if lang == "English":
        why = {"wind": "strong wind", "rain": "heavy rain", "heat": "high temperatures", "cold": "very cold weather"}
        reason = " and ".join(why[k] for k in kinds) if kinds else "weather conditions"
        where = f" ({names})" if rides else ""
        return (f"Notice for {d:%A, %B %d}: Because of {reason}, some outdoor attractions{where} may be closed "
                "or paused for a while. Please check with our staff in the park. Thank you for your understanding.")
    why = {"wind": "強風", "rain": "大雨", "heat": "高温", "cold": "低温"}
    reason = "・".join(why[k] for k in kinds) if kinds else "天候"
    where = f"（{names}）" if rides else ""
    return (f"{d.month}月{d.day}日のお知らせ：{reason}のため、一部の屋外アトラクション{where}が"
            "運休または一時停止となる場合があります。パーク内のスタッフにご確認ください。ご理解のほどよろしくお願いいたします。")


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
st.sidebar.caption("All numbers here are examples. Change them to match the real park.")
capacity = st.sidebar.number_input("Daily guest capacity (example)", 5000, 60000, 24000, 1000)
base_staff = st.sidebar.number_input("Staff on a normal day (example)", 20, 1000, 100, 10)
floor = st.sidebar.slider("Minimum staff (share of normal)", 0.5, 1.0, 0.7, 0.05)

st.sidebar.subheader("Use real visitor history")
st.sidebar.caption("CSV columns: date, visitors, temp_max, rain_prob, wind")
st.sidebar.download_button("Download CSV template", "date,visitors,temp_max,rain_prob,wind\n2025-08-02,21000,31,10,3\n",
                           "history_template.csv")
up = st.sidebar.file_uploader("Upload history CSV", type="csv")

history, source = simulated_history(), "simulated history"
if up is not None:
    try:
        h = pd.read_csv(up, parse_dates=["date"])
        need = {"date", "visitors", "temp_max", "rain_prob", "wind"}
        if not need.issubset(h.columns) or len(h) < 200:
            raise ValueError
        history, source = add_features(h[list(need)]), "your uploaded history"
    except Exception:
        st.sidebar.error("Could not use this file. It needs the 5 columns and at least 200 days.")

model, mae, typical, importance = train_model(history)

# ---------------------------------------------------------------- forecast table
weather, is_live = get_weather()
fc = add_features(weather)
fc["Visitors"] = model.predict(fc[FEATURES]).round(-2).astype(int)
fc["Capacity %"] = (fc["Visitors"] / capacity * 100).clip(0, 100).round().astype(int)
fc["Crowd"] = fc["Capacity %"].map(crowd_level)
fc["Alerts"] = fc.apply(weather_alerts, axis=1)
fc["Staff"] = fc["Visitors"].map(lambda v: staff_needed(v, typical, base_staff, floor))
fc["Day"] = fc["date"].dt.strftime("%a %d %b")

# ---------------------------------------------------------------- page
st.title("🎢 Fuji-Q Operations Dashboard")
st.caption("A small-scale trial (proof of concept): crowd, weather, and ride status on one screen.")
if not is_live:
    st.warning("Could not reach the weather source. Showing sample weather.")
st.info(f"Weather and holidays are **real**. The crowd prediction is a simple prediction tool trained on "
        f"**{source}**. Ride status and staff numbers are **examples**. Treat results as early estimates.")

choice = st.radio("Choose a day", fc["Day"].tolist(), horizontal=True)
row = fc.iloc[fc["Day"].tolist().index(choice)]
day = row["date"].date()
alerts = row["Alerts"]
kinds = [k for k, _ in alerts]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Expected guests", f"{row['Visitors']:,}")
c2.metric("Crowd level", row["Crowd"], f"{row['Capacity %']}% of capacity", delta_color="off")
c3.metric("High temperature", f"{row['temp_max']:.0f} °C")
c4.metric("Rain chance", f"{row['rain_prob']:.0f} %")
c5.metric("Wind", f"{row['wind']:.0f} m/s")

if alerts:
    for _, text in alerts:
        st.error(f"Weather alert: {text}")
else:
    st.success("Weather: no major concern for this day.")

# ---- 1. crowd outlook
st.subheader("1. Crowd outlook: next 7 days")
l, r = st.columns([3, 2])
with l:
    st.bar_chart(fc.set_index("Day")["Visitors"], y_label="Expected guests")
with r:
    st.markdown("**What drives the prediction** (simple view)")
    st.bar_chart(importance.rename(index=FEATURE_NAMES).mul(100).round(1), y_label="Importance (%)")
    st.caption(f"Typical error on recent past days: about {mae:,.0f} guests (tested on {source}).")

# ---- 2. weather
st.subheader("2. Weather that may affect rides")
wt = fc[["Day", "temp_max", "rain_prob", "wind"]].rename(
    columns={"temp_max": "High (°C)", "rain_prob": "Rain chance (%)", "wind": "Wind (m/s)"})
wt["Alert"] = fc["Alerts"].map(lambda a: "; ".join(t for _, t in a) or "None")
st.dataframe(wt, hide_index=True, width="stretch")

# ---- 3. rides
st.subheader("3. Ride status tracker (example data, you can edit it)")
if "rides" not in st.session_state:
    st.session_state.rides = pd.DataFrame({
        "Ride": ["Fujiyama", "Eejanaika", "Takabisha", "Haunted Hospital", "Ferris Wheel", "Go-Karts"],
        "Outdoor": [True, True, True, False, True, True],
        "Status": ["Operating", "Operating", "Maintenance due", "Operating", "Operating", "Closed"],
        "Days since last check": [3, 9, 28, 5, 12, 40],
    })
rides = st.data_editor(
    st.session_state.rides, hide_index=True, width="stretch", key="ride_editor",
    column_config={"Status": st.column_config.SelectboxColumn(options=["Operating", "Closed", "Maintenance due"])},
)
INTERVAL = st.number_input("Check every (days, example)", 7, 90, 21)

windy = "wind" in kinds
rainy = "rain" in kinds


def expected(x):
    if x["Status"] != "Operating":
        return x["Status"]
    if x["Outdoor"] and windy:
        return "At risk: wind"
    if x["Outdoor"] and rainy:
        return "May pause: rain"
    return "Operating"


view = rides.copy()
view["Expected on " + day.strftime("%d %b")] = view.apply(expected, axis=1)
view["Check"] = np.where(view["Days since last check"] > INTERVAL, "Overdue", "OK")
m1, m2, m3 = st.columns(3)
m1.metric("Operating", int((rides["Status"] == "Operating").sum()))
m2.metric("Closed", int((rides["Status"] == "Closed").sum()))
m3.metric("Maintenance due", int((rides["Status"] == "Maintenance due").sum()))
st.dataframe(view.drop(columns="Outdoor"), hide_index=True, width="stretch")
overdue = view.loc[view["Check"] == "Overdue", "Ride"].tolist()
if overdue:
    st.warning("Rides with an overdue check: " + ", ".join(overdue))
at_risk = view.loc[view.iloc[:, -2].str.startswith(("At risk", "May pause")), "Ride"].tolist()

# ---- 4. staffing and preparation
st.subheader(f"4. Staffing and preparation for {row['Day']}")
a, b = st.columns([1, 2])
a.metric("Suggested staff (example scale)", row["Staff"], f"{row['Staff'] - base_staff:+d} vs normal day", delta_color="off")
with b:
    for n in prep_notes(row["Crowd"], alerts, row["Visitors"], typical):
        st.write(f"- {n}")
st.download_button("Download 7-day plan (CSV)",
                   fc[["Day", "Visitors", "Crowd", "Staff", "temp_max", "rain_prob", "wind"]].to_csv(index=False),
                   "7_day_plan.csv")

# ---- 5. guest message
st.subheader("5. Guest message draft")
lang = st.radio("Language", ["English", "日本語"], horizontal=True)
st.text_area("Edit before sending", guest_message(kinds, at_risk, day, "English" if lang == "English" else "ja"),
             height=110, key=f"msg_{choice}_{lang}")
st.caption("Drafts only. Please have a Japanese speaker check the wording before real use.")

st.caption("Limits: this is a starting point, not a finished product. With real park data and feedback from "
           "the operations team, it could become truly useful.")
