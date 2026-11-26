"""Fuji-Q Operations Dashboard: a small-scale trial (proof of concept).

Real data: weather forecast from Open-Meteo (free public source, no key needed).
Example data: ride status and the crowd estimate rules. Replace with real park data.
"""
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Fuji-Q Operations Dashboard", page_icon="🎢", layout="wide")

# Fuji-Q Highland, Fujiyoshida, Yamanashi
LAT, LON = 35.4877, 138.7800

# A few Japanese holidays (extend this list as needed)
HOLIDAYS = {
    date(2026, 12, 29), date(2026, 12, 30), date(2026, 12, 31),
    date(2027, 1, 1), date(2027, 1, 2), date(2027, 1, 3), date(2027, 1, 11),
    date(2027, 2, 11), date(2027, 2, 23),
}

# EXAMPLE DATA: not real park data
RIDES = pd.DataFrame(
    {
        "Ride": ["Fujiyama", "Eejanaika", "Takabisha", "Haunted Hospital", "Ferris Wheel", "Go-Karts"],
        "Outdoor": [True, True, True, False, True, True],
        "Status": ["Operating", "Operating", "Maintenance due", "Operating", "Operating", "Closed"],
        "Days since last check": [3, 9, 28, 5, 12, 40],
    }
)


@st.cache_data(ttl=1800)
def get_weather():
    """Weather for the next 7 days. Falls back to sample numbers if offline."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT, "longitude": LON, "timezone": "Asia/Tokyo", "forecast_days": 7,
        "daily": "temperature_2m_max,precipitation_probability_max,wind_speed_10m_max",
        "wind_speed_unit": "ms",
    }
    try:
        d = requests.get(url, params=params, timeout=10).json()["daily"]
        df = pd.DataFrame(
            {"Date": pd.to_datetime(d["time"]).date, "High (°C)": d["temperature_2m_max"],
             "Rain chance (%)": d["precipitation_probability_max"], "Wind (m/s)": d["wind_speed_10m_max"]}
        )
        return df, True
    except Exception:
        today = date.today()
        df = pd.DataFrame(
            {"Date": [today + timedelta(days=i) for i in range(7)],
             "High (°C)": [14, 12, 10, 15, 17, 13, 11],
             "Rain chance (%)": [10, 30, 70, 20, 0, 50, 80],
             "Wind (m/s)": [4, 6, 11, 5, 3, 8, 12]}
        )
        return df, False


def crowd_score(row):
    """Simple rule-based estimate from 0 to 100. An early estimate, not a forecast."""
    d = row["Date"]
    score = 40
    if d.weekday() >= 5:
        score += 25
    if d in HOLIDAYS:
        score += 25
    if row["Rain chance (%)"] < 30 and 10 <= row["High (°C)"] <= 28:
        score += 15
    if row["Rain chance (%)"] > 60:
        score -= 25
    return max(0, min(100, score))


def crowd_label(s):
    return "Low" if s < 40 else "Moderate" if s < 65 else "High" if s < 85 else "Very high"


def weather_alert(row):
    if row["Wind (m/s)"] >= 10:
        return "Strong wind: outdoor rides may stop"
    if row["Rain chance (%)"] > 60:
        return "Heavy rain likely: prepare guest messages"
    return "No major weather concern"


def staff_plan(score, alert):
    base = 100  # EXAMPLE: normal-day staff number
    staff = round(base * (0.8 + score / 100 * 0.6))
    notes = []
    if score >= 65:
        notes.append("Add staff at entrance and ticket gates")
    if "wind" in alert:
        notes.append("Prepare ride-closure notices")
    if "rain" in alert:
        notes.append("Prepare rain information for guests")
    return staff, notes or ["Normal operation"]


# ---------- Page ----------
weather, is_live = get_weather()
weather["Crowd score"] = weather.apply(crowd_score, axis=1)
weather["Crowd"] = weather["Crowd score"].map(crowd_label)
weather["Alert"] = weather.apply(weather_alert, axis=1)

st.title("🎢 Fuji-Q Operations Dashboard")
st.caption("A small-scale trial (proof of concept). One screen for crowd, weather, and ride status.")
if not is_live:
    st.warning("Could not reach the weather source. Showing sample weather.")
st.info("Weather is from a public source. Ride status and crowd estimates are **example data / early estimates**.")

# Day picker
labels = [f"{r.Date:%a %d %b}" for r in weather.itertuples()]
choice = st.radio("Choose a day", labels, horizontal=True)
day = weather.iloc[labels.index(choice)]
staff, notes = staff_plan(day["Crowd score"], day["Alert"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Expected crowd", day["Crowd"], f"score {day['Crowd score']}/100", delta_color="off")
c2.metric("High temperature", f"{day['High (°C)']:.0f} °C")
c3.metric("Rain chance", f"{day['Rain chance (%)']:.0f} %")
c4.metric("Wind", f"{day['Wind (m/s)']:.0f} m/s")

(st.error if "wind" in day["Alert"] or "rain" in day["Alert"] else st.success)(f"Weather: {day['Alert']}")

left, right = st.columns([3, 2])
with left:
    st.subheader("Crowd estimate: next 7 days")
    st.bar_chart(weather.set_index(pd.Series(labels))["Crowd score"], y_label="Crowd score (0-100)")
with right:
    st.subheader("Suggestions for this day")
    st.write(f"**Suggested staff (example scale):** {staff}")
    for n in notes:
        st.write(f"- {n}")

st.subheader("Ride status (example data, you can edit it)")
rides = st.data_editor(
    RIDES.drop(columns="Outdoor"),
    column_config={"Status": st.column_config.SelectboxColumn(options=["Operating", "Closed", "Maintenance due"])},
    hide_index=True, width="stretch",
)
windy = "wind" in day["Alert"]
at_risk = RIDES.loc[RIDES["Outdoor"], "Ride"].tolist() if windy else []
due = rides.loc[(rides["Status"] == "Maintenance due") | (rides["Days since last check"] > 21), "Ride"].tolist()
if at_risk:
    st.warning("Outdoor rides that may stop for wind: " + ", ".join(at_risk))
if due:
    st.warning("Rides needing a check soon: " + ", ".join(due))
if not at_risk and not due:
    st.success("No ride needs attention for this day.")

st.caption("Limits: crowd rules are simple and not tested on real visitor numbers. With real park data "
           "and feedback from the operations team, this could become truly useful.")
