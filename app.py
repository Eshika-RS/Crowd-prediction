import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import random

# --- Page config ---
st.set_page_config(page_title="Fuji-Q Crowd Predictor", page_icon="🎢")
st.title("🎢 Fuji-Q Crowd Predictor")
st.caption("A rapid prototype — using a simple AI model to predict crowd levels")

# --- Step 1: Generate synthetic training data ---
# This mimics realistic patterns: weekends and holidays are busier,
# rain reduces crowds, summer is busier than winter.
@st.cache_data
def generate_data(n=500):
    random.seed(42)
    np.random.seed(42)
    
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weather_options = ["sunny", "cloudy", "rainy"]
    seasons = ["spring", "summer", "autumn", "winter"]
    
    data = []
    for _ in range(n):
        day = random.choice(days)
        is_weekend = 1 if day in ["Sat", "Sun"] else 0
        is_holiday = random.choice([0, 0, 0, 0, 1])  # 20% holidays
        weather = random.choice(weather_options)
        season = random.choice(seasons)
        temp = random.randint(5, 35)
        
        # Realistic rule for generating labels (the "ground truth")
        score = 0
        if is_weekend: score += 2
        if is_holiday: score += 2
        if weather == "sunny": score += 1
        elif weather == "rainy": score -= 2
        if season == "summer": score += 1
        elif season == "winter": score -= 1
        if temp > 25: score += 1
        elif temp < 10: score -= 1
        
        # Add some noise so it's not perfectly rule-based
        score += random.choice([-1, 0, 0, 1])
        
        if score >= 5: label = "Very High"
        elif score >= 3: label = "High"
        elif score >= 1: label = "Medium"
        else: label = "Low"
        
        data.append({
            "day": day,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "weather": weather,
            "season": season,
            "temp": temp,
            "crowd": label
        })
    
    return pd.DataFrame(data)

df = generate_data()

# --- Step 2: Train the model ---
@st.cache_resource
def train_model(df):
    # Encode categorical variables
    df_encoded = df.copy()
    df_encoded["weather"] = df_encoded["weather"].map({"sunny": 2, "cloudy": 1, "rainy": 0})
    df_encoded["season"] = df_encoded["season"].map({"summer": 3, "spring": 2, "autumn": 1, "winter": 0})
    df_encoded["day_num"] = df_encoded["day"].map({"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6})
    
    features = ["day_num", "is_weekend", "is_holiday", "weather", "season", "temp"]
    X = df_encoded[features]
    y = df_encoded["crowd"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, accuracy, features

model, accuracy, features = train_model(df)

# --- Step 3: Show model performance (honest) ---
st.header("Model Performance")
st.metric("Prediction Accuracy (on simulated data)", f"{accuracy:.0%}")
st.caption("This is a prototype using simulated data. With real Fuji-Q data, accuracy would improve.")

# --- Step 4: Predict for the next 7 days ---
st.header("7-Day Crowd Forecast")

# For the forecast, we assume typical weather (user can adjust)
st.subheader("Adjust assumptions for the forecast:")
weather_forecast = st.selectbox("Expected weather this week:", ["sunny", "cloudy", "rainy"])
season_forecast = st.selectbox("Current season:", ["spring", "summer", "autumn", "winter"])
temp_forecast = st.slider("Expected temperature (°C):", 0, 40, 22)

# Generate predictions for the next 7 days
today = datetime.now()
forecast = []
for i in range(7):
    date = today + timedelta(days=i)
    day_name = date.strftime("%a")
    day_map = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
    day_num = day_map.get(day_name, 0)
    is_weekend = 1 if day_name in ["Sat", "Sun"] else 0
    is_holiday = 0  # simple assumption
    
    # Encode inputs
    weather_encoded = {"sunny": 2, "cloudy": 1, "rainy": 0}[weather_forecast]
    season_encoded = {"summer": 3, "spring": 2, "autumn": 1, "winter": 0}[season_forecast]
    
    input_data = pd.DataFrame([{
        "day_num": day_num,
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "weather": weather_encoded,
        "season": season_encoded,
        "temp": temp_forecast
    }])
    
    prediction = model.predict(input_data)[0]
    forecast.append({
        "Date": date.strftime("%a, %b %d"),
        "Predicted Crowd": prediction
    })

st.dataframe(pd.DataFrame(forecast), use_container_width=True)

# --- Step 5: Simple recommendations ---
st.header("Recommendations")
st.success("""
- **High/Very High crowd expected:** Increase staffing at entrance and popular rides.
- **Low crowd expected:** Schedule maintenance or training for staff.
- **Weather dependent:** Monitor conditions and prepare for possible closures.
""")

st.divider()
st.caption("Built as a rapid prototype for the Fuji Kyuko IT Generalist interview. Using a simple AI model trained on simulated data.")