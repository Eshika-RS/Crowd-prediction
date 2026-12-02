# Fuji-Q Operations Dashboard

A small-scale trial (proof of concept) that shows **crowd, weather, and ride status on one screen** for a theme park operations team. Built as a rapid prototype in about two weeks by one person.

## Live demo

**Try it here:** [LIVE STREAMLIT LINK]([https://your-app-name.streamlit.app](https://crowd-prediction-8mpifqczpamzw9wylxfmtf.streamlit.app/))

> If the app has been idle, it may show a "wake up" button. Click it and wait about a minute.

<!-- Optional: add a screenshot after you deploy
![Dashboard screenshot](screenshot.png)
-->

## What it does

| Section | What you see |
|---|---|
| Crowd outlook | Expected guests and crowd level for the next 7 days, from a prediction model |
| Weather | Real 7-day forecast with alerts for strong wind, heavy rain, heat, and cold |
| Ride status tracker | Editable list of rides (operating, closed, maintenance due), overdue checks, and which rides may be affected by the weather |
| Staffing and preparation | Suggested staff number and a short to-do list for the selected day, plus a CSV download |
| Guest message draft | A short closure or weather notice in English or Japanese that staff can edit |

## Real data and example data

Please read this before judging the results.

| Item | Source |
|---|---|
| 7-day weather | **Real.** [Open-Meteo](https://open-meteo.com/), a free public weather source |
| Japanese holidays | **Real.** Python `holidays` package |
| Past visitor numbers used to train the model | **Simulated.** Made-up history that follows simple patterns (busy weekends, holidays, and August; fewer guests in rain and wind) |
| Ride status, capacity, and staff numbers | **Example values.** Editable on screen or in the sidebar |

Because the training history is simulated, the crowd predictions show **how the method works, not how accurate it would be at the real park**. The error figure on the page is measured on simulated days only.

## How the crowd prediction works

1. The app builds a table of past days with: day of week, weekend, holiday, month, temperature, rain chance, and wind.
2. A random forest model (scikit-learn) learns how these affect the number of guests.
3. It then predicts the next 7 days using the real weather forecast and the calendar.
4. Predicted guests are compared with the park capacity (a sidebar setting) to give a crowd level: Low, Moderate, High, or Very high.

## Using real visitor history

1. In the sidebar, click **Download CSV template**.
2. Fill it with real daily data. Columns: `date, visitors, temp_max, rain_prob, wind`. At least 200 days are needed.
3. Upload the file in the sidebar. The model retrains on it automatically.

## Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the address shown in the terminal (usually http://localhost:8501).

## Deploy it (free)

1. Upload `app.py` and `requirements.txt` to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Choose **Create app**, select the repository, set the main file to `app.py`, and click **Deploy**.
4. Copy the app link and paste it into the **Live demo** section above.

## Files

| File | Purpose |
|---|---|
| `app.py` | The dashboard (version 2, with the prediction model) |
| `app_v1_rules.py` | Earlier version that used simple fixed rules instead of a model |
| `requirements.txt` | Python packages needed |

## Limits

- Not tested with real Fuji-Q data and not connected to any real park system.
- Ride rules (such as stopping outdoor rides at 10 m/s wind) are simple examples, not real safety limits. Real operating decisions must follow the park's own safety procedures.
- The Japanese guest message is a draft and should be checked by a Japanese speaker before use.
- With real park data and feedback from the operations team, this could become genuinely useful. It is a starting point, not a finished product.

## Tools used

Python, Streamlit, pandas, scikit-learn, Open-Meteo weather data.

## Author

Eshika Ranjan Singh, final-year AI/ML student, VIT Bhopal University
Contact: e20051001rs@gmail.com
