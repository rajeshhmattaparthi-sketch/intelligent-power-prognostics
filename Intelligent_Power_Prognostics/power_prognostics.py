"""
Intelligent Power Prognostics
Predicts power consumption for the next hour, forecasts the next 24 hours,
and warns about possible overloads.

Install:  pip install numpy pandas scikit-learn matplotlib
Run:      python power_prognostics.py              (uses sample data)
          python power_prognostics.py mydata.csv   (columns: timestamp,temperature,power_kw)
The CSV needs one row per hour, without gaps.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

FEATURES = ["hour", "day_of_week", "temperature", "lag_1", "lag_24", "avg_24"]


def make_sample_data(days=180):
    """Create realistic-looking hourly data for demonstration."""
    rng = np.random.default_rng(42)
    time = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    hour = time.hour.to_numpy()
    temp = 27 + 6 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 1.5, len(time))
    power = (
        20
        + 15 * np.exp(-((hour - 9) ** 2) / 8)    # morning peak
        + 25 * np.exp(-((hour - 20) ** 2) / 8)   # evening peak
        + 1.2 * np.maximum(temp - 26, 0)         # cooling load
        - 5 * (time.dayofweek >= 5)              # weekend drop
        + rng.normal(0, 2, len(time))
    )
    return pd.DataFrame({"timestamp": time, "temperature": temp, "power_kw": power})


def load_data(path=None):
    if path is None:
        return make_sample_data()
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.dropna().sort_values("timestamp").reset_index(drop=True)


def add_features(df):
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["lag_1"] = df["power_kw"].shift(1)     # previous hour
    df["lag_24"] = df["power_kw"].shift(24)   # same hour yesterday
    df["avg_24"] = df["power_kw"].shift(1).rolling(24).mean()
    return df.dropna().reset_index(drop=True)


def train_model(data):
    """Train on the first 80% (past) and test on the last 20% (future)."""
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(train[FEATURES], train["power_kw"])
    pred = model.predict(test[FEATURES])
    print(f"Mean Absolute Error : {mean_absolute_error(test['power_kw'], pred):.2f} kW")
    print(f"R2 Score            : {r2_score(test['power_kw'], pred):.3f}")
    return model


def forecast(model, df, hours=24):
    """Predict one hour at a time, feeding each prediction back in."""
    history = df[["timestamp", "temperature", "power_kw"]].copy()
    for _ in range(hours):
        next_time = history["timestamp"].iloc[-1] + pd.Timedelta(hours=1)
        row = {
            "hour": next_time.hour,
            "day_of_week": next_time.dayofweek,
            # assumption: same temperature as this hour yesterday
            "temperature": history["temperature"].iloc[-24],
            "lag_1": history["power_kw"].iloc[-1],
            "lag_24": history["power_kw"].iloc[-24],
            "avg_24": history["power_kw"].iloc[-24:].mean(),
        }
        power = model.predict(pd.DataFrame([row])[FEATURES])[0]
        history.loc[len(history)] = [next_time, row["temperature"], power]
    return history.tail(hours)


def main():
    df = load_data(sys.argv[1] if len(sys.argv) > 1 else None)
    model = train_model(add_features(df))
    future = forecast(model, df)

    # Overload limit: the level exceeded only 5% of the time in the past
    limit = df["power_kw"].quantile(0.95)
    alerts = future[future["power_kw"] > limit]
    print(f"\nOverload limit: {limit:.1f} kW")
    if alerts.empty:
        print("No overload expected in the next 24 hours.")
    else:
        for _, r in alerts.iterrows():
            print(f"WARNING: {r['timestamp']:%d-%b %H:%M} -> {r['power_kw']:.1f} kW")

    recent = df.tail(72)
    plt.figure(figsize=(11, 5))
    plt.plot(recent["timestamp"], recent["power_kw"], label="Actual")
    plt.plot(future["timestamp"], future["power_kw"], "--", label="Forecast")
    plt.axhline(limit, color="red", label="Overload limit")
    plt.title("Intelligent Power Prognostics")
    plt.ylabel("Power (kW)")
    plt.legend()
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig("forecast.png")
    plt.show()


if __name__ == "__main__":
    main()
