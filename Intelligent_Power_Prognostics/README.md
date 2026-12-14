# Intelligent Power Prognostics

Forecasts hourly power consumption for the next 24 hours and warns of possible overloads.

## Run
    pip install -r requirements.txt
    python power_prognostics.py

Uses generated sample data by default. For your own data:

    python power_prognostics.py mydata.csv

CSV columns: timestamp,temperature,power_kw (one row per hour, no gaps).
