import os
import numpy as np
import pandas as pd

np.random.seed(42)

# Create folders
os.makedirs("data", exist_ok=True)

# Generate synthetic sales data for 3 years
dates = pd.date_range("2022-01-01", "2024-12-31")
n = len(dates)

base = 200
trend = np.linspace(0, 150, n)
seasonality = 50 * np.sin(2 * np.pi * (np.arange(n) / 365))
noise = np.random.normal(0, 25, n)

sales = base + trend + seasonality + noise + 10*np.sin(2*np.pi*(np.arange(n)/7))

df = pd.DataFrame({
    "date": dates,
    "sales": sales.astype(int)
})

df.to_csv("data/sales.csv", index=False)

print("Generated dataset saved → data/sales.csv")
