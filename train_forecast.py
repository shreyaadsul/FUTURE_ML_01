import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os

# Load data
df = pd.read_csv("data/sales.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.rename(columns={"date": "ds", "sales": "y"})

# Train/test split (last 90 days test)
train = df.iloc[:-90]
test = df.iloc[-90:]

# Train Prophet model
model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
model.fit(train)

# Forecast
future = model.make_future_dataframe(periods=90)
forecast = model.predict(future)

# Save forecast + model
os.makedirs("models", exist_ok=True)
forecast.to_csv("models/forecast.csv", index=False)
joblib.dump(model, "models/sales_model.joblib")

print("Forecast saved → models/forecast.csv")
print("Model saved → models/sales_model.joblib")

# Evaluation
pred = forecast.set_index("ds").loc[test["ds"], "yhat"]

mae = mean_absolute_error(test["y"], pred)
rmse = mean_squared_error(test["y"], pred) ** 0.5

print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}")

# Charts
model.plot(forecast)
plt.title("Forecast vs Actual")
plt.show()

model.plot_components(forecast)
plt.show()
