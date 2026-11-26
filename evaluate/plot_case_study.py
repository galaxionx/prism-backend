import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/kp_predictions_lead3h_quantiles.csv")

# Convert time
df["time"] = pd.to_datetime(df["time"])

# 🔑 SELECT A CASE WINDOW (example)
df = df.iloc[-500:]   # last ~500 points only

plt.figure(figsize=(10, 4))
plt.plot(df["time"], df["kp_q50"], label="Median Kp")
plt.fill_between(
    df["time"],
    df["kp_q10"],
    df["kp_q90"],
    alpha=0.3,
    label="Uncertainty"
)

plt.axhline(5, linestyle="--", color="orange", label="WATCH")
plt.axhline(6, linestyle="--", color="red", label="WARNING")

plt.title("Kp Forecast with Quantile Uncertainty (Case Study)")
plt.legend()
plt.tight_layout()
plt.show()