import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/kp_storm_events_6h.csv")

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="max_alert",
    y="duration",
    order=["WATCH", "WARNING", "SEVERE"]
)

plt.yscale("log")
plt.title("Event Duration by Alert Severity (+6h)")
plt.ylabel("Duration (hours, log scale)")
plt.xlabel("Alert Severity")
plt.tight_layout()
plt.show()