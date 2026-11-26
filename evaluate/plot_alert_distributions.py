import pandas as pd
import matplotlib.pyplot as plt

files = {
    "3h": "data/processed/kp_storm_alerts_operational_3h.csv",
    "6h": "data/processed/kp_storm_alerts_operational_6h.csv",
    "Fused": "data/processed/kp_storm_alerts_fused.csv",
}

alert_cols = {
    "3h": "storm_alert_operational_3h",
    "6h": "alert_level_6h",
    "Fused": "storm_alert_fused",
}

severity_order = ["LOW", "WATCH", "WARNING", "SEVERE"]

plt.figure(figsize=(8, 5))

for label in files:
    df = pd.read_csv(files[label])
    dist = (
        df[alert_cols[label]]
        .value_counts(normalize=True)
        .reindex(severity_order, fill_value=0)
    )
    plt.plot(severity_order, dist, marker="o", label=label)

plt.ylabel("Proportion")
plt.title("Alert Severity Distribution")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()