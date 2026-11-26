import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/kp_storm_alerts_fused.csv")

plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="storm_alert_fused",
    hue="alert_lead_category_3h",
    order=["WATCH", "WARNING", "SEVERE"]
)

plt.title("Lead-Time Category vs Alert Severity")
plt.xlabel("Alert Severity")
plt.ylabel("Count")
plt.legend(title="Lead Category")
plt.tight_layout()
plt.show()