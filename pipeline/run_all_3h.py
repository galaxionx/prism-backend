"""
Operational 3h storm alert pipeline
"""

import subprocess
import sys

def run(step):
    print(f"\n▶ Running: {step}")
    subprocess.run(
        [sys.executable, "-m", step],
        check=True
    )

if __name__ == "__main__":
    # NEW: Single Deep Learning TCN prediction
    run("pipeline.predict_kp_tcn")

    run("pipeline.predict_storm_alerts")

    run("pipeline.alert_event_logic")

    run("pipeline.alert_lead_category")

    run("pipeline.alert_escalation")

    run("pipeline.alert_fusion")

    # 2. Solar Flare Vision Engine
    run("pipeline.predict_flare_cnn")

    print("\n✅ Full 3h operational pipeline complete.")