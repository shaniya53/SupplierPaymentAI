import pandas as pd
import numpy as np

# Fixed Parameters
LATE_DAYS = 15
PENALTY_PERCENT = 1
PROCESSING_COST_PERCENT = 0.05
RELATIONSHIP_REDUCTION = 0.8
LATE_RISK_MULTIPLIER = 1.3
TOTAL_AVAILABLE_CASH = 50000000

# Load Data
data_original = pd.read_csv("data/risk_enhanced_dataset.csv")

# Test different holding rates
holding_rates = [0.001, 0.0015, 0.002]

results = []

for HOLDING_RATE in holding_rates:

    data = data_original.copy()

    # Financial Components
    data["discount_value"] = (
        data["invoice_amount"] * data["early_discount_percent"] / 100
    )
    data["processing_cost"] = data["invoice_amount"] * PROCESSING_COST_PERCENT / 100
    data["cash_holding_value"] = data["invoice_amount"] * HOLDING_RATE * LATE_DAYS
    data["penalty_cost"] = data["invoice_amount"] * PENALTY_PERCENT / 100

    # Scores
    data["score_early"] = (
        data["discount_value"] - data["processing_cost"] - data["predicted_risk_loss"]
    )

    data["score_ontime"] = -data["predicted_risk_loss"] * RELATIONSHIP_REDUCTION

    data["score_late"] = (
        data["cash_holding_value"]
        - data["penalty_cost"]
        - data["predicted_risk_loss"] * LATE_RISK_MULTIPLIER
    )

    # Optimization
    data["max_score"] = data[["score_early", "score_ontime", "score_late"]].max(axis=1)

    data = data.sort_values(by="max_score", ascending=False)

    cash_used = 0
    decisions = []

    for _, row in data.iterrows():

        if (
            row["score_early"] == row["max_score"]
            and cash_used + row["invoice_amount"] <= TOTAL_AVAILABLE_CASH
        ):
            decisions.append("Early")
            cash_used += row["invoice_amount"]

        elif row["score_ontime"] == row["max_score"]:
            decisions.append("On-Time")

        else:
            decisions.append("Late")

    data["final_decision"] = decisions

    # Gain
    data["ai_gain"] = np.select(
        [
            data["final_decision"] == "Early",
            data["final_decision"] == "On-Time",
            data["final_decision"] == "Late",
        ],
        [
            data["score_early"],
            data["score_ontime"],
            data["score_late"],
        ],
    )

    total_gain = data["ai_gain"].sum()

    decision_counts = data["final_decision"].value_counts()

    results.append(
        {
            "holding_rate": HOLDING_RATE,
            "early_count": decision_counts.get("Early", 0),
            "ontime_count": decision_counts.get("On-Time", 0),
            "late_count": decision_counts.get("Late", 0),
            "total_gain": total_gain,
        }
    )

# Display Results
results_df = pd.DataFrame(results)

print("\n===== Sensitivity Analysis Results =====")
print(results_df)
