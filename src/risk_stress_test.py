import pandas as pd
import numpy as np

# Fixed parameters
HOLDING_RATE = 0.0015
LATE_DAYS = 15
PENALTY_PERCENT = 1
PROCESSING_COST_PERCENT = 0.05
RELATIONSHIP_REDUCTION = 0.8
LATE_RISK_MULTIPLIER = 1.3
TOTAL_AVAILABLE_CASH = 50000000

# Load data
data_original = pd.read_csv("data/risk_enhanced_dataset.csv")

risk_multipliers = [1.0, 1.2, 1.5]

results = []

for risk_factor in risk_multipliers:

    data = data_original.copy()

    # Apply stress to predicted risk
    data["stressed_risk"] = data["predicted_risk_loss"] * risk_factor

    # Financial components
    data["discount_value"] = (
        data["invoice_amount"] * data["early_discount_percent"] / 100
    )
    data["processing_cost"] = data["invoice_amount"] * PROCESSING_COST_PERCENT / 100
    data["cash_holding_value"] = data["invoice_amount"] * HOLDING_RATE * LATE_DAYS
    data["penalty_cost"] = data["invoice_amount"] * PENALTY_PERCENT / 100

    # Scores
    data["score_early"] = (
        data["discount_value"] - data["processing_cost"] - data["stressed_risk"]
    )

    data["score_ontime"] = -data["stressed_risk"] * RELATIONSHIP_REDUCTION

    data["score_late"] = (
        data["cash_holding_value"]
        - data["penalty_cost"]
        - data["stressed_risk"] * LATE_RISK_MULTIPLIER
    )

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

    results.append(
        {
            "risk_multiplier": risk_factor,
            "early_count": data["final_decision"].value_counts().get("Early", 0),
            "ontime_count": data["final_decision"].value_counts().get("On-Time", 0),
            "late_count": data["final_decision"].value_counts().get("Late", 0),
            "total_gain": data["ai_gain"].sum(),
        }
    )

results_df = pd.DataFrame(results)

print("\n===== Risk Stress Test Results =====")
print(results_df)
