import pandas as pd
import numpy as np

# ==============================
# Financial Parameters
# ==============================

HOLDING_RATE = 0.0015
LATE_DAYS = 15
PENALTY_PERCENT = 1
PROCESSING_COST_PERCENT = 0.05
RELATIONSHIP_REDUCTION = 0.8
LATE_RISK_MULTIPLIER = 1.3

TOTAL_AVAILABLE_CASH = 50000000  # ₹50M

# ==============================
# Load Data
# ==============================

data = pd.read_csv("data/risk_enhanced_dataset.csv")

# ==============================
# Add Date Information
# ==============================

data["invoice_date"] = pd.to_datetime("2025-01-01")
data["due_days"] = 30
data["due_date"] = data["invoice_date"] + pd.to_timedelta(data["due_days"], unit="D")

# ==============================
# Financial Components
# ==============================

data["discount_value"] = data["invoice_amount"] * data["early_discount_percent"] / 100

data["processing_cost"] = data["invoice_amount"] * PROCESSING_COST_PERCENT / 100

data["cash_holding_value"] = data["invoice_amount"] * HOLDING_RATE * LATE_DAYS

data["penalty_cost"] = data["invoice_amount"] * PENALTY_PERCENT / 100

# ==============================
# Financial Scores
# ==============================

# Early
data["score_early"] = (
    data["discount_value"] - data["processing_cost"] - data["predicted_risk_loss"]
)

# On-Time
data["score_ontime"] = -data["predicted_risk_loss"] * RELATIONSHIP_REDUCTION

# Late
data["score_late"] = (
    data["cash_holding_value"]
    - data["penalty_cost"]
    - data["predicted_risk_loss"] * LATE_RISK_MULTIPLIER
)

# ==============================
# Optimization (Cash Constraint)
# ==============================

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

# ==============================
# Assign Payment Dates
# ==============================


def get_payment_date(row):
    if row["final_decision"] == "Early":
        return row["due_date"] - pd.Timedelta(days=10)
    elif row["final_decision"] == "On-Time":
        return row["due_date"]
    else:
        return row["due_date"] + pd.Timedelta(days=15)


data["payment_date"] = data.apply(get_payment_date, axis=1)

# ==============================
# Calculate Final Gain
# ==============================

data["ai_gain"] = np.select(
    [
        data["final_decision"] == "Early",
        data["final_decision"] == "On-Time",
        data["final_decision"] == "Late",
    ],
    [data["score_early"], data["score_ontime"], data["score_late"]],
)

total_gain = data["ai_gain"].sum()

# ==============================
# Print Summary
# ==============================

print("\n===== Decision Distribution =====")
print(data["final_decision"].value_counts())

print("\nTotal Cash Used: ₹{:,.2f}".format(cash_used))
print("Total AI Gain: ₹{:,.2f}".format(total_gain))

# ==============================
# Save Output (Final Sheet)
# ==============================

data[
    [
        "supplier_id",
        "invoice_amount",
        "invoice_date",
        "due_date",
        "payment_date",
        "discount_value",
        "processing_cost",
        "cash_holding_value",
        "penalty_cost",
        "predicted_risk_loss",
        "final_decision",
        "ai_gain",
    ]
].to_csv("outputs/final_payment_schedule.csv", index=False)

print("\n✅ Output saved to outputs/final_payment_schedule.csv")
