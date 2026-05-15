import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from stochastic_simulation import simulate_realistic_risk

# Load dataset
data = pd.read_csv("data/supplier_payment_dataset.csv")

# Simulate realistic stochastic risk
data = simulate_realistic_risk(data)

# Features for ML
features = [
    "invoice_amount",
    "credit_term_days",
    "early_discount_percent",
    "supplier_risk_score",
    "supplier_dependency_score",
    "available_cash",
]

X = data[features]
y = data["simulated_risk_loss"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train regression model
model = RandomForestRegressor(n_estimators=200, random_state=42)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

print("Risk Loss Prediction MAE:", mae)

# Save predictions back into dataset for optimization step
data["predicted_risk_loss"] = model.predict(X)

data.to_csv("data/risk_enhanced_dataset.csv", index=False)

print("Risk-enhanced dataset saved.")
