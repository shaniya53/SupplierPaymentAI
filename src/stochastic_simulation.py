import pandas as pd
import numpy as np


def simulate_realistic_risk(data, seed=42):
    np.random.seed(seed)

    # Base exposure depends on invoice size and supplier risk
    base_exposure = data["invoice_amount"] * data["supplier_risk_score"]

    # Dependency increases vulnerability
    dependency_multiplier = 1 + (data["supplier_dependency_score"] * 0.15)

    # Economic uncertainty (stochastic shock)
    # Lognormal gives realistic financial skew
    economic_shock = np.random.lognormal(mean=0, sigma=0.4, size=len(data))

    # Probability of disruption increases with risk
    disruption_prob = data["supplier_risk_score"] * 0.6

    disruption_event = np.random.binomial(n=1, p=disruption_prob)

    # Final simulated financial loss
    data["simulated_risk_loss"] = (
        base_exposure * dependency_multiplier * economic_shock * disruption_event * 0.02
    )

    return data
