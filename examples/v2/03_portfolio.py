"""Portfolio allocation. Model output, not investment advice."""
import numpy as np
import sansqrit as sq

mu = [0.08, 0.12, 0.10, 0.07, 0.15]
rng = np.random.default_rng(0)
A = rng.normal(size=(5, 5)) * 0.1
cov = (A @ A.T + np.diag([0.02, 0.05, 0.03, 0.01, 0.08])).tolist()
assets = ["bonds", "tech", "health", "utilities", "emerging"]

r = sq.functions.portfolio_allocation(expected_returns=mu, covariance=cov, risk_aversion=3, assets=assets)
print(r.summary()); print(r.solution["weights"])

r = sq.functions.portfolio_allocation(expected_returns=mu, covariance=cov, target_return=0.11, max_assets=3,
                                      assets=assets, compare_quantum=True)
print(r.summary()); print("quantum:", r.quantum["verdict"])
