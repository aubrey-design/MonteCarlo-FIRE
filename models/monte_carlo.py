
import numpy as np

from models.wealth import annual_cashflow


def generate_returns(params):

    years = int(
        params["target_age"] - params["start_age"]
    )

    runs = int(params["simulation_runs"])

    mean = params["expected_return"]
    volatility = params["return_volatility"]

    # Arithmetic moments to lognormal parameters
    sigma2 = np.log1p(
        (volatility / (1 + mean)) ** 2
    )

    mu = np.log1p(mean) - sigma2 / 2
    sigma = np.sqrt(sigma2)

    rng = np.random.default_rng(
        int(params["random_seed"])
    )

    return np.expm1(
        rng.normal(mu, sigma, size=(runs, years))
    )


def simulate_wealth(
    country, tax_rates, params, returns
):

    runs, years = returns.shape

    cashflows = np.array([
        annual_cashflow(
            country, tax_rates, params, year
        )["savings"]
        for year in range(years)
    ])

    paths = np.zeros((runs, years + 1))

    paths[:, 0] = params["initial_wealth"]

    # Vectorized simulation across all paths
    for year in range(years):

        paths[:, year + 1] = (
            paths[:, year] * (1 + returns[:, year])
            + cashflows[year]
        )

        if np.any(paths[:, year + 1] < 0):
            raise ValueError(
                "Negative wealth: debt model required"
            )

    return paths
