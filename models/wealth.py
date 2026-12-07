
import numpy as np
import pandas as pd

from models.tax import calculate_income_tax


def annual_cashflow(
    country,
    tax_rates,
    params,
    year
):
    """Calculate annual cash flow in GBP."""

    city = country["city"]
    exchange_rate = country["exchange_rate"]

    # 1. Salary growth
    salary_gbp = (
        params["initial_salary"]
        * (1 + params["salary_growth"]) ** year
    )

    salary_local = salary_gbp * exchange_rate

    # 2. Progressive income tax
    tax_local = calculate_income_tax(
        gross_income=salary_local,
        city=city,
        tax_allowance=country["tax_allowance"],
        tax_rates=tax_rates
    )

    tax_gbp = tax_local / exchange_rate

    # 3. Inflation-adjusted living expenses
    living_cost = (
        country["monthly_cost_gbp"]
        * 12
        * (1 + params["inflation"]) ** year
    )

    # 4. Annual investable cash flow
    net_income = salary_gbp - tax_gbp
    savings = net_income - living_cost

    return {
        "salary": salary_gbp,
        "tax": tax_gbp,
        "effective_tax_rate": (
            tax_gbp / salary_gbp
            if salary_gbp > 0 else 0.0
        ),
        "net_income": net_income,
        "living_cost": living_cost,
        "savings": savings,
        "savings_rate": (
            savings / net_income
            if net_income > 0 else 0.0
        )
    }


def project_wealth(
    country,
    tax_rates,
    params,
    annual_returns=None
):
    """Project wealth using annual investment returns."""

    start_age = int(params["start_age"])
    target_age = int(params["target_age"])
    years = target_age - start_age

    if years <= 0:
        raise ValueError("Invalid simulation period")

    # Default: deterministic investment returns
    if annual_returns is None:
        annual_returns = np.full(
            years,
            params["expected_return"]
        )

    annual_returns = np.asarray(
        annual_returns,
        dtype=float
    )

    if annual_returns.shape != (years,):
        raise ValueError("Invalid return sequence length")

    if (
        not np.isfinite(annual_returns).all()
        or np.any(annual_returns < -1)
    ):
        raise ValueError("Invalid investment returns")

    wealth = params["initial_wealth"]
    records = []

    for year in range(years):

        cashflow = annual_cashflow(
            country,
            tax_rates,
            params,
            year
        )

        opening_wealth = wealth

        investment_return = annual_returns[year]

        investment_gain = (
            opening_wealth * investment_return
        )

        # End-of-year contribution
        wealth = (
            opening_wealth
            + investment_gain
            + cashflow["savings"]
        )

        # Debt is outside the current model scope
        if wealth < 0:
            raise ValueError(
                "Negative wealth: debt model required"
            )

        real_wealth = wealth / (
            (1 + params["inflation"]) ** (year + 1)
        )

        records.append({
            "city": country["city"],
            "year": year + 1,
            "start_age": start_age + year,
            "end_age": start_age + year + 1,
            **cashflow,
            "opening_wealth": opening_wealth,
            "investment_return": investment_return,
            "investment_gain": investment_gain,
            "closing_wealth": wealth,
            "real_wealth": real_wealth
        })

    return pd.DataFrame(records)


def calculate_fire_target(country, params):
    """Estimate the Barista FIRE asset threshold."""

    years = int(
        params["target_age"] - params["start_age"]
    )

    annual_expenses = (
        country["monthly_cost_gbp"]
        * 12
        * (1 + params["inflation"]) ** years
    )

    # Assumed fixed annual net part-time income
    part_time_income = params["part_time_income"]

    income_gap = max(
        0.0,
        annual_expenses - part_time_income
    )

    return income_gap / params["withdrawal_rate"]
