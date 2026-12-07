
import numpy as np


def progressive_tax(taxable_income, brackets):
    """Calculate tax using progressive tax brackets."""

    taxable_income = max(0.0, taxable_income)

    lower = brackets["lower_bound"].to_numpy()
    upper = brackets["upper_bound"].to_numpy()
    rates = brackets["tax_rate"].to_numpy()

    taxable_amounts = np.maximum(
        0.0,
        np.minimum(taxable_income, upper) - lower
    )

    return float(np.sum(taxable_amounts * rates))


def calculate_income_tax(
    gross_income,
    city,
    tax_allowance,
    tax_rates
):
    """Calculate annual income tax in local currency."""

    if not np.isfinite(gross_income) or gross_income < 0:
        raise ValueError("Invalid gross income")

    brackets = tax_rates.loc[
        tax_rates["city"] == city
    ]

    if brackets.empty:
        raise ValueError(f"Unknown city: {city}")

    allowance = tax_allowance

    # UK: personal allowance taper
    if city == "London":
        reduction = max(
            0.0,
            (gross_income - 100000) / 2
        )

        allowance = max(
            0.0,
            tax_allowance - reduction
        )

    # Calculate taxable income
    taxable_income = max(
        0.0,
        gross_income - allowance
    )

    tax = progressive_tax(
        taxable_income,
        brackets
    )

    # Hong Kong: standard-rate tax ceiling
    if city == "Hong Kong":
        standard_tax = (
            min(gross_income, 5000000) * 0.15
            + max(0.0, gross_income - 5000000) * 0.16
        )

        tax = min(tax, standard_tax)

    return tax
