
from pathlib import Path

import numpy as np
import pandas as pd


# Resolve project root
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def load_data():
    living_costs = pd.read_csv(
        DATA_DIR / "living_costs.csv"
    )

    countries = pd.read_csv(
        DATA_DIR / "countries.csv"
    )

    tax_rates = pd.read_csv(
        DATA_DIR / "tax_rates.csv"
    )

    parameters = pd.read_csv(
        DATA_DIR / "parameters.csv"
    )

    params = parameters.set_index(
        "parameter"
    )["value"].to_dict()

    # Merge country and cost-of-living datasets
    dataset = countries.merge(
        living_costs,
        on=["city", "currency"],
        how="inner",
        validate="one_to_one"
    )

    # London reference index
    london_index = dataset.loc[
        dataset["city"] == "London",
        "combined_index"
    ].iloc[0]

    # Estimate monthly costs in GBP
    dataset["monthly_cost_gbp"] = (
        params["london_monthly_cost"]
        * dataset["combined_index"]
        / london_index
    )

    # Convert costs into local currency
    dataset["monthly_cost_local"] = (
        dataset["monthly_cost_gbp"]
        * dataset["exchange_rate"]
    )

    # Convert starting salary into local currency
    dataset["initial_salary_local"] = (
        params["initial_salary"]
        * dataset["exchange_rate"]
    )

    # Data validation
    assert len(dataset) == 4
    assert not dataset.isnull().any().any()
    assert set(dataset["city"]) == set(tax_rates["city"])
    assert dataset["exchange_rate"].gt(0).all()
    assert dataset["combined_index"].gt(0).all()
    assert tax_rates["tax_rate"].between(0, 1).all()

    # Check continuity of tax brackets
    for city, group in tax_rates.groupby("city"):
        group = group.sort_values("lower_bound")

        lower = group["lower_bound"].to_numpy()
        upper = group["upper_bound"].to_numpy()

        assert lower[0] == 0, city
        assert np.all(upper > lower), city
        assert np.allclose(
            upper[:-1], lower[1:]
        ), city
        assert np.isinf(upper[-1]), city

    return dataset, tax_rates, params


if __name__ == "__main__":
    dataset, tax_rates, params = load_data()

    print("=" * 75)
    print("DATASET VALIDATION PASSED")
    print("=" * 75)

    columns = [
        "city",
        "currency",
        "monthly_cost_gbp",
        "monthly_cost_local",
        "initial_salary_local"
    ]

    print(
        dataset[columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nCities:", len(dataset))
    print("Tax brackets:", len(tax_rates))
    print("Parameters:", len(params))
