
from pathlib import Path

import pandas as pd

from models.data_loader import load_data
from models.wealth import annual_cashflow


def main():

    dataset, tax_rates, params = load_data()

    records = []

    for _, country in dataset.iterrows():

        cashflow = annual_cashflow(
            country,
            tax_rates,
            params,
            year=0
        )

        records.append({
            "city": country["city"],
            **cashflow
        })

    results = pd.DataFrame(records)

    results = results.sort_values(
        "savings",
        ascending=False
    )

    print("=" * 80)
    print("EXPERIMENT 00: FIRST-YEAR CASH FLOW")
    print("2025 Baseline | Currency: GBP")
    print("=" * 80)

    columns = [
        "city",
        "salary",
        "tax",
        "living_cost",
        "savings"
    ]

    print(
        results[columns]
        .round(2)
        .to_string(index=False)
    )

    output_dir = (
        Path(__file__).resolve().parent
        / "results"
    )

    output_dir.mkdir(exist_ok=True)

    output_path = (
        output_dir / "first_year_cashflow.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
