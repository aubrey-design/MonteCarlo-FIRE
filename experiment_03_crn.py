
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from models.data_loader import load_data
from models.monte_carlo import (
    generate_returns,
    simulate_wealth
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
FIGURES = OUTPUT / "figures"


def main():

    dataset, tax_rates, params = load_data()

    taipei = dataset.loc[
        dataset["city"] == "Taipei"
    ].iloc[0]

    london = dataset.loc[
        dataset["city"] == "London"
    ].iloc[0]

    # Experiment A: Common Random Numbers
    shared_returns = generate_returns(params)

    taipei_crn = simulate_wealth(
        taipei, tax_rates, params, shared_returns
    )[:, -1]

    london_crn = simulate_wealth(
        london, tax_rates, params, shared_returns
    )[:, -1]

    difference_crn = taipei_crn - london_crn

    # Experiment B: Independent Random Numbers
    independent_params = params.copy()
    independent_params["random_seed"] += 1

    independent_returns = generate_returns(
        independent_params
    )

    taipei_independent = taipei_crn.copy()

    london_independent = simulate_wealth(
        london,
        tax_rates,
        params,
        independent_returns
    )[:, -1]

    difference_independent = (
        taipei_independent - london_independent
    )

    # Statistical evaluation
    var_crn = np.var(
        difference_crn, ddof=1
    )

    var_independent = np.var(
        difference_independent, ddof=1
    )

    reduction = (
        1 - var_crn / var_independent
    ) * 100

    results = pd.DataFrame([
        {
            "method": "Independent",
            "mean_difference":
                difference_independent.mean(),
            "variance": var_independent,
            "std": difference_independent.std(ddof=1),
            "correlation": np.corrcoef(
                taipei_independent,
                london_independent
            )[0, 1]
        },
        {
            "method": "CRN",
            "mean_difference":
                difference_crn.mean(),
            "variance": var_crn,
            "std": difference_crn.std(ddof=1),
            "correlation": np.corrcoef(
                taipei_crn, london_crn
            )[0, 1]
        }
    ])

    results["standard_error"] = (
        results["std"]
        / np.sqrt(len(difference_crn))
    )

    results.to_csv(
        OUTPUT / "crn_analysis.csv",
        index=False
    )

    print(results.round(4).to_string(index=False))

    print(
        f"\nVariance reduction: {reduction:.2f}%"
    )

    # Visualization
    plt.figure(figsize=(10, 6))

    bins = np.histogram_bin_edges(
        np.concatenate([
            difference_independent,
            difference_crn
        ]) / 1000,
        bins=60
    )

    plt.hist(
        difference_independent / 1000,
        bins=bins,
        alpha=0.5,
        density=True,
        label="Independent Random Numbers"
    )

    plt.hist(
        difference_crn / 1000,
        bins=bins,
        alpha=0.6,
        density=True,
        label="Common Random Numbers"
    )

    plt.title(
        "Variance Reduction Using CRN\n"
        f"Variance reduction: {reduction:.2f}%"
    )

    plt.xlabel("Taipei - London Wealth (GBP thousands)")
    plt.ylabel("Probability Density")

    plt.legend()
    plt.grid(alpha=0.15)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "05_crn_variance_reduction.png",
        dpi=300
    )

    plt.close()


if __name__ == "__main__":
    main()
