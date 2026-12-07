
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from models.data_loader import load_data
from models.wealth import project_wealth
from models.monte_carlo import (
    generate_returns,
    simulate_wealth
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZES = [100, 500, 1000, 5000, 10000]
REPETITIONS = 30

COLORS = {
    "Independent": "#94A3B8",
    "CRN": "#2563EB"
}


def main():

    dataset, tax_rates, params = load_data()

    taipei = dataset.loc[
        dataset["city"] == "Taipei"
    ].iloc[0]

    london = dataset.loc[
        dataset["city"] == "London"
    ].iloc[0]

    # Analytical expected wealth difference
    taipei_expected = project_wealth(
        taipei, tax_rates, params
    ).iloc[-1]["closing_wealth"]

    london_expected = project_wealth(
        london, tax_rates, params
    ).iloc[-1]["closing_wealth"]

    true_difference = (
        taipei_expected - london_expected
    )

    records = []

    # Generate separate reproducible seed pairs
    seed_sequence = np.random.SeedSequence(
        int(params["random_seed"])
    )

    seed_pairs = seed_sequence.spawn(
        REPETITIONS * 2
    )

    for repeat in range(REPETITIONS):

        shared_params = params.copy()
        independent_params = params.copy()

        shared_params["simulation_runs"] = max(
            SAMPLE_SIZES
        )

        independent_params["simulation_runs"] = max(
            SAMPLE_SIZES
        )

        shared_params["random_seed"] = int(
            seed_pairs[repeat * 2]
            .generate_state(1)[0]
        )

        independent_params["random_seed"] = int(
            seed_pairs[repeat * 2 + 1]
            .generate_state(1)[0]
        )

        shared_returns = generate_returns(
            shared_params
        )

        independent_returns = generate_returns(
            independent_params
        )

        # Taipei uses the same paths in both methods
        taipei_final = simulate_wealth(
            taipei,
            tax_rates,
            params,
            shared_returns
        )[:, -1]

        london_crn = simulate_wealth(
            london,
            tax_rates,
            params,
            shared_returns
        )[:, -1]

        london_independent = simulate_wealth(
            london,
            tax_rates,
            params,
            independent_returns
        )[:, -1]

        differences = {
            "Independent":
                taipei_final - london_independent,

            "CRN":
                taipei_final - london_crn
        }

        for method, values in differences.items():

            for n in SAMPLE_SIZES:

                samples = values[:n]

                estimate = samples.mean()

                variance = samples.var(ddof=1)

                standard_error = (
                    samples.std(ddof=1)
                    / np.sqrt(n)
                )

                error = estimate - true_difference

                records.append({
                    "method": method,
                    "repeat": repeat + 1,
                    "seed_shared":
                        shared_params["random_seed"],
                    "seed_independent":
                        independent_params["random_seed"],
                    "sample_size": n,
                    "estimate": estimate,
                    "true_difference": true_difference,
                    "error": error,
                    "squared_error": error ** 2,
                    "variance": variance,
                    "standard_error": standard_error
                })

    raw = pd.DataFrame(records)

    raw.to_csv(
        OUTPUT / "convergence_raw.csv",
        index=False
    )

    summary = (
        raw.groupby(["method", "sample_size"])
        .agg(
            mean_estimate=("estimate", "mean"),
            empirical_bias=("error", "mean"),
            mean_squared_error=(
                "squared_error", "mean"
            ),
            mean_variance=("variance", "mean"),
            mean_standard_error=(
                "standard_error", "mean"
            ),
            empirical_std=("estimate", "std")
        )
        .reset_index()
    )

    summary["rmse"] = np.sqrt(
        summary["mean_squared_error"]
    )

    comparison = summary.pivot(
        index="sample_size",
        columns="method",
        values="mean_variance"
    )

    comparison["variance_reduction_pct"] = (
        1
        - comparison["CRN"]
        / comparison["Independent"]
    ) * 100

    comparison["relative_efficiency"] = (
        comparison["Independent"]
        / comparison["CRN"]
    )

    summary.to_csv(
        OUTPUT / "convergence_summary.csv",
        index=False
    )

    comparison.to_csv(
        OUTPUT / "convergence_comparison.csv"
    )

    # Estimate empirical convergence slopes
    slopes = []

    for method, group in summary.groupby("method"):

        slope, intercept = np.polyfit(
            np.log(group["sample_size"]),
            np.log(group["rmse"]),
            1
        )

        slopes.append({
            "method": method,
            "empirical_slope": slope,
            "theoretical_slope": -0.5
        })

    slopes = pd.DataFrame(slopes)

    slopes.to_csv(
        OUTPUT / "convergence_slopes.csv",
        index=False
    )

    # Print experiment results
    print("=" * 80)
    print("EXPERIMENT 04: CONVERGENCE ANALYSIS")
    print("=" * 80)

    print(
        f"\nAnalytical expected difference: "
        f"GBP {true_difference:,.2f}"
    )

    print(f"Repetitions: {REPETITIONS}")
    print(f"Total estimates: {len(raw)}")

    print("\n[CONVERGENCE SUMMARY]")

    print(
        summary[[
            "method",
            "sample_size",
            "mean_estimate",
            "rmse",
            "mean_standard_error"
        ]].round(2).to_string(index=False)
    )

    print("\n[VARIANCE REDUCTION]")

    print(comparison.round(4).to_string())

    print("\n[CONVERGENCE SLOPES]")

    print(slopes.round(4).to_string(index=False))

    plot_convergence(summary)
    plot_efficiency(comparison)

    print("\nExperiment 04 completed successfully.")


def plot_convergence(summary):

    fig, ax = plt.subplots(figsize=(10, 6))

    for method, group in summary.groupby("method"):

        group = group.sort_values("sample_size")

        ax.loglog(
            group["sample_size"],
            group["rmse"],
            marker="o",
            linewidth=2.5,
            color=COLORS[method],
            label=method
        )

    # Theoretical O(N^-0.5) reference line
    independent = summary.loc[
        summary["method"] == "Independent"
    ].sort_values("sample_size")

    n = np.array(SAMPLE_SIZES)

    reference = (
        independent.iloc[0]["rmse"]
        * np.sqrt(n[0] / n)
    )

    ax.loglog(
        n,
        reference,
        linestyle="--",
        color="#D97706",
        label="Theoretical O(N^-0.5)"
    )

    ax.set_title(
        "Monte Carlo Convergence Analysis",
        fontsize=17,
        fontweight="bold",
        loc="left"
    )

    ax.set_xlabel("Number of Samples (log scale)")
    ax.set_ylabel("RMSE (GBP, log scale)")

    ax.grid(
        True,
        which="both",
        alpha=0.15
    )

    ax.legend(frameon=False)

    fig.text(
        0.1,
        0.015,
        f"{REPETITIONS} repeated experiments | "
        "Identical financial model parameters",
        fontsize=9,
        color="#64748B"
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(
        FIGURES / "06_convergence_analysis.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_efficiency(comparison):

    fig, ax = plt.subplots(figsize=(10, 5))

    values = comparison["variance_reduction_pct"]

    bars = ax.bar(
        comparison.index.astype(str),
        values,
        color="#2563EB",
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    ax.axhline(
        values.mean(),
        color="#D97706",
        linestyle="--",
        label=f"Mean: {values.mean():.2f}%"
    )

    ax.set_ylim(
        min(0, values.min() - 5),
        max(100, values.max() + 5)
    )

    ax.set_title(
        "CRN Variance Reduction Across Sample Sizes",
        fontsize=16,
        fontweight="bold",
        loc="left"
    )

    ax.set_xlabel("Number of Samples")
    ax.set_ylabel("Variance Reduction (%)")

    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "07_crn_robustness.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


if __name__ == "__main__":
    main()
