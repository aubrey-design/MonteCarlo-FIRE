
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import binomtest

from models.data_loader import load_data
from models.wealth import (
    project_wealth,
    calculate_fire_target
)

from models.monte_carlo import (
    generate_returns,
    simulate_wealth
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


def main():

    dataset, tax_rates, params = load_data()

    returns = generate_returns(params)

    records = []
    convergence = []

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 9)
    )

    for ax, (_, country) in zip(
        axes.flat, dataset.iterrows()
    ):

        city = country["city"]

        baseline = project_wealth(
            country, tax_rates, params
        )

        deterministic = (
            baseline.iloc[-1]["closing_wealth"]
        )

        paths = simulate_wealth(
            country, tax_rates, params, returns
        )

        final = paths[:, -1]

        target = calculate_fire_target(
            country, params
        )

        p5, p50, p95 = np.percentile(
            final, [5, 50, 95]
        )

        success = int(np.sum(final >= target))
        probability = success / len(final)

        ci = binomtest(
            success, len(final)
        ).proportion_ci(
            confidence_level=0.95,
            method="wilson"
        )

        expected_shortfall = np.maximum(
            target - final, 0
        ).mean()

        records.append({
            "city": city,
            "deterministic": deterministic,
            "deterministic_pass": deterministic >= target,
            "mc_mean": final.mean(),
            "mc_std": final.std(ddof=1),
            "p5": p5,
            "p50": p50,
            "p95": p95,
            "fire_target": target,
            "success_probability": probability,
            "ci_lower": ci.low,
            "ci_upper": ci.high,
            "expected_target_shortfall": expected_shortfall
        })

        # Convergence experiment
        for n in [100, 500, 1000, 5000, 10000]:

            if n <= len(final):

                convergence.append({
                    "city": city,
                    "runs": n,
                    "mean_wealth": final[:n].mean(),
                    "success_probability":
                        (final[:n] >= target).mean()
                })

        # Risk distribution plot
        ages = np.arange(
            int(params["start_age"]),
            int(params["target_age"]) + 1
        )

        lower, median, upper = np.percentile(
            paths, [5, 50, 95], axis=0
        )

        ax.fill_between(
            ages, lower / 1000, upper / 1000,
            alpha=0.22,
            label="P5-P95 interval"
        )

        ax.plot(
            ages, median / 1000,
            label="Monte Carlo median"
        )

        baseline_path = np.insert(
            baseline["closing_wealth"].to_numpy(),
            0, params["initial_wealth"]
        )

        ax.plot(
            ages, baseline_path / 1000,
            linestyle="--",
            label="Deterministic"
        )

        ax.scatter(
            ages[-1], target / 1000,
            marker="x", s=70,
            label="FIRE target"
        )

        ax.set_title(
            f"{city} | Success: {probability:.1%}"
        )

        ax.set_xlabel("Age")
        ax.set_ylabel("Wealth (GBP thousands)")
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)

    summary = pd.DataFrame(records)

    summary.to_csv(
        OUTPUT / "monte_carlo_summary.csv",
        index=False
    )

    pd.DataFrame(convergence).to_csv(
        OUTPUT / "convergence.csv",
        index=False
    )

    fig.suptitle(
        "Deterministic vs Stochastic Wealth Models",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "04_model_comparison.png",
        dpi=300
    )

    plt.close(fig)

    print(summary.round(4).to_string(index=False))
    print("\nMonte Carlo experiment completed.")


if __name__ == "__main__":
    main()
