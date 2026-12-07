
from pathlib import Path
from time import perf_counter
import platform

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from models.data_loader import load_data
from models.wealth import annual_cashflow
from models.monte_carlo import generate_returns


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZES = [
    100, 1000, 10000, 50000, 100000
]

REPETITIONS = 5


def simulate_python_loop(
    returns, cashflows, initial_wealth
):

    runs, years = returns.shape

    paths = np.empty((runs, years + 1))
    paths[:, 0] = initial_wealth

    for run in range(runs):

        for year in range(years):

            paths[run, year + 1] = (
                paths[run, year]
                * (1 + returns[run, year])
                + cashflows[year]
            )

    return paths


def simulate_vectorized(
    returns, cashflows, initial_wealth
):

    runs, years = returns.shape

    paths = np.empty((runs, years + 1))
    paths[:, 0] = initial_wealth

    for year in range(years):

        paths[:, year + 1] = (
            paths[:, year]
            * (1 + returns[:, year])
            + cashflows[year]
        )

    return paths


def benchmark(function, *args):

    durations = []

    for _ in range(REPETITIONS):

        start = perf_counter()

        result = function(*args)

        elapsed = perf_counter() - start

        durations.append(elapsed)

        del result

    return float(np.median(durations))


def main():

    dataset, tax_rates, params = load_data()

    country = dataset.loc[
        dataset["city"] == "Taipei"
    ].iloc[0]

    years = int(
        params["target_age"]
        - params["start_age"]
    )

    cashflows = np.array([
        annual_cashflow(
            country,
            tax_rates,
            params,
            year
        )["savings"]

        for year in range(years)
    ])

    initial_wealth = params["initial_wealth"]

    records = []

    # Prepare identical random inputs
    benchmark_params = params.copy()

    benchmark_params["simulation_runs"] = max(
        SAMPLE_SIZES
    )

    all_returns = generate_returns(
        benchmark_params
    )

    print("=" * 80)
    print("EXPERIMENT 05: VECTORIZATION BENCHMARK")
    print("=" * 80)

    print("OS:", platform.platform())
    print("CPU:", platform.processor())
    print("Python:", platform.python_version())
    print("NumPy:", np.__version__)

    # Warm-up
    for function in [
        simulate_python_loop,
        simulate_vectorized
    ]:

        function(
            all_returns[:100],
            cashflows,
            initial_wealth
        )

    for n in SAMPLE_SIZES:

        returns = all_returns[:n]

        loop_result = simulate_python_loop(
            returns,
            cashflows,
            initial_wealth
        )

        vectorized_result = simulate_vectorized(
            returns,
            cashflows,
            initial_wealth
        )

        # Numerical correctness validation
        equivalent = np.allclose(
            loop_result,
            vectorized_result,
            rtol=1e-12,
            atol=1e-8
        )

        max_error = np.max(
            np.abs(
                loop_result - vectorized_result
            )
        )

        assert equivalent, (
            "Numerical results do not match"
        )

        del loop_result, vectorized_result

        loop_time = benchmark(
            simulate_python_loop,
            returns,
            cashflows,
            initial_wealth
        )

        vectorized_time = benchmark(
            simulate_vectorized,
            returns,
            cashflows,
            initial_wealth
        )

        speedup = loop_time / vectorized_time

        records.append({
            "sample_size": n,
            "python_loop_ms": loop_time * 1000,
            "numpy_vectorized_ms":
                vectorized_time * 1000,
            "speedup": speedup,
            "time_reduction_pct": (
                1 - vectorized_time / loop_time
            ) * 100,
            "max_absolute_error": max_error,
            "numerically_equivalent": equivalent
        })

    results = pd.DataFrame(records)

    results.to_csv(
        OUTPUT / "benchmark_results.csv",
        index=False
    )

    print("\n[BENCHMARK RESULTS]")

    print(
        results.round(6).to_string(index=False)
    )

    plot_benchmark(results)

    print("\nExperiment 05 completed successfully.")


def plot_benchmark(results):

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.loglog(
        results["sample_size"],
        results["python_loop_ms"],
        marker="o",
        linewidth=2.5,
        color="#94A3B8",
        label="Python Nested Loop"
    )

    ax.loglog(
        results["sample_size"],
        results["numpy_vectorized_ms"],
        marker="o",
        linewidth=2.5,
        color="#2563EB",
        label="NumPy Vectorization"
    )

    ax.set_title(
        "Computational Performance Benchmark",
        fontsize=17,
        fontweight="bold",
        loc="left"
    )

    ax.set_xlabel(
        "Number of Simulation Paths"
    )

    ax.set_ylabel(
        "Median Execution Time (ms)"
    )

    ax.grid(
        True,
        which="both",
        alpha=0.15
    )

    ax.legend(frameon=False)

    fig.text(
        0.1, 0.015,
        "Identical inputs | 5 repetitions | "
        "Numerical equivalence verified",
        fontsize=9,
        color="#64748B"
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(
        FIGURES / "08_vectorization_benchmark.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


if __name__ == "__main__":
    main()
