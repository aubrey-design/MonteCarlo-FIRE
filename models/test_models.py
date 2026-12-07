
import unittest

import numpy as np

from models.data_loader import load_data
from models.tax import calculate_income_tax
from models.wealth import (
    annual_cashflow,
    project_wealth,
    calculate_fire_target
)


class TestFinancialModels(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        (
            cls.dataset,
            cls.tax_rates,
            cls.params
        ) = load_data()

    def get_country(self, city):
        return self.dataset.loc[
            self.dataset["city"] == city
        ].iloc[0]

    def tax(self, city, salary):
        country = self.get_country(city)

        return calculate_income_tax(
            salary,
            city,
            country["tax_allowance"],
            self.tax_rates
        )

    def test_01_zero_income(self):
        for city in self.dataset["city"]:
            self.assertEqual(
                self.tax(city, 0),
                0
            )

    def test_02_london_standard_tax(self):
        self.assertAlmostEqual(
            self.tax("London", 80000),
            19432,
            places=2
        )

    def test_03_london_allowance_boundary(self):
        self.assertEqual(
            self.tax("London", 12570),
            0
        )

    def test_04_london_allowance_taper(self):
        self.assertAlmostEqual(
            self.tax("London", 110000),
            33432,
            places=2
        )

    def test_05_hong_kong_progressive_tax(self):
        self.assertAlmostEqual(
            self.tax("Hong Kong", 822400),
            99368,
            places=2
        )

    def test_06_hong_kong_standard_rate(self):
        self.assertAlmostEqual(
            self.tax("Hong Kong", 6000000),
            910000,
            places=2
        )

    def test_07_singapore_income_tax(self):
        self.assertAlmostEqual(
            self.tax("Singapore", 137600),
            10440,
            places=2
        )

    def test_08_taipei_income_tax(self):
        self.assertAlmostEqual(
            self.tax("Taipei", 3283200),
            437460,
            places=2
        )

    def test_09_london_first_year_cashflow(self):
        result = annual_cashflow(
            self.get_country("London"),
            self.tax_rates,
            self.params,
            0
        )

        self.assertAlmostEqual(
            result["savings"],
            26968,
            places=2
        )

    def test_10_projection_length(self):
        result = project_wealth(
            self.get_country("London"),
            self.tax_rates,
            self.params
        )

        self.assertEqual(len(result), 11)
        self.assertEqual(
            result.iloc[-1]["end_age"],
            35
        )

    def test_11_zero_return_invariant(self):
        result = project_wealth(
            self.get_country("London"),
            self.tax_rates,
            self.params,
            annual_returns=np.zeros(11)
        )

        expected = (
            self.params["initial_wealth"]
            + result["savings"].sum()
        )

        self.assertAlmostEqual(
            result.iloc[-1]["closing_wealth"],
            expected,
            places=2
        )

    def test_12_fire_target_positive(self):
        for _, country in self.dataset.iterrows():

            target = calculate_fire_target(
                country,
                self.params
            )

            self.assertGreaterEqual(target, 0)

    def test_13_invalid_return(self):
        with self.assertRaises(ValueError):
            project_wealth(
                self.get_country("London"),
                self.tax_rates,
                self.params,
                annual_returns=np.full(11, -1.5)
            )


if __name__ == "__main__":
    unittest.main()
