from typing import Any

import numpy as np
import polars as pl
import pytest

from ctalearn.core.dataframe import DataFrame
from ctalearn.metrics._simulate import simulate_trade
from ctalearn.testing.dataframe import assert_df_equal
from tests.metrics.helpers import create_df


class TestSimulateTrade:
    def test_non_dataframe_raises(self) -> None:
        prices = create_df({"asset": [100, 110]}, freq="1d")
        not_a_df: Any = [1.0, 1.0]
        with pytest.raises(TypeError):
            simulate_trade(not_a_df, prices, fee=0.0, initial_cash=100.0)

    def test_basic(self) -> None:
        prices = create_df({"asset": [100, 110, 121]}, freq="1d")
        weights = create_df({"asset": [1.0, 1.0, 1.0]}, freq="1d")
        result = simulate_trade(weights, prices, fee=0.01, initial_cash=100.0)
        expected = create_df(
            {"nav": [99.0, 108.9, 119.79], "turnover": [100.0, 0.0, 0.0]}
        )
        assert_df_equal(result, expected)

    def test_not_aligned(self) -> None:
        prices = create_df({"asset": [100, 110, 121]}, freq="2d")
        weights = create_df({"asset": [0.1, 0.2, 0.3, 0.4, 0.5]}, freq="1d")
        result = simulate_trade(weights, prices, fee=0.0, initial_cash=100.0)
        expected = create_df(
            {"nav": [100.0, 101.0, 104.03], "turnover": [10.0, 19.3, 18.685]}, freq="2d"
        )
        assert_df_equal(result, expected)

    def test_different_length(self) -> None:
        prices = create_df({"asset": [100, 110, 121, 110, 100]}, freq="2d")
        weights = create_df({"asset": [0.1, 0.2, 0.3, 0.4, 0.5]}, freq="1d")
        result = simulate_trade(weights, prices, fee=0.0, initial_cash=100.0)
        expected = create_df(
            {"nav": [100.0, 101.0, 104.03], "turnover": [10.0, 19.3, 18.685]}, freq="2d"
        )
        assert_df_equal(result, expected)

    def test_weight_rebalance(self) -> None:
        prices = create_df({"asset": [100, 120, 108]}, freq="1d")
        weights = create_df({"asset": [0.5, 0.0]}, freq="2d")
        result = simulate_trade(weights, prices, fee=0.0, initial_cash=100.0)
        expected = create_df(
            {"nav": [100.0, 110.0, 104.5], "turnover": [50.0, 5.0, 49.5]}
        )
        assert_df_equal(result, expected)

    def test_weight_rebalance_with_fee(self) -> None:
        prices = create_df({"asset": [100, 120, 108]}, freq="1d")
        weights = create_df({"asset": [0.5, 0.0]}, freq="2d")
        result = simulate_trade(weights, prices, fee=0.01, initial_cash=100.0)
        expected = create_df(
            {"nav": [99.5, 109.353, 103.3907], "turnover": [50.0, 4.7, 49.23]},
            freq="1d",
        )
        assert_df_equal(result, expected)

    def test_multi_asset(self) -> None:
        prices = create_df({"a": [100, 110, 121], "b": [100, 90, 81]}, freq="1d")
        weights = create_df({"a": [0.5, 0.5, 0.5], "b": [0.5, 0.5, 0.5]}, freq="1d")
        result = simulate_trade(weights, prices, fee=0.0, initial_cash=100.0)
        expected = create_df(
            {"nav": [100.0, 100.0, 100.0], "turnover": [100.0, 10.0, 10.0]}, freq="1d"
        )
        assert_df_equal(result, expected)

    def test_complex(self) -> None:
        prices = create_df(
            {"a": [100, 102, 101, 104, 99], "b": [30, 29, 28, 31, 30]}, freq="1d"
        )
        weights = create_df(
            {"a": [0.2, 0.25, 0.3, 0.3, 0.3], "b": [-0.1, -0.1, 0.2, 0.2, 0.0]},
            freq="1d",
        )
        result = simulate_trade(weights, prices, fee=0.0005, initial_cash=100.0)
        expected = create_df(
            {
                "nav": [99.985, 100.71553589, 100.79840401, 103.8546513, 101.67622768],
                "turnover": [30.0, 5.19488, 35.2022082, 1.55211594, 20.94835534],
            },
            freq="1d",
        )
        assert_df_equal(result, expected)

    def test_missing_price_marks_at_last_price(self) -> None:
        # a has no price on day 2: hold it at its last price (110), not at 0,
        # and don't rebalance b against a NAV that dropped by a's value.
        prices = create_df({"a": [100, 110, None, 121], "b": [50, 50, 50, 50]})
        weights = create_df({"a": [0.5] * 4, "b": [0.5] * 4})
        result = simulate_trade(weights, prices, fee=0.0, initial_cash=1000.0)
        expected = create_df(
            {
                "nav": [1000.0, 1050.0, 1050.0, 1102.5],
                "turnover": [1000.0, 50.0, 0.0, 52.5],
            }
        )
        assert_df_equal(result, expected)

    def test_missing_price_charges_no_extra_fee(self) -> None:
        # Flat prices: a gap must not trigger a sell-then-rebuy round trip.
        prices = create_df({"a": [100, 100, None, 100, 100], "b": [50] * 5})
        weights = create_df({"a": [0.5] * 5, "b": [0.5] * 5})
        result = simulate_trade(weights, prices, fee=0.01, initial_cash=1000.0)
        expected = create_df(
            {"nav": [990.0] * 5, "turnover": [1000.0, 0.0, 0.0, 0.0, 0.0]}
        )
        assert_df_equal(result, expected)

    def test_unpriced_asset_not_traded_until_first_price(self) -> None:
        # a has no price yet: its target share of capital stays in cash.
        prices = create_df({"a": [None, None, 100, 100], "b": [50] * 4})
        weights = create_df({"a": [0.5] * 4, "b": [0.5] * 4})
        result = simulate_trade(weights, prices, fee=0.0, initial_cash=1000.0)
        expected = create_df(
            {"nav": [1000.0] * 4, "turnover": [500.0, 0.0, 500.0, 0.0]}
        )
        assert_df_equal(result, expected)

    def test_empty_weights_raises(self) -> None:
        prices = create_df({"asset": [100, 110]}, freq="1d")
        weights = DataFrame(
            pl.DataFrame(schema={"ts": pl.Datetime, "asset": pl.Float64}),
            "ts",
            freq=86400,
            _skip_validate=True,
        )
        with pytest.raises(ValueError, match="Weights DataFrame is empty"):
            simulate_trade(weights, prices, fee=0.0, initial_cash=100.0)

    def test_no_common_columns_raises(self) -> None:
        prices = create_df({"price_only": [100, 110]}, freq="1d")
        weights = create_df({"weight_only": [1.0, 1.0]}, freq="1d")
        with pytest.raises(ValueError, match="No common asset columns"):
            simulate_trade(weights, prices, fee=0.0, initial_cash=100.0)

    @pytest.mark.benchmark(group="simulate_trade", min_rounds=100, disable_gc=True)
    def test_benchmark_500000(self, benchmark: Any) -> None:
        np.random.seed(42)
        prices = create_df(
            {
                "a": np.random.uniform(low=1, high=1000, size=500000),
                "b": np.random.uniform(low=1, high=10000, size=500000),
            }
        )
        weights = create_df(
            {
                "a": np.random.uniform(low=0, high=0.5, size=500000),
                "b": np.random.uniform(low=0, high=0.5, size=500000),
            }
        )
        _ = benchmark(
            simulate_trade,
            weights,
            prices,
            fee=0.0005,
            initial_cash=1000.0,
        )
