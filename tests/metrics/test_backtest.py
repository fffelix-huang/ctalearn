from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

import ctalearn.metrics._backtest as backtest_module
from ctalearn.metrics._backtest import Backtest
from ctalearn.metrics._performance_metrics import simulate_trade
from ctalearn.testing.dataframe import assert_df_equal
from tests.metrics.test_performance_metrics import create_df


class TestPnl:
    def test_basic_hold(self) -> None:
        # Scenario: Buy and Hold
        # Prices: 100 -> 110 (10%) -> 121 (10%)
        prices = create_df({"asset": [100, 110, 121]}, freq="1d")
        weights = create_df({"asset": [1.0, 1.0, 1.0]}, freq="1d")

        pnl = Backtest(weights, prices, fee=0.0).pnl
        expected = create_df({"pnl": [0.0, 0.1, 0.1]})

        assert_df_equal(pnl, expected)

    def test_with_fee_and_trading(self) -> None:
        prices = create_df({"asset": [100, 110, 110]}, freq="1d")
        weights = create_df({"asset": [0.5, 1.0, 1.0]}, freq="1d")
        fee = 0.01

        pnl = Backtest(weights, prices, fee=fee).pnl
        expected = create_df({"pnl": [-0.005, 0.04472361809, 0.0]})

        assert_df_equal(pnl, expected)

    def test_mixed_frequency(self) -> None:
        # Weights (2d) vs Prices (1d)
        prices = create_df({"a": [100.0, 101.0, 102.0, 103.0, 104.0]}, freq="1d")
        weights = create_df({"a": [1.0, 0.0, 1.0]}, freq="2d")

        pnl = Backtest(weights, prices, fee=0.0).pnl
        expected = create_df({"pnl": [0.0, 101 / 100 - 1, 102 / 101 - 1, 0.0, 0.0]})

        assert_df_equal(pnl, expected)

    def test_non_dataframe_raises(self) -> None:
        prices = create_df({"asset": [100, 110]}, freq="1d")
        not_a_df: Any = [1.0, 1.0]
        with pytest.raises(TypeError, match="must be ctalearn DataFrame"):
            Backtest(not_a_df, prices)


class TestTurnoverRatio:
    def test_static_turnover(self) -> None:
        prices = create_df({"a": [100, 100, 100]}, freq="1d")
        weights = create_df({"a": [0.5, -0.5, 0.0]}, freq="1d")

        result = Backtest(weights, prices).turnover_ratio
        np.testing.assert_almost_equal(result, (0.5 + 1.0 + 0.5) / 3)

    def test_basic_turnover(self) -> None:
        prices = create_df({"a": [100, 150, 100]}, freq="1d")
        weights = create_df({"a": [0.5, 0.0, 0.5]}, freq="1d")

        result = Backtest(weights, prices).turnover_ratio
        np.testing.assert_almost_equal(result, (0.5 + 0.6 + 0.5) / 3)

    def test_multi_asset_turnover(self) -> None:
        prices = create_df({"a": [100, 100, 100], "b": [100, 150, 100]}, freq="1d")
        weights = create_df({"a": [0.5, -0.5, 0.0], "b": [0.5, 0.0, 0.5]}, freq="1d")

        day_1 = (0.5 + 0.5) / 1
        day_2 = (1.125 + 0.75) / 1.25
        day_3 = (0.625 + 0.625) / 1.25

        result = Backtest(weights, prices).turnover_ratio
        np.testing.assert_almost_equal(result, (day_1 + day_2 + day_3) / 3)


class TestMargin:
    def test_basic(self) -> None:
        prices = create_df({"asset": [100, 110, 121]}, freq="1d")
        weights = create_df({"asset": [1.0, 1.0, 1.0]}, freq="1d")
        result = simulate_trade(weights, prices, fee=0.01, initial_cash=100.0)
        expected = create_df(
            {"nav": [99.0, 108.9, 119.79], "turnover": [100.0, 0.0, 0.0]}
        )
        assert_df_equal(result, expected)

        # Total nav change / total turnover. Backtest runs on 100000 initial
        # cash; nav scales with it: (1.1979 - 1) * 100000 / 100000.
        m = Backtest(weights, prices, fee=0.01).margin
        np.testing.assert_almost_equal(m, 0.1979)

    def test_counts_pnl_while_holding(self) -> None:
        # Buy on day 0, hold, trim on day 5. Gains made while holding (no trade
        # on the previous bar) must count: 29000 nav gain / 101290 traded.
        prices = create_df({"asset": [100, 101, 110, 120, 130, 129]}, freq="1d")
        weights = create_df({"asset": [1.0, 1.0, 1.0, 1.0, 1.0, 0.99]}, freq="1d")

        m = Backtest(weights, prices, fee=0.0).margin
        np.testing.assert_almost_equal(m, 29000.0 / 101290.0)

    def test_no_trades(self) -> None:
        # Zero weights -> never trade -> total turnover 0. Return 0.0 instead of
        # dividing by zero.
        prices = create_df({"asset": [100, 110, 121]}, freq="1d")
        weights = create_df({"asset": [0.0, 0.0, 0.0]}, freq="1d")

        m = Backtest(weights, prices, fee=0.01).margin
        np.testing.assert_almost_equal(m, 0.0)


class TestFitness:
    def test_basic(self) -> None:
        prices = create_df({"asset": [100, 110, 121, 115]}, freq="1d")
        weights = create_df({"asset": [1.0, 1.0, 1.0, 1.0]}, freq="1d")
        result = Backtest(weights, prices, fee=0.0).fitness
        assert isinstance(result, float)
        assert np.isfinite(result)


class TestToDict:
    def test_returns_all_metrics(self) -> None:
        prices = create_df({"asset": [100, 110, 121, 115]}, freq="1d")
        weights = create_df({"asset": [1.0, 1.0, 1.0, 1.0]}, freq="1d")
        result = Backtest(weights, prices, fee=0.0).to_dict()

        assert set(result) == {
            "sharpe",
            "sortino",
            "mdd",
            "annual_return",
            "calmar",
            "turnover_ratio",
            "sr_mdd_ratio",
            "longest_drawdown_duration",
            "winrate",
            "fitness",
            "margin",
            "skewness",
            "kurtosis",
        }
        assert all(isinstance(v, float) for v in result.values())


class TestLazyMetrics:
    @staticmethod
    def _count_sims(fee: float, attrs: list[str]) -> int:
        prices = create_df({"a": [100, 110, 105, 120]}, freq="1d")
        weights = create_df({"a": [1.0, 0.5, 0.0, 1.0]}, freq="1d")
        with patch.object(
            backtest_module, "simulate_trade", wraps=simulate_trade
        ) as sim:
            bt = Backtest(weights, prices, fee=fee)
            for attr in attrs:
                value = getattr(bt, attr)
                if callable(value):
                    value()
                getattr(bt, attr)  # cached: no rerun
            return int(sim.call_count)

    def test_fee_metrics_reuse_one_simulation(self) -> None:
        assert self._count_sims(0.01, ["sharpe", "margin", "mdd"]) == 1

    def test_turnover_ratio_runs_zero_fee_simulation_once(self) -> None:
        assert self._count_sims(0.01, ["turnover_ratio", "fitness"]) == 2

    def test_zero_fee_reuses_main_simulation(self) -> None:
        assert self._count_sims(0.0, ["turnover_ratio", "fitness", "sharpe"]) == 1

    def test_all_metrics_take_two_simulations(self) -> None:
        assert self._count_sims(0.01, ["to_dict"]) == 2


class TestSeries:
    def test_nav_and_turnover_match_simulate_trade(self) -> None:
        prices = create_df({"asset": [100, 110, 121]}, freq="1d")
        weights = create_df({"asset": [1.0, 0.5, 1.0]}, freq="1d")
        bt = Backtest(weights, prices, fee=0.01, initial_cash=100.0)
        sim = simulate_trade(weights, prices, fee=0.01, initial_cash=100.0)
        assert_df_equal(bt.nav, sim.select(sim.time_col, "nav"))
        assert_df_equal(bt.turnover, sim.select(sim.time_col, "turnover"))
        assert bt.pnl.value_col == "pnl"
