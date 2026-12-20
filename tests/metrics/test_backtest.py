from typing import Any
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

import ctalearn.metrics._backtest as backtest_module
from ctalearn.metrics._backtest import (
    Backtest,
    _annual_return,
    _calmar_ratio,
    _conditional_value_at_risk,
    _kurtosis,
    _longest_drawdown_duration,
    _max_drawdown,
    _sharpe_ratio,
    _skewness,
    _sortino_ratio,
    _sr_mdd_ratio,
    _value_at_risk,
    _winrate,
)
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


class TestSharpeRatio:
    def test_constant_pnl(self) -> None:
        # Std is 0 -> Sharpe 0
        pnl = create_df({"pnl": [0.01] * 5}, freq="1d")
        np.testing.assert_almost_equal(_sharpe_ratio(pnl), 0.0)

    def test_volatile_pnl(self) -> None:
        # Freq 1d -> Factor 365
        pnl = create_df({"pnl": [-0.01, 0.03]}, freq="1d")
        sr = _sharpe_ratio(pnl)

        mean = 0.01
        std = np.std([-0.01, 0.03], ddof=1)
        expected = (mean / std) * np.sqrt(365.0)
        np.testing.assert_almost_equal(sr, expected)


class TestSortinoRatio:
    def test_basic(self) -> None:
        pnl = create_df({"pnl": [0.01, 0.02, -0.015, -0.008, 0.007]}, freq="1d")
        result = _sortino_ratio(pnl)
        # Downside deviation averages min(r, 0)^2 over ALL bars, not just losers.
        r = np.array([0.01, 0.02, -0.015, -0.008, 0.007])
        downside_std = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
        expected = r.mean() / downside_std * np.sqrt(365.0)
        np.testing.assert_almost_equal(result, expected)

    def test_downside_denominator_is_all_bars(self) -> None:
        # 1 loser in 4 bars: downside_std = sqrt(0.02^2 / 4) = 0.01, not 0.02.
        pnl = create_df({"pnl": [0.02, 0.02, 0.02, -0.02]}, freq="1d")
        result = _sortino_ratio(pnl)
        expected = 0.01 / 0.01 * np.sqrt(365.0)
        np.testing.assert_almost_equal(result, expected)

    def test_no_drawdown(self) -> None:
        pnl = create_df({"pnl": [0.01] * 5})
        result = _sortino_ratio(pnl)
        np.testing.assert_almost_equal(result, 0.0)


class TestMaxDrawdown:
    def test_basic_drawdown(self) -> None:
        # PnL: 0, 1, -0.5, 1.5, -1
        # Cum: 0, 1, 0.5, 2.0, 1.0
        # Peak:0, 1, 1.0, 2.0, 2.0
        # DD:  0, 0, 0.5, 0.0, 1.0
        # MaxDD: 1.0
        pnl = create_df({"pnl": [0.0, 1.0, -0.5, 1.5, -1]}, freq="1d")
        np.testing.assert_almost_equal(_max_drawdown(pnl), 1.0)

    def test_no_drawdown(self) -> None:
        pnl = create_df({"pnl": [0.1, 0.1, 0.1]}, freq="1d")
        np.testing.assert_almost_equal(_max_drawdown(pnl), 0.0)


class TestAnnualReturn:
    def test_annual_return(self) -> None:
        pnl = create_df({"pnl": [0.01, 0.01]}, freq="1d")
        cagr = _annual_return(pnl)
        expected = 1.01**365 - 1
        np.testing.assert_almost_equal(cagr, expected)


class TestCalmarRatio:
    def test_basic_calmar(self) -> None:
        pnl = create_df({"pnl": [0.02, -0.01, 0.02]}, freq="1d")

        calmar = _calmar_ratio(pnl)

        returns = np.array([0.02, -0.01, 0.02])
        ann_ret = np.exp(np.mean(np.log(returns + 1)) * 365.0) - 1
        mdd = 0.01
        np.testing.assert_almost_equal(calmar, ann_ret / mdd)

    def test_zero_mdd(self) -> None:
        pnl = create_df({"pnl": [0.1, 0.1]}, freq="1d")
        np.testing.assert_almost_equal(_calmar_ratio(pnl), 0.0)


class TestSrMddRatio:
    def test_ratio(self) -> None:
        # Just verifies division logic
        pnl = create_df({"pnl": [0.02, -0.01]}, freq="1d")
        sr = _sharpe_ratio(pnl)
        mdd = _max_drawdown(pnl)
        expected = sr / mdd

        result = _sr_mdd_ratio(pnl)
        np.testing.assert_almost_equal(result, expected)

    def test_zero_mdd(self) -> None:
        # No drawdown -> mdd 0 -> guard returns 0.0 instead of dividing.
        pnl = create_df({"pnl": [0.1, 0.1, 0.1]}, freq="1d")
        np.testing.assert_almost_equal(_sr_mdd_ratio(pnl), 0.0)


class TestLongestDrawdownDuration:
    def test_ldd_days(self) -> None:
        # Freq = 1d.
        # PnL sequence creating drawdown of length 2 steps.
        # Cum: 0 -> 1 -> 0.9 -> 0.8 -> 1.1
        # Peaks: 0, 1, 1, 1, 1.1
        # InDD: F, F, T, T, F
        # Max Run: 2 steps.
        # Result should be 2 days.
        pnl = create_df({"pnl": [0.0, 1.0, -0.1, -0.1, 0.3]}, freq="1d")

        ldd = _longest_drawdown_duration(pnl)
        np.testing.assert_almost_equal(ldd, 2.0)

    def test_ldd_seconds(self) -> None:
        # Freq = 1s.
        # Factor = 31536000.
        # Run = 2 steps.
        # Days = (2 / 31536000) * 365.
        # Which is simply: 2 seconds converted to days -> 2 / 86400 days.
        pnl = create_df({"pnl": [0.0, 1.0, -0.1, -0.1, 0.3]}, freq="1s")

        ldd = _longest_drawdown_duration(pnl)
        expected_days = 2 / 86400
        np.testing.assert_almost_equal(ldd, expected_days)

    def test_ldd_zero_factor(self) -> None:
        # factor == 0 (freq unknown) must not divide-by-zero; return 0.0.
        pnl = create_df({"pnl": [0.0, 1.0, -0.1, -0.1, 0.3]}, freq="1d")
        pnl.freq = 0
        assert _longest_drawdown_duration(pnl) == 0.0

    def test_no_drawdown(self) -> None:
        # Monotonic equity -> never in drawdown -> max duration None -> 0.0.
        pnl = create_df({"pnl": [0.1, 0.1, 0.1]}, freq="1d")
        assert _longest_drawdown_duration(pnl) == 0.0


class TestWinrate:
    def test_winrate(self) -> None:
        # >0: 2. !=0: 4. WR=0.5
        pnl = create_df({"pnl": [0.1, -0.1, 0.0, 0.2, -0.2]}, freq="1d")
        np.testing.assert_almost_equal(_winrate(pnl), 0.5)

    def test_no_trades(self) -> None:
        pnl = create_df({"pnl": [0.0, 0.0]}, freq="1d")
        np.testing.assert_almost_equal(_winrate(pnl), 0.0)


class TestValueAtRisk:
    def test_basic(self) -> None:
        log_returns = create_df({"pnl": [0.04, -0.05, 0.02, -0.01]})
        var95 = _value_at_risk(log_returns, alpha=0.95)
        np.testing.assert_almost_equal(var95, -0.044)

    def test_no_drawdown(self) -> None:
        log_returns = create_df({"pnl": [0.04, 0.05, 0.02, 0.01]})
        var95 = _value_at_risk(log_returns, alpha=0.95)
        np.testing.assert_almost_equal(var95, 0.0115)


class TestConditionalValueAtRisk:
    def test_basic(self) -> None:
        log_returns = create_df({"pnl": [0.04, -0.05, 0.02, -0.01]})
        cvar95 = _conditional_value_at_risk(log_returns, alpha=0.95)
        np.testing.assert_almost_equal(cvar95, -0.05)

    def test_no_drawdown(self) -> None:
        log_returns = create_df({"pnl": [0.04, 0.05, 0.02, 0.01]})
        cvar95 = _conditional_value_at_risk(log_returns, alpha=0.95)
        np.testing.assert_almost_equal(cvar95, 0.01)


class TestSkewness:
    def test_basic(self) -> None:
        pnl = create_df({"pnl": [0.01, -0.02, 0.03, -0.01, 0.05]}, freq="1d")
        expected = pnl._df.select(pl.col("pnl").skew()).item()
        np.testing.assert_almost_equal(_skewness(pnl), expected)


class TestKurtosis:
    def test_basic(self) -> None:
        pnl = create_df({"pnl": [0.01, -0.02, 0.03, -0.01, 0.05]}, freq="1d")
        expected = pnl._df.select(pl.col("pnl").kurtosis(fisher=True)).item()
        np.testing.assert_almost_equal(_kurtosis(pnl, fisher=True), expected)


class TestRiskMethods:
    def test_var_and_cvar_use_pnl(self) -> None:
        prices = create_df({"a": [100, 103, 98, 104, 97, 101, 99]}, freq="1d")
        weights = create_df({"a": [1.0, 1.0, 0.5, 1.0, -0.5, 1.0, 1.0]}, freq="1d")
        bt = Backtest(weights, prices, fee=0.001)
        for alpha in (0.8, 0.95):
            assert bt.value_at_risk(alpha) == _value_at_risk(bt.pnl, alpha)
            assert bt.conditional_value_at_risk(alpha) == _conditional_value_at_risk(
                bt.pnl, alpha
            )
