from functools import cached_property

import numpy as np
import polars as pl

from ctalearn.core.dataframe import DataFrame
from ctalearn.metrics._performance_metrics import (
    annual_return,
    calmar_ratio,
    kurtosis,
    longest_drawdown_duration,
    max_drawdown,
    sharpe_ratio,
    simulate_trade,
    skewness,
    sortino_ratio,
    sr_mdd_ratio,
    winrate,
)


class Backtest:
    """
    Backtest a weight panel once and expose its series and performance metrics.

    ``simulate_trade`` runs once in ``__init__``. Every metric is computed on
    first access and cached, so reading only ``fitness`` does not pay for the
    rest. ``turnover_ratio`` (and ``fitness``, which uses it) runs one extra
    zero-fee simulation, on first access, unless ``fee`` is already 0.

    Parameters
    ----------
    weights : DataFrame
        Target portfolio weights per bar (see ``simulate_trade``).
    prices : DataFrame
        Asset prices per bar.
    fee : float, default=0.0006
        Proportional fee per dollar traded.
    initial_cash : float, default=100000.0
        Starting cash.

    Attributes
    ----------
    nav : DataFrame
        Portfolio value per price bar (single series ``nav``).
    turnover : DataFrame
        Dollars traded per price bar (single series ``turnover``).
    pnl : DataFrame
        Simple return per bar, ``nav / previous nav - 1``; the first bar is
        measured against ``initial_cash`` (single series ``pnl``).

    Raises
    ------
    TypeError
        If `weights` or `prices` is not a DataFrame.
    ValueError
        If `weights` is empty or shares no asset columns with `prices`.
    """

    def __init__(
        self,
        weights: DataFrame,
        prices: DataFrame,
        fee: float = 0.0006,
        initial_cash: float = 100000.0,
    ) -> None:
        self.weights = weights
        self.prices = prices
        self.fee = fee
        self.initial_cash = initial_cash

        result = simulate_trade(weights, prices, fee, initial_cash)
        self._result = result  # nav + turnover; reused by zero-fee metrics if fee == 0
        time_col = prices.time_col
        nav = pl.col("nav")
        self.nav = result.select(pl.col(time_col), nav)
        self.turnover = result.select(pl.col(time_col), pl.col("turnover"))
        self.pnl = result.select(
            pl.col(time_col),
            (nav / nav.shift(1).fill_null(initial_cash) - 1.0).alias("pnl"),
        )

    @cached_property
    def sharpe(self) -> float:
        """Annualized Sharpe ratio of `pnl` (see ``sharpe_ratio``)."""
        return sharpe_ratio(self.pnl)

    @cached_property
    def sortino(self) -> float:
        """Annualized Sortino ratio of `pnl` (see ``sortino_ratio``)."""
        return sortino_ratio(self.pnl)

    @cached_property
    def mdd(self) -> float:
        """Maximum drawdown of `pnl` (see ``max_drawdown``)."""
        return max_drawdown(self.pnl)

    @cached_property
    def annual_return(self) -> float:
        """Compound annual growth rate of `pnl` (see ``annual_return``)."""
        return annual_return(self.pnl)

    @cached_property
    def calmar(self) -> float:
        """Annual return / max drawdown (see ``calmar_ratio``)."""
        return calmar_ratio(self.pnl)

    @cached_property
    def sr_mdd_ratio(self) -> float:
        """Sharpe / max drawdown (see ``sr_mdd_ratio``)."""
        return sr_mdd_ratio(self.pnl)

    @cached_property
    def longest_drawdown_duration(self) -> float:
        """Longest drawdown in days (see ``longest_drawdown_duration``)."""
        return longest_drawdown_duration(self.pnl)

    @cached_property
    def winrate(self) -> float:
        """Share of winning bars among non-flat bars (see ``winrate``)."""
        return winrate(self.pnl)

    @cached_property
    def skewness(self) -> float:
        """Skewness of `pnl` (see ``skewness``)."""
        return skewness(self.pnl)

    @cached_property
    def kurtosis(self) -> float:
        """Excess (Fisher) kurtosis of `pnl` (see ``kurtosis``)."""
        return kurtosis(self.pnl, fisher=True)

    @cached_property
    def turnover_ratio(self) -> float:
        """
        Mean per-bar ``dollars traded / nav``.

        Measured on a zero-fee simulation so the ratio reflects the strategy's
        trading alone, independent of `fee`.
        """
        zero_fee = (
            self._result
            if self.fee == 0
            else simulate_trade(self.weights, self.prices, 0.0, self.initial_cash)
        )
        ratio = (zero_fee._df["turnover"] / zero_fee._df["nav"]).fill_nan(0.0)
        mean_val = ratio.mean()
        assert mean_val is None or isinstance(mean_val, (int, float))
        return float(mean_val) if mean_val is not None else 0.0

    @cached_property
    def margin(self) -> float:
        """
        Average gain or loss per dollar traded.

        Total nav change (final nav - initial cash, fees included) divided by
        total dollars traded. 0.0 when nothing is traded.
        """
        total_turnover = self.turnover._df["turnover"].sum()
        if total_turnover == 0:
            return 0.0
        total_pnl = self.nav._df["nav"][-1] - self.initial_cash
        return float(total_pnl / total_turnover)

    @cached_property
    def fitness(self) -> float:
        """``sharpe * sqrt(|annual_return| / max(turnover_ratio, 0.125))``."""
        return float(
            self.sharpe
            * np.sqrt(abs(self.annual_return) / max(self.turnover_ratio, 0.125))
        )

    def to_dict(self) -> dict[str, float]:
        """All metrics by name, e.g. for printing or saving a report."""
        return {
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "mdd": self.mdd,
            "annual_return": self.annual_return,
            "calmar": self.calmar,
            "turnover_ratio": self.turnover_ratio,
            "sr_mdd_ratio": self.sr_mdd_ratio,
            "longest_drawdown_duration": self.longest_drawdown_duration,
            "winrate": self.winrate,
            "fitness": self.fitness,
            "margin": self.margin,
            "skewness": self.skewness,
            "kurtosis": self.kurtosis,
        }
