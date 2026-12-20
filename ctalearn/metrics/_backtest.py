from functools import cached_property

import numpy as np
import polars as pl

from ctalearn.core.dataframe import DataFrame
from ctalearn.metrics._simulate import simulate_trade

SECONDS_PER_YEAR = 365 * 24 * 60 * 60


def _get_annualize_factor(df: DataFrame) -> float:
    """Helper to calculate annualization factor from DataFrame frequency."""
    if df.freq is None or df.freq == 0:
        return 0.0
    return SECONDS_PER_YEAR / df.freq


def _sharpe_ratio(pnl: DataFrame) -> float:
    """
    Calculate the Sharpe ratio.
    Mean(PnL) / Std(PnL) * sqrt(AnnualizeFactor)
    """
    pnl = pnl.copy()

    factor = _get_annualize_factor(pnl)
    target = pl.exclude(pnl.time_col)

    stats = pnl._df.select(mean=target.mean(), std=target.std(ddof=1)).to_dict(
        as_series=False
    )

    mean_val = stats["mean"][0]
    std_val = stats["std"][0]

    if std_val is None or std_val == 0:
        return 0.0

    return float((mean_val / std_val) * np.sqrt(factor))


def _sortino_ratio(pnl: DataFrame) -> float:
    """
    Calculate the Sortino ratio.
    Mean(PnL) / DownsideDev(PnL) * sqrt(AnnualizeFactor), where
    DownsideDev = sqrt(mean(min(PnL, 0)^2)) over all bars (Sortino & Price),
    not only the losing ones.
    """
    pnl = pnl.copy()
    factor = _get_annualize_factor(pnl)
    col = pl.col(pnl.value_col)

    mean = pnl.select(col.mean()).item()

    downside_std = pnl.select(col.clip(upper_bound=0.0).pow(2).mean().sqrt()).item()

    if downside_std is None or downside_std == 0:
        return 0.0

    return float((mean / downside_std) * np.sqrt(factor))


def _max_drawdown(pnl: DataFrame) -> float:
    """
    Calculate the maximum drawdown as a positive fraction.
    max((peak - nav) / peak), nav = CumProd(1 + pnl), peak = CumMax(nav)
    """
    pnl = pnl.copy()

    target = pl.exclude(pnl.time_col)

    res = (
        pnl._df.select(
            pl.col(pnl.time_col),
            (target + 1.0).cum_prod().alias("cum"),
        )
        .select(pl.col("cum"), pl.col("cum").cum_max().alias("peak"))
        .select(((pl.col("peak") - pl.col("cum")) / pl.col("peak")).max().alias("mdd"))
    )

    mdd = res["mdd"][0]
    return float(mdd) if mdd is not None else 0.0


def _annual_return(pnl: DataFrame) -> float:
    """
    Calculate Compound Annual Growth Rate (CAGR).
    Formula: (1 + GeoMean)^N - 1
    Which is equivalent to: exp(mean(log(1 + r)) * N) - 1
    """
    pnl = pnl.copy()

    factor = _get_annualize_factor(pnl)
    ann_ret = pnl._df.select(
        (pl.exclude(pnl.time_col) + 1.0).log().mean().mul(factor).exp() - 1
    ).item()

    return float(ann_ret) if ann_ret is not None else 0.0


def _calmar_ratio(pnl: DataFrame) -> float:
    """
    Annual Return / Max Drawdown.
    """
    pnl = pnl.copy()

    ann_ret = _annual_return(pnl)
    mdd = _max_drawdown(pnl)

    if mdd == 0:
        return 0.0
    return ann_ret / mdd


def _value_at_risk(pnl: DataFrame, alpha: float = 0.95) -> float:
    """
    Calculate Value at Risk (VaR).

    Parameters
    ----------
    pnl : DataFrame
        Per-bar simple returns (single series).
    alpha : float, default=0.95
        Confidence level (e.g., 0.95 means we look at the worst 5%).

    Returns
    -------
    float
        The threshold value (negative float).
        E.g., -0.02 means the worst 5% losses exceed -2%.
    """
    quantile_level = 1 - alpha
    var = pnl.select(
        pl.col(pnl.value_col).quantile(quantile_level, interpolation="linear")
    ).item()

    return float(var) if var is not None else 0.0


def _conditional_value_at_risk(pnl: DataFrame, alpha: float = 0.95) -> float:
    """
    Calculate Conditional Value at Risk (CVar), also known as Expected Shortfall.
    Formula: E[X | X <= VaR]

    Parameters
    ----------
    pnl : DataFrame
        Per-bar simple returns (single series).
    alpha : float, default=0.95
        Confidence level (e.g., 0.95 means we look at the worst 5%).

    Returns
    -------
    float
        The Expected Shortfall.
    """
    var_threshold = _value_at_risk(pnl, alpha)

    col = pl.col(pnl.value_col)
    cvar = pnl.select(col.filter(col <= var_threshold).mean()).item()

    return cvar if cvar is not None else 0.0


def _skewness(pnl: DataFrame) -> float:
    """
    Calculate Skewness of the PnL distribution
    > 0: Right skewed (Positive skew) - Frequent small losses, rare big gains.
    < 0: Left skewed (Negative skew) - Frequent small gains, rare big losses.
    """
    skew = pnl.select(pl.col(pnl.value_col).skew()).item()

    return skew if skew is not None else 0.0


def _kurtosis(pnl: DataFrame, fisher: bool = True) -> float:
    """
    Calculate Kurtosis.

    Parameters
    ----------
    pnl : DataFrame
        PnL in percentage.
    fisher : bool, default=True
        If True (default), calculates 'Excess Kurtosis'.
        If False, calculates 'Raw Kurtosis' (Pearson).
    """
    kurt = pnl.select(pl.col(pnl.value_col).kurtosis(fisher=fisher)).item()

    return kurt if kurt is not None else 0.0


def _sr_mdd_ratio(pnl: DataFrame) -> float:
    """
    Sharpe / MDD.
    """
    sr = _sharpe_ratio(pnl)
    mdd = _max_drawdown(pnl)

    if mdd == 0:
        return 0.0
    return sr / mdd


def _longest_drawdown_duration(pnl: DataFrame) -> float:
    """
    Calculate the longest drawdown duration in days.

    Returns:
        float: The maximum duration of a drawdown in days.
    """
    pnl = pnl.copy()

    target = pl.exclude(pnl.time_col)
    equity_col = (target + 1.0).cum_prod().alias("equity")

    df_calc = pnl._df.select(equity_col).with_columns(
        pl.col("equity").cum_max().alias("peak")
    )

    is_in_dd = df_calc.select((pl.col("equity") < pl.col("peak")).alias("in_dd"))

    rle_df = is_in_dd.select(pl.col("in_dd").rle()).unnest("in_dd")

    # Calculate max duration in steps (periods)
    max_duration_steps = (
        rle_df.filter(pl.col("value")).select(pl.col("len").max()).item()
    )

    if max_duration_steps is None:
        return 0.0

    # Convert steps to days using the annualization factor
    factor = _get_annualize_factor(pnl)
    if factor == 0:
        return 0.0

    return float((max_duration_steps / factor) * 365.0)


def _winrate(pnl: DataFrame) -> float:
    """
    Calculate winrate: Count(PnL > 0) / Count(PnL != 0)
    """
    pnl = pnl.copy()

    target_col = [c for c in pnl.columns if c != pnl.time_col][0]

    stats = pnl._df.select(
        pos_count=pl.col(target_col).filter(pl.col(target_col) > 0).count(),
        total_count=pl.col(target_col).filter(pl.col(target_col) != 0).count(),
    ).to_dict(as_series=False)

    pos = stats["pos_count"][0]
    total = stats["total_count"][0]

    if total == 0:
        return 0.0
    return float(pos / total)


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
        Target portfolio weights per bar.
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
        """Annualized Sharpe ratio of `pnl`."""
        return _sharpe_ratio(self.pnl)

    @cached_property
    def sortino(self) -> float:
        """Annualized Sortino ratio of `pnl`."""
        return _sortino_ratio(self.pnl)

    @cached_property
    def mdd(self) -> float:
        """Maximum drawdown of `pnl`."""
        return _max_drawdown(self.pnl)

    @cached_property
    def annual_return(self) -> float:
        """Compound annual growth rate of `pnl`."""
        return _annual_return(self.pnl)

    @cached_property
    def calmar(self) -> float:
        """Annual return / max drawdown."""
        return _calmar_ratio(self.pnl)

    @cached_property
    def sr_mdd_ratio(self) -> float:
        """Sharpe / max drawdown."""
        return _sr_mdd_ratio(self.pnl)

    @cached_property
    def longest_drawdown_duration(self) -> float:
        """Longest drawdown in days."""
        return _longest_drawdown_duration(self.pnl)

    @cached_property
    def winrate(self) -> float:
        """Share of winning bars among non-flat bars."""
        return _winrate(self.pnl)

    @cached_property
    def skewness(self) -> float:
        """Skewness of `pnl`."""
        return _skewness(self.pnl)

    @cached_property
    def kurtosis(self) -> float:
        """Excess (Fisher) kurtosis of `pnl`."""
        return _kurtosis(self.pnl, fisher=True)

    def value_at_risk(self, alpha: float = 0.95) -> float:
        """Historical VaR of `pnl`: its ``1 - alpha`` quantile (negative = loss)."""
        return _value_at_risk(self.pnl, alpha)

    def conditional_value_at_risk(self, alpha: float = 0.95) -> float:
        """Expected shortfall: mean of `pnl` at or below ``value_at_risk(alpha)``."""
        return _conditional_value_at_risk(self.pnl, alpha)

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
