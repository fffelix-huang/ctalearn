from datetime import timedelta

import polars as pl

from ctalearn.core.dataframe import DataFrame
from ctalearn.operator._time_series import ts_delay


def rank_ic(signal: DataFrame, price: DataFrame, horizon: int = 1) -> DataFrame:
    """
    Calculates the Rank Information Coefficient (Rank IC) of an alpha signal.

    Rank IC measures the Spearman correlation between the signal value at time t
    and the future return from time t to t + horizon.

    Parameters
    ----------
    signal : DataFrame
        The alpha signal values.
    price : DataFrame
        The asset prices used to calculate future returns.
    horizon : int, default=1
        The number of periods to look forward for the return calculation.
        Defaults to 1.

    Returns
    -------
    DataFrame
        A DataFrame containing the Rank IC time series on a continuous grid.
        Columns: [time_col, 'rank_ic']. Bars where IC is undefined (e.g. all
        signals tied, or fewer than 2 assets with both signal and return) are
        null rather than dropped. Assets missing on a bar are excluded from
        that bar's IC only.

    Raises
    ------
    TypeError
        If horizon is not an integer.
    ValueError
        If horizon is less than or equal to 0.
    """
    if not isinstance(signal, DataFrame) or not isinstance(price, DataFrame):
        raise TypeError("Inputs must be ctalearn DataFrame")

    if not isinstance(horizon, int):
        raise TypeError(f"Type of 'horizon' should be int, got {type(horizon)}")

    if horizon <= 0:
        raise ValueError(f"Value of 'horizon' should be greater than 0, got {horizon}")

    signal = signal.copy()
    price = price.copy()

    price_cols = set(price._df.columns) - {price.time_col}
    signal_cols = set(signal._df.columns) - {signal.time_col}
    common_assets = sorted(list(price_cols & signal_cols))

    # No common assets, or a single price bar (freq is None): no future returns.
    if not common_assets or price.freq is None:
        return price._empty()

    start_time = signal._df[signal.time_col][0]
    end_time = signal._df[signal.time_col][-1]

    future_returns = price / ts_delay(price, horizon) - 1
    future_returns = future_returns.shift_time(-timedelta(seconds=price.freq * horizon))

    future_returns = future_returns.filter(
        (pl.col(price.time_col) >= start_time) & (pl.col(price.time_col) <= end_time)
    )

    # Trim to the span where any asset has a future return, but keep interior
    # bars (even with some or all assets missing) so the output grid stays
    # continuous. Missing pairs are dropped per asset below, not per row.
    has_return = future_returns._df.select(
        pl.any_horizontal(pl.col(common_assets).is_not_null())
    ).to_series()
    valid_idx = has_return.arg_true()
    if len(valid_idx) == 0:
        return price._empty()
    future_returns = future_returns.slice(
        valid_idx[0], valid_idx[-1] - valid_idx[0] + 1
    )

    # Return Long Table: [time, asset, return]
    return_long = (
        future_returns.select([future_returns.time_col] + common_assets)
        .unpivot(
            index=[future_returns.time_col],
            on=common_assets,
            variable_name="asset",
            value_name="return",
        )
        .sort(["asset", future_returns.time_col])
    )

    # Signal Long Table: [time, asset, signal]
    signal_long = (
        signal.select([signal.time_col] + common_assets)
        .unpivot(
            index=[signal.time_col],
            on=common_assets,
            variable_name="asset",
            value_name="signal",
        )
        .sort(["asset", signal.time_col])
    )

    aligned = return_long._df.join_asof(
        signal_long._df,
        left_on=future_returns.time_col,
        right_on=signal.time_col,
        by="asset",
        strategy="backward",
    )

    aligned = aligned.drop_nulls(subset=["signal", "return"])

    ic_df = aligned.group_by(future_returns.time_col).agg(
        pl.corr("signal", "return", method="spearman").alias("rank_ic")
    )

    # Bars where IC is undefined (e.g. tied signals, <2 valid assets) stay as
    # null rows rather than being dropped, so rolling ops see the true spacing.
    ic_df = (
        future_returns._df.select(future_returns.time_col)
        .join(ic_df, on=future_returns.time_col, how="left", maintain_order="left")
        .with_columns(pl.col("rank_ic").fill_nan(None))
    )

    return DataFrame(
        ic_df,
        time_col=price.time_col,
        freq=price.freq,
        _skip_validate=True,
    )
