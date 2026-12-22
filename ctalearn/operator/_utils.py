from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl
from numba import njit
from numpy.typing import NDArray

from ctalearn.core.dataframe import DataFrame


def check_df(value: Any, arg: str = "df") -> None:
    """Raise TypeError unless ``value`` is a ctalearn DataFrame."""
    if not isinstance(value, DataFrame):
        raise TypeError(
            f"Type of `{arg}` should be DataFrame, got {type(value).__name__}"
        )


def check_positive(value: int, arg: str) -> None:
    """Raise ValueError unless ``value`` > 0 (window / lag style arguments)."""
    if value <= 0:
        raise ValueError(f"`{arg}` must be a positive integer, got {value} instead")


def check_greater_than_zero(value: float, arg: str) -> None:
    """Raise ValueError unless ``value`` > 0 (strategy thresholds / steps)."""
    if value <= 0:
        raise ValueError(f"{arg} must be greater than 0, got {value} instead")


def value_cols(df: DataFrame) -> list[str]:
    """All non-time columns, in frame order."""
    return [c for c in df._df.columns if c != df.time_col]


def apply(df: DataFrame, name: str, *exprs: pl.Expr) -> DataFrame:
    """Select the time column plus ``exprs``; the result stays on ``df``'s grid."""
    return df._derive(df._df.select(pl.col(df.time_col), *exprs), name)


def map_columns(
    df: DataFrame,
    name: str,
    kernel: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> DataFrame:
    """Run a NumPy/Numba ``kernel`` on each value column; NaN output -> null."""
    return apply(
        df,
        name,
        *[
            pl.col(c)
            .map_batches(
                lambda s: kernel(s.to_numpy().astype(np.float64)),
                return_dtype=pl.Float64,
            )
            .fill_nan(None)
            .alias(c)
            for c in value_cols(df)
        ],
    )


def from_numpy(
    df: DataFrame,
    values: NDArray[np.float64],
    cols: list[str],
    name: str,
) -> DataFrame:
    """Rebuild a DataFrame from a (T, N) result array on ``df``'s timestamps.

    Reuses ``df``'s already-validated time column, so no re-validation.
    """
    out = pl.concat(
        [df._df.select(df.time_col), pl.DataFrame(values, schema=cols)],
        how="horizontal",
    ).fill_nan(None)
    return df._derive(out, name)


@njit(cache=True, nogil=True, parallel=False)  # type: ignore[untyped-decorator]
def numba_rolling_std(
    arr: NDArray[np.float64], window: int, ddof: int = 1
) -> NDArray[np.float64]:
    """
    Rolling std in O(N).

    Accumulates sums of (x - K) for a constant offset K (the first finite
    value). Variance is invariant to this shift, but keeping the magnitudes
    small avoids the catastrophic cancellation that E[x^2] - E[x]^2 suffers
    when |x| is large relative to its variance.
    """
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)

    if n < window:
        return out

    # Constant offset to center the data (first finite value).
    k = 0.0
    for i in range(n):
        if not np.isnan(arr[i]):
            k = arr[i]
            break

    sum_x, sum_xx = 0.0, 0.0

    nan_count = window

    for i in range(n):
        if i < window or np.isnan(arr[i - window]):
            nan_count -= 1
        else:
            d_out = arr[i - window] - k
            sum_x -= d_out
            sum_xx -= d_out * d_out

        if np.isnan(arr[i]):
            nan_count += 1
        else:
            d_in = arr[i] - k
            sum_x += d_in
            sum_xx += d_in * d_in

        if nan_count > 0:
            continue

        mean = sum_x / window
        var = (sum_xx - sum_x * mean) / (window - ddof)
        out[i] = np.sqrt(max(var, 0.0))

    return out
