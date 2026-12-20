import math
import operator
from collections.abc import Callable
from datetime import timedelta
from functools import reduce, wraps
from typing import Any

import polars as pl


class DataFrame:
    def __init__(
        self,
        df: pl.DataFrame,
        time_col: str,
        freq: int | None = None,
        name: str = "",
        _skip_validate: bool = False,
    ):
        self.time_col = time_col
        self.name = name

        if _skip_validate:
            self._df = df
            self.freq = freq
        else:
            # 1. Sort & Check (O(N) or O(N log N))
            # We assume user provides mostly clean data, but we must ensure Sort for Polars checks
            sorted_df = df.sort(time_col)

            # 2. Calculate Freq (O(N) scan)
            if freq is not None:
                self.freq = int(freq)
                # A forced freq must actually divide the observed spacing,
                # else off-grid points get silently relabeled onto grid slots.
                self._check_on_grid(sorted_df, self.freq)
            else:
                self.freq = self._calculate_freq(sorted_df)

            # 3. Upsample / Make Dense (O(N))
            # Critical: This guarantees that if two DFs have same start/end/freq, they map 1:1.
            if self.freq and len(sorted_df) > 1:
                self._df = self._ensure_dense(sorted_df, self.freq)
            else:
                self._df = sorted_df

    @property
    def value_col(self) -> str:
        """The single non-time value column.

        Series-shaped consumers (e.g. performance metrics on a pnl frame)
        use this to locate the value column by structure instead of a
        hardcoded name. Raises if the frame is not single-series.

        Raises
        ------
        ValueError
            If there is not exactly one non-time column.
        """
        cols = [c for c in self._df.columns if c != self.time_col]
        if len(cols) != 1:
            raise ValueError(f"expected a single value column, got {cols}")
        return cols[0]

    def _derive(self, df: pl.DataFrame, name: str | None = None) -> "DataFrame":
        """Wrap a result that stays on this frame's grid, skipping validation."""
        return DataFrame(
            df,
            self.time_col,
            self.freq,
            self.name if name is None else name,
            _skip_validate=True,
        )

    def copy(self) -> "DataFrame":
        return self._derive(self._df.clone())

    def rename(self, mapping: dict[str, str], inplace: bool = False) -> "DataFrame":
        new_df = self._df.rename(mapping)
        new_time_col = mapping.get(self.time_col, self.time_col)
        new_name = f"{self.name}.rename({mapping})"

        if inplace:
            self._df = new_df
            self.time_col = new_time_col
            self.name = new_name
            return self
        else:
            return DataFrame(
                new_df, new_time_col, self.freq, new_name, _skip_validate=True
            )

    def shift_time(self, delta: timedelta) -> "DataFrame":
        """
        Shifts the underlying time column by a given timedelta.
        """
        new_df = self._df.with_columns(
            (pl.col(self.time_col) + delta).alias(self.time_col)
        )
        return self._derive(new_df, f"{self.name}.shift_time({delta!r})")

    def concat(self, other: "DataFrame", how: str = "inner") -> "DataFrame":
        if not isinstance(other, DataFrame):
            raise TypeError(
                f"Can only concat with another DataFrame, got {type(other)}"
            )

        df_self_aligned, df_other_aligned = self.align(other, how=how)
        other_pl = df_other_aligned._df.drop(df_other_aligned.time_col)
        df: DataFrame = df_self_aligned.hstack(other_pl)
        df.name = f"{self.name}.concat({other.name}, how='{how}')"

        return df

    def align(
        self, other: "DataFrame", how: str = "inner"
    ) -> tuple["DataFrame", "DataFrame"]:
        """
        Explicitly align two DataFrames onto a shared grid at the gcd of their freqs.
        :param how: 'inner' (intersection) or 'outer' (union). Each value is carried
            forward at most within its own source bar; gaps stay null.
        """
        if not isinstance(other, DataFrame):
            raise TypeError("Can only align with another DataFrame")

        time_col = self.time_col
        other_time_col = other.time_col

        if self.freq is None or other.freq is None:
            return self._empty(), other._empty()

        # No data on either side -> empty intersection (avoid indexing [0]/[-1])
        if len(self._df) == 0 or len(other._df) == 0:
            return self._empty(), other._empty()

        # Rename for consistency
        other_df_renamed = (
            other._df.rename({other_time_col: time_col})
            if other_time_col != time_col
            else other._df
        )

        start_self = self._df[time_col][0]
        end_self = self._df[time_col][-1]
        start_other = other_df_renamed[time_col][0]
        end_other = other_df_renamed[time_col][-1]

        # Determine Time Bounds
        if how == "outer":
            start_ts = min(start_self, start_other)
            end_ts = max(end_self, end_other)
        else:  # inner
            start_ts = max(start_self, start_other)
            end_ts = min(end_self, end_other)

        if start_ts > end_ts:
            return self._empty(), other._empty()

        # GCD Frequency
        if self.freq == other.freq:
            gcd_freq_s = self.freq
        else:
            gcd_freq_s = math.gcd(self.freq, other.freq)

        # Create Grid
        grid_lf = (
            pl.datetime_range(
                start=start_ts,
                end=end_ts,
                interval=timedelta(seconds=gcd_freq_s),
                eager=True,
            )
            .alias(time_col)
            .to_frame()
            .lazy()
        )

        # Join & Fill Logic
        def _process(base_lazy: pl.LazyFrame, original_freq: int) -> pl.DataFrame:
            # Bound the backfill to one source bar (at gcd resolution) for both
            # how modes. outer extends the grid past a frame's range, so an
            # unbounded fill would fabricate that frame's tail from its last value.
            tol = timedelta(seconds=original_freq - gcd_freq_s)

            return grid_lf.join_asof(
                base_lazy, on=time_col, strategy="backward", tolerance=tol
            ).collect()

        df1_aligned = _process(self._df.lazy(), self.freq)
        df2_aligned = _process(other_df_renamed.lazy(), other.freq)

        return (
            DataFrame(
                df1_aligned, time_col, gcd_freq_s, self.name, _skip_validate=True
            ),
            DataFrame(
                df2_aligned, time_col, gcd_freq_s, other.name, _skip_validate=True
            ),
        )

    def _calculate_freq(self, df: pl.DataFrame) -> int | None:
        if len(df) < 2:
            return None
        diffs = df.select(pl.col(self.time_col).diff()).to_series().drop_nulls()
        min_diff = diffs.min()
        assert isinstance(min_diff, timedelta)
        if min_diff.total_seconds() == 0:
            raise ValueError("Duplicate timestamps detected in DataFrame.")
        if int(min_diff.total_seconds()) == 0:
            raise ValueError("Minimum time difference is less than 1 second.")

        # freq = gcd of all gaps, so every timestamp lands on the grid even when
        # the smallest observed gap isn't itself the base period (120s & 180s -> 60s).
        diffs_sec = diffs.dt.total_seconds().cast(pl.Int64).to_list()
        return int(reduce(math.gcd, diffs_sec))

    def _check_on_grid(self, df: pl.DataFrame, freq: int) -> None:
        if len(df) < 2:
            return
        offsets = df.select(
            (pl.col(self.time_col) - pl.col(self.time_col).first())
            .dt.total_seconds()
            .cast(pl.Int64)
            .alias("off")
        )["off"]
        if (offsets % freq != 0).any():
            raise ValueError(
                f"Timestamps are not aligned to the provided freq={freq}s grid."
            )

    def _ensure_dense(self, df: pl.DataFrame, freq: int) -> pl.DataFrame:
        start = df[self.time_col][0]
        end = df[self.time_col][-1]
        grid = (
            pl.datetime_range(
                start=start, end=end, interval=timedelta(seconds=freq), eager=True
            )
            .alias(self.time_col)
            .to_frame()
        )
        # Exact match only: missing bars stay null rather than being fabricated
        # from the last known value. Callers that want filling use `ts_ffill`.
        return grid.join(df, on=self.time_col, how="left", maintain_order="left")

    def _empty(self) -> "DataFrame":
        return self._derive(self._df.clear())

    def select(self, *exprs: Any, **named_exprs: Any) -> "DataFrame":
        return self._derive(self._df.select(*exprs, **named_exprs))

    def with_columns(self, *exprs: Any, **named_exprs: Any) -> "DataFrame":
        return self._derive(self._df.with_columns(*exprs, **named_exprs))

    @property
    def columns(self) -> list[str]:
        return self._df.columns

    def __str__(self) -> str:
        freq_str = f"{self.freq}s" if self.freq is not None else "None"
        return f"DataFrame(name={self.name}, rows={len(self._df)}, freq={freq_str})\n{self._df.__repr__()}"

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._df, name)
        if callable(attr):

            def proxy(*args: Any, **kwargs: Any) -> Any:
                result = attr(*args, **kwargs)
                if isinstance(result, pl.DataFrame):
                    return self._derive(result)
                return result

            return proxy
        return attr

    def _align_for_binary(self, other: "DataFrame") -> tuple["DataFrame", "DataFrame"]:
        """Inner-align two frames for an element-wise op.

        Fast path: equal freq, length, start and end on the dense grid mean
        row i of both frames is the same timestamp, so the join is skipped.
        """
        if (
            len(self._df) > 0
            and len(other._df) > 0
            and self.freq is not None
            and self.freq == other.freq
            and len(self._df) == len(other._df)
            and self._df[self.time_col][0] == other._df[other.time_col][0]
            and self._df[self.time_col][-1] == other._df[other.time_col][-1]
        ):
            return self, other
        return self.align(other, how="inner")

    def _binary(
        self,
        other: Any,
        op: Callable[[Any, Any], Any],
        symbol: str,
        reflected: bool = False,
    ) -> "DataFrame":
        """Apply ``op`` element-wise against a scalar or another DataFrame.

        Frame operands are inner-aligned on time and only shared value columns
        are kept. ``reflected`` puts a scalar on the left (``__radd__`` etc.).
        """
        if isinstance(other, DataFrame) and not reflected:
            df1, df2 = self._align_for_binary(other)
            cols1 = set(df1._df.columns) - {self.time_col}
            cols2 = set(df2._df.columns) - {self.time_col}
            res = df1._df.select(
                pl.col(self.time_col),
                *[op(pl.col(c), df2._df[c]).alias(c) for c in sorted(cols1 & cols2)],
            )
            return DataFrame(
                res,
                self.time_col,
                df1.freq,
                f"({df1.name} {symbol} {df2.name})",
                _skip_validate=True,
            )

        values = pl.exclude(self.time_col)
        if reflected:
            expr, name = op(other, values), f"({other} {symbol} {self.name})"
        else:
            expr, name = op(values, other), f"({self.name} {symbol} {other})"
        return self._derive(
            self._df.select(pl.col(self.time_col), expr.name.keep()), name
        )

    def __add__(self, other: Any) -> "DataFrame":
        return self._binary(other, operator.add, "+")

    def __radd__(self, other: Any) -> "DataFrame":
        return self._binary(other, operator.add, "+", reflected=True)

    def __sub__(self, other: Any) -> "DataFrame":
        return self._binary(other, operator.sub, "-")

    def __rsub__(self, other: Any) -> "DataFrame":
        return self._binary(other, operator.sub, "-", reflected=True)

    def __mul__(self, other: Any) -> "DataFrame":
        return self._binary(other, operator.mul, "*")

    def __rmul__(self, other: Any) -> "DataFrame":
        return self._binary(other, operator.mul, "*", reflected=True)

    def __truediv__(self, other: Any) -> "DataFrame":
        return self._binary(other, operator.truediv, "/")

    def __rtruediv__(self, other: Any) -> "DataFrame":
        return self._binary(other, operator.truediv, "/", reflected=True)

    def abs(self) -> "DataFrame":
        return self._derive(
            self._df.select(
                pl.col(self.time_col), pl.exclude(self.time_col).abs().name.keep()
            ),
            f"{self.name}.abs()",
        )

    def __abs__(self) -> "DataFrame":
        return self.abs()

    def __neg__(self) -> "DataFrame":
        return self._derive(
            self._df.select(pl.col(self.time_col), -pl.exclude(self.time_col)),
            f"-{self.name}",
        )
