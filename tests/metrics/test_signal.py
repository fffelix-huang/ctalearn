from datetime import timedelta
from typing import Any

import numpy as np
import pytest

from ctalearn.metrics._signal import rank_ic
from ctalearn.testing.dataframe import assert_df_equal
from tests.metrics.helpers import create_df


class TestRankIC:
    def spearman_corr(self, x_ranks: list[float], y_ranks: list[float]) -> float:
        n = len(x_ranks)
        avg_x = sum(x_ranks) / n
        avg_y = sum(y_ranks) / n

        numerator = sum(
            (xi - avg_x) * (yi - avg_y) for xi, yi in zip(x_ranks, y_ranks, strict=True)
        )
        denom_x = sum((xi - avg_x) ** 2 for xi in x_ranks)
        denom_y = sum((yi - avg_y) ** 2 for yi in y_ranks)

        if denom_x == 0 or denom_y == 0:
            return 0.0

        return float(numerator / np.sqrt(denom_x * denom_y))

    def test_basic(self) -> None:
        signals = create_df(
            {
                "ADA": [1.0, 1.0, -1.0],
                "BNB": [2.0, 0.5, 0.3],
                "BTC": [0.5, 0.2, -0.5],
                "ETH": [-0.5, 0.1, 0.5],
                "SOL": [0.2, -0.1, 0.3],
            },
            freq="1d",
        )
        prices = create_df(
            {
                "ADA": [50, 52, 53, 49],
                "BNB": [100, 99, 98, 97],
                "BTC": [100, 102, 101, 99],
                "ETH": [49, 51, 52, 53],
                "SOL": [10, 11, 9, 12],
            },
            freq="1d",
        )

        result = rank_ic(signals, prices, horizon=1)
        expected = create_df(
            {
                "rank_ic": [
                    self.spearman_corr([4, 5, 3, 1, 2], [3, 1, 2, 4, 5]),
                    self.spearman_corr([5, 4, 3, 2, 1], [4, 2, 3, 5, 1]),
                    self.spearman_corr([1, 3.5, 2, 5, 3.5], [1, 3, 2, 4, 5]),
                ]
            }
        )

        assert_df_equal(result, expected)

    def test_not_aligned(self) -> None:
        signals = create_df(
            {
                "ADA": [1.0, 1.0, -1.0],
                "BNB": [2.0, 0.5, 0.3],
                "BTC": [0.5, 0.2, -0.5],
                "ETH": [-0.5, 0.1, 0.5],
                "SOL": [0.2, -0.1, 0.3],
            },
            freq="1d",
        ).shift_time(-timedelta(days=1))
        prices = create_df(
            {
                "ADA": [50, 52, 53, 49],
                "BNB": [100, 99, 98, 97],
                "BTC": [100, 102, 101, 99],
                "ETH": [49, 51, 52, 53],
                "SOL": [10, 11, 9, 12],
            },
            freq="1d",
        )

        result = rank_ic(signals, prices, horizon=1)
        expected = create_df(
            {
                "rank_ic": [
                    self.spearman_corr([5, 4, 3, 2, 1], [3, 1, 2, 4, 5]),
                    self.spearman_corr([1, 3.5, 2, 5, 3.5], [4, 2, 3, 5, 1]),
                ]
            }
        )

        assert_df_equal(result, expected)

    def test_different_frequency(self) -> None:
        signals = create_df(
            {
                "ADA": [1.0, 1.0, -1.0],
                "BNB": [2.0, 0.5, 0.3],
                "BTC": [0.5, 0.2, -0.5],
                "ETH": [-0.5, 0.1, 0.5],
                "SOL": [0.2, -0.1, 0.3],
            },
            freq="12h",
        )
        prices = create_df(
            {
                "ADA": [50, 52, 53, 49],
                "BNB": [100, 99, 98, 97],
                "BTC": [100, 102, 101, 99],
                "ETH": [49, 51, 52, 53],
                "SOL": [10, 11, 9, 12],
            },
            freq="1d",
        )

        result = rank_ic(signals, prices, horizon=1)
        expected = create_df(
            {
                "rank_ic": [
                    self.spearman_corr([4, 5, 3, 1, 2], [3, 1, 2, 4, 5]),
                    self.spearman_corr([1, 3.5, 2, 5, 3.5], [4, 2, 3, 5, 1]),
                ]
            }
        )

        assert_df_equal(result, expected)

    def test_horizon(self) -> None:
        signals = create_df(
            {
                "ADA": [1.0, 1.0, -1.0],
                "BNB": [2.0, 0.5, 0.3],
                "BTC": [0.5, 0.2, -0.5],
                "ETH": [-0.5, 0.1, 0.5],
                "SOL": [0.2, -0.1, 0.3],
            },
            freq="1d",
        )
        prices = create_df(
            {
                "ADA": [50, 52, 53, 49],
                "BNB": [100, 99, 98, 97],
                "BTC": [100, 102, 101, 99],
                "ETH": [49, 51, 52, 53],
                "SOL": [10, 11, 9, 12],
            },
            freq="1d",
        )

        result = rank_ic(signals, prices, horizon=2)
        expected = create_df(
            {
                "rank_ic": [
                    self.spearman_corr([4, 5, 3, 1, 2], [5, 1, 3, 4, 2]),
                    self.spearman_corr([5, 4, 3, 2, 1], [1, 3, 2, 4, 5]),
                ]
            }
        )

        assert_df_equal(result, expected)

    def test_late_listed_asset_keeps_other_rows(self) -> None:
        # D has no price until day 2. Days 0-1 must still get an IC from A, B, C
        # instead of being dropped because one asset is missing.
        signals = create_df(
            {"A": [3, 1, 4], "B": [1, 3, 1], "C": [2, 2, 3], "D": [9, 9, 2]}
        )
        prices = create_df(
            {
                "A": [100, 110, 110, 121],
                "B": [100, 95, 100, 100],
                "C": [100, 102, 99, 102],
                "D": [None, None, 100, 90],
            }
        )

        result = rank_ic(signals, prices, horizon=1)
        expected = create_df(
            {
                "rank_ic": [
                    self.spearman_corr([3, 1, 2], [3, 1, 2]),
                    self.spearman_corr([1, 3, 2], [2, 3, 1]),
                    self.spearman_corr([4, 1, 3, 2], [4, 2, 3, 1]),
                ]
            }
        )

        assert_df_equal(result, expected)

    def test_undefined_ic_kept_as_null_row(self) -> None:
        # Day 1 signal ties across every asset, so IC is undefined there. The row
        # must stay (as null) so the output grid remains continuous.
        signals = create_df({"A": [3, 0, 4], "B": [1, 0, 1], "C": [2, 0, 3]})
        prices = create_df(
            {
                "A": [100, 110, 110, 121],
                "B": [100, 95, 100, 100],
                "C": [100, 102, 99, 102],
            }
        )

        result = rank_ic(signals, prices, horizon=1)
        expected = create_df({"rank_ic": [1.0, None, 1.0]})

        assert_df_equal(result, expected)

    def test_single_price_bar_returns_empty(self) -> None:
        signals = create_df({"A": [1.0], "B": [2.0]})
        prices = create_df({"A": [100.0], "B": [50.0]})

        result = rank_ic(signals, prices, horizon=1)

        assert len(result._df) == 0

    def test_non_dataframe_raises(self) -> None:
        prices = create_df({"AAA": [100.0, 110.0]}, freq="1d")
        not_a_df: Any = [1.0, 2.0]
        with pytest.raises(TypeError, match="must be ctalearn DataFrame"):
            rank_ic(not_a_df, prices)

    def test_horizon_not_int_raises(self) -> None:
        df = create_df({"AAA": [1.0, 2.0]}, freq="1d")
        with pytest.raises(TypeError, match="'horizon' should be int"):
            rank_ic(df, df, horizon=1.5)  # type: ignore[arg-type]

    def test_horizon_non_positive_raises(self) -> None:
        df = create_df({"AAA": [1.0, 2.0]}, freq="1d")
        with pytest.raises(ValueError, match="'horizon' should be greater than 0"):
            rank_ic(df, df, horizon=0)

    def test_no_common_assets(self) -> None:
        signals = create_df({"AAA": [1.0, 2.0, 3.0]}, freq="1d")
        prices = create_df({"BBB": [100.0, 110.0, 121.0]}, freq="1d")
        result = rank_ic(signals, prices, horizon=1)
        assert len(result._df) == 0

    def test_empty_future_returns(self) -> None:
        # Signal window sits entirely outside the price-return window -> empty.
        prices = create_df({"AAA": [100.0, 110.0, 121.0]}, freq="1d")
        signals = create_df({"AAA": [1.0, 2.0]}, freq="1d").shift_time(
            timedelta(days=365)
        )
        result = rank_ic(signals, prices, horizon=1)
        assert len(result._df) == 0
