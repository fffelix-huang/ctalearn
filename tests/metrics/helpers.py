from datetime import datetime, timedelta
from typing import Any

import polars as pl

from ctalearn.core.dataframe import DataFrame


def create_df(data_dict: dict[str, Any], freq: str = "1d") -> DataFrame:
    length = len(next(iter(data_dict.values())))
    # Calculate seconds for frequency
    if freq.endswith("d"):
        freq_int = int(freq[:-1]) * 86400
    elif freq.endswith("h"):
        freq_int = int(freq[:-1]) * 3600
    elif freq.endswith("s"):
        freq_int = int(freq[:-1])
    else:
        freq_int = 86400  # Default to 1d

    dates = pl.datetime_range(
        start=datetime(2023, 1, 1),
        end=datetime(2023, 1, 1) + timedelta(seconds=(length - 1) * freq_int),
        interval=freq,
        eager=True,
    )
    pl_df = pl.DataFrame({**data_dict, "ts": dates})
    # Explicitly cast to Float64
    pl_df = pl_df.with_columns(pl.exclude("ts").cast(pl.Float64))
    return DataFrame(pl_df, "ts", freq=freq_int)
