import numpy as np
import polars as pl
from numba import njit

from ctalearn.core.dataframe import DataFrame


@njit(  # type: ignore[untyped-decorator]
    cache=True,
    nogil=True,
    parallel=False,
    fastmath={"nsz", "ninf", "reassoc", "arcp", "contract", "afn"},
)
def _numba_simulate_trade(
    price_times: np.ndarray,
    price_values: np.ndarray,
    weight_times: np.ndarray,
    weight_values: np.ndarray,
    fee: float,
    initial_cash: float,
    min_trade_amount: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate trade with continuous rebalancing.

    Even if the target weights do not change, the portfolio is rebalanced
    at every price timestamp to match the target weights (because price movements
    change the actual portfolio weights).
    """

    n_prices = len(price_times)
    n_weights = len(weight_times)
    n_assets = price_values.shape[1]

    nav_output = np.zeros(n_prices, dtype=np.float64)
    turnover_output = np.zeros(n_prices, dtype=np.float64)

    cash = initial_cash
    shares = np.zeros(n_assets, dtype=np.float64)
    current_target_weights = np.zeros(n_assets, dtype=np.float64)
    # Last valid price per asset: a held asset with a missing price is
    # marked here instead of at 0, so the gap doesn't fake a NAV drop.
    last_prices = np.full(n_assets, np.nan, dtype=np.float64)

    w_ptr = 0
    # Flag to check if we have received the first weight signal
    has_received_first_weight = False

    for p_idx in range(n_prices):
        t_p = price_times[p_idx]
        current_prices = price_values[p_idx]
        for i in range(n_assets):
            if not np.isnan(current_prices[i]):
                last_prices[i] = current_prices[i]

        # 1. Update target weights if new signal exists
        # If multiple weight signals occur before the current price timestamp,
        # we iterate through them and only keep the last one (Last Write Wins).
        while w_ptr < n_weights and weight_times[w_ptr] <= t_p:
            current_target_weights = weight_values[w_ptr]
            w_ptr += 1
            has_received_first_weight = True

        # Fill nan weights with 0
        current_target_weights[np.isnan(current_target_weights)] = 0.0

        # 2. Calculate Pre-Trade NAV (Mark to Market)
        current_invest_value = 0.0
        for i in range(n_assets):
            if not np.isnan(last_prices[i]):
                current_invest_value += shares[i] * last_prices[i]

        equity_pre_trade = cash + current_invest_value

        # 3. Execute trades (Continuous Rebalance)
        # Once the first weight is received, we check and rebalance at every timestamp.
        total_traded_value_at_t = 0.0

        if has_received_first_weight:
            new_shares = np.copy(shares)

            for i in range(n_assets):
                price = current_prices[i]

                if np.isnan(price) or price <= 0:
                    continue

                # Crucial Step:
                # Even if current_target_weights haven't changed, price changes cause
                # equity_pre_trade to change, altering target_val.
                # Thus, diff != 0, triggering a rebalance.
                target_val = equity_pre_trade * current_target_weights[i]
                current_val = shares[i] * price
                diff = target_val - current_val

                # Calculate trading volume (Buy + Sell)
                if abs(diff) >= min_trade_amount:
                    total_traded_value_at_t += abs(diff)

                    if diff > 0:
                        # Buy: Fee is deducted internally (from the cash used to buy)
                        trade_amt = diff
                        fee_amt = trade_amt * fee
                        net_buy_val = trade_amt - fee_amt

                        cash -= trade_amt
                        new_shares[i] += net_buy_val / price

                    elif diff < 0:
                        # Sell: Fee is deducted externally (from the cash received)
                        sell_val = abs(diff)
                        fee_amt = sell_val * fee
                        net_cash_in = sell_val - fee_amt

                        new_shares[i] -= sell_val / price
                        cash += net_cash_in

            shares = new_shares
            # Note: We do NOT set has_received_first_weight = False.
            # We continue to rebalance in the next loop.

        # 4. Calculate Post-Trade NAV
        final_invest_value = 0.0
        for i in range(n_assets):
            if not np.isnan(last_prices[i]):
                final_invest_value += shares[i] * last_prices[i]

        final_nav = cash + final_invest_value

        nav_output[p_idx] = final_nav
        turnover_output[p_idx] = total_traded_value_at_t

    return nav_output, turnover_output


def simulate_trade(
    weights: DataFrame, prices: DataFrame, fee: float, initial_cash: float
) -> DataFrame:
    """Simulate a continuously-rebalanced portfolio over the weight horizon.

    At every price timestamp the portfolio is rebalanced toward the most
    recent target weights (Last-Write-Wins for multiple signals before a
    price bar). Because price moves alter realized weights, rebalancing
    happens on every bar even when target weights are unchanged.

    An asset with a missing price on a bar is not traded on that bar and is
    marked at its last valid price. An asset with no valid price yet is not
    traded, so its target share of capital stays in cash. Note that a
    delisted asset (no price ever again) stays held at its last price.

    A null/NaN target weight is treated as 0, so the position is closed on
    that bar (and re-entered once a weight returns, paying fees both ways).
    To hold the previous position through missing signals instead, forward
    fill the weights first with ``ts_ffill``.

    Parameters
    ----------
    weights : DataFrame
        Target weights per asset; defines the simulation start/end.
        Null/NaN means a target of 0 (flat), not "keep the current position".
    prices : DataFrame
        Asset prices; filtered to the weight horizon and aligned by column.
    fee : float
        Proportional trading fee per traded notional.
    initial_cash : float
        Starting cash (NAV at t0 before the first signal).

    Returns
    -------
    DataFrame
        Columns ``[time_col, "nav", "turnover"]`` on the price grid.

    Raises
    ------
    TypeError
        If `weights` or `prices` is not a DataFrame.
    ValueError
        If `weights` is empty or there are no common asset columns.
    """
    if not isinstance(weights, DataFrame) or not isinstance(prices, DataFrame):
        raise TypeError("Inputs must be ctalearn DataFrame")

    weights = weights.copy()
    prices = prices.copy()

    p_time_col = prices.time_col
    w_time_col = weights.time_col

    w_df = weights._df.sort(w_time_col)
    if w_df.is_empty():
        raise ValueError("Weights DataFrame is empty.")

    start_time = w_df[w_time_col][0]
    end_time = w_df[w_time_col][-1]

    p_df = prices._df.sort(p_time_col).filter(
        (pl.col(p_time_col) >= start_time) & (pl.col(p_time_col) <= end_time)
    )

    p_cols = set(p_df.columns)
    w_cols = set(w_df.columns)
    asset_cols = sorted(list((p_cols & w_cols) - {p_time_col, w_time_col}))

    if not asset_cols:
        raise ValueError("No common asset columns found.")

    price_times = p_df[p_time_col].cast(pl.Int64).to_numpy()
    weight_times = w_df[w_time_col].cast(pl.Int64).to_numpy()
    price_values = p_df.select(asset_cols).to_numpy().astype(np.float64)
    weight_values = w_df.select(asset_cols).to_numpy().astype(np.float64)

    nav, turnover = _numba_simulate_trade(
        price_times, price_values, weight_times, weight_values, fee, initial_cash
    )

    return DataFrame(
        p_df.select(
            pl.col(prices.time_col),
            pl.Series("nav", nav),
            pl.Series("turnover", turnover),
        ),
        prices.time_col,
        prices.freq,
        _skip_validate=True,
    )
