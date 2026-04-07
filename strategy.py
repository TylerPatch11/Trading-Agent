"""
strategy.py - ETH Hybrid EMA+BB Smart Money v3 (Production)
Research note (fee/statistics): alerts use net-of-fee leg returns; optional HTF volume
filter is available via USE_VOLUME_CONFIRMATION (paper stresses costs + volume evidence).
Telegram: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, TELEGRAM_BACKTEST_ALERTS=1 in .env.
Config: am2.1 rr3.0 mh180 ef12/es26/et44 bb15/2.0/sq40 cb0.45 bt0.75
"""

import numpy as np, pandas as pd

PAIR = "ETHUSDT"
HTF_PERIOD = 15
ATR_SL_MULT = 2.1
RR_RATIO = 3.0
MAX_HOLD = 180
EMA_FAST = 12
EMA_SLOW = 26
EMA_TREND = 44
BB_PERIOD = 15
BB_STD = 2.0
BB_SQUEEZE_PCT = 40
SD_THRESH = 0.003
CONF_BONUS = 0.45
BE_TRIGGER_ATR = 0.75
TRADING_FEE = 0.001
# From research: confirm signals when HTF volume >= median of prior bars (past-only).
VOL_LOOKBACK = 20
USE_VOLUME_CONFIRMATION = False


def ema(data, span):
    return pd.Series(data).ewm(span=span, adjust=False).mean().values

def sma(data, period):
    return pd.Series(data).rolling(period).mean().bfill().values

def atr(high, low, close, period=14):
    tr = np.maximum(high - low,
         np.maximum(np.abs(high - np.roll(close, 1)),
                    np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    return pd.Series(tr).rolling(period).mean().bfill().values

def bollinger_bands(close, period=BB_PERIOD, std=BB_STD):
    mid = sma(close, period)
    s = pd.Series(close).rolling(period).std().bfill().values
    return mid + std * s, mid, mid - std * s, (2 * std * s) / (mid + 1e-10)

def find_swings(high, low, lookback=3):
    n = len(high)
    swing_highs, swing_lows = [], []
    for i in range(lookback, n - lookback):
        if high[i] == max(high[i - lookback:i + lookback + 1]):
            swing_highs.append((i, high[i]))
        if low[i] == min(low[i - lookback:i + lookback + 1]):
            swing_lows.append((i, low[i]))
    return swing_highs, swing_lows

def detect_trend(swing_highs, swing_lows, n=3):
    if len(swing_highs) < n or len(swing_lows) < n:
        return "flat"
    rh = [p for _, p in swing_highs[-n:]]
    rl = [p for _, p in swing_lows[-n:]]
    if all(rh[i] > rh[i-1] for i in range(1, n)) and all(rl[i] > rl[i-1] for i in range(1, n)):
        return "up"
    if all(rh[i] < rh[i-1] for i in range(1, n)) and all(rl[i] < rl[i-1] for i in range(1, n)):
        return "down"
    return "flat"

def find_supply_demand(df, threshold=SD_THRESH):
    c, h, l = df["close"].values, df["high"].values, df["low"].values
    supply, demand = [], []
    for i in range(2, len(c)):
        mv = (c[i] - c[i-1]) / (c[i-1] + 1e-10)
        if mv > threshold:
            demand.append((l[i-1], h[i-1], i-1))
        elif mv < -threshold:
            supply.append((l[i-1], h[i-1], i-1))
    return supply, demand

def aggregate_htf(df, period=HTF_PERIOD):
    d = df.copy()
    d["group"] = np.arange(len(d)) // period
    return d.groupby("group").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).reset_index(drop=True)


def generate_positions(df_1m, df_htf):
    c1m = df_1m["close"].values
    h1m = df_1m["high"].values
    l1m = df_1m["low"].values
    n = len(c1m)

    hc = df_htf["close"].values
    hh = df_htf["high"].values
    hl = df_htf["low"].values
    nh = len(hc)

    h_ema_fast = ema(hc, EMA_FAST)
    h_ema_slow = ema(hc, EMA_SLOW)
    h_ema_trend = ema(hc, EMA_TREND)
    h_atr = atr(hh, hl, hc)

    bb_upper, _, bb_lower, bb_width = bollinger_bands(hc)
    bb_squeeze_thresh = np.zeros(nh)
    for j in range(50, nh):
        bb_squeeze_thresh[j] = np.percentile(bb_width[j-50:j+1], BB_SQUEEZE_PCT)

    swing_highs, swing_lows = find_swings(hh, hl)
    supply_zones, demand_zones = find_supply_demand(df_htf)

    positions = np.zeros(n, dtype=int)
    detail_entry = np.full(n, np.nan)
    detail_sl = np.full(n, np.nan)
    detail_tp = np.full(n, np.nan)
    hv = df_htf["volume"].values

    stop_loss = take_profit = entry_price = 0.0
    hold_duration = 0
    max_favorable = 0.0
    breakeven_activated = False

    for i in range(HTF_PERIOD, n):
        hi = min(i // HTF_PERIOD, nh - 1)
        prev_hi = min((i - 1) // HTF_PERIOD, nh - 1)

        if positions[i - 1] != 0:
            hold_duration += 1
            pos = positions[i - 1]
            current_atr = h_atr[hi]

            if pos == 1:
                max_favorable = max(max_favorable, h1m[i] - entry_price)
            else:
                max_favorable = max(max_favorable, entry_price - l1m[i])

            if not breakeven_activated and max_favorable >= current_atr * BE_TRIGGER_ATR:
                fee_buffer = TRADING_FEE * entry_price * 2
                if pos == 1:
                    stop_loss = max(stop_loss, entry_price + fee_buffer)
                else:
                    stop_loss = min(stop_loss, entry_price - fee_buffer)
                breakeven_activated = True

            if pos == 1 and l1m[i] <= stop_loss:
                positions[i] = 0; hold_duration = 0; continue
            if pos == -1 and h1m[i] >= stop_loss:
                positions[i] = 0; hold_duration = 0; continue
            if pos == 1 and h1m[i] >= take_profit:
                positions[i] = 0; hold_duration = 0; continue
            if pos == -1 and l1m[i] <= take_profit:
                positions[i] = 0; hold_duration = 0; continue
            if hold_duration >= MAX_HOLD:
                positions[i] = 0; hold_duration = 0; continue

            positions[i] = pos
            detail_entry[i] = entry_price
            detail_sl[i] = stop_loss
            detail_tp[i] = take_profit
            continue

        if hi <= prev_hi or hi < 52:
            continue

        price = c1m[i]
        current_atr = h_atr[hi]

        bull_trend = hc[hi] > h_ema_trend[hi]
        bear_trend = hc[hi] < h_ema_trend[hi]

        ema_bull_cross = (h_ema_fast[hi] > h_ema_slow[hi] and
                          h_ema_fast[hi-1] <= h_ema_slow[hi-1])
        ema_bear_cross = (h_ema_fast[hi] < h_ema_slow[hi] and
                          h_ema_fast[hi-1] >= h_ema_slow[hi-1])

        if hi >= 2:
            gap = abs(h_ema_fast[hi] - h_ema_slow[hi])
            prev_gap = abs(h_ema_fast[hi-1] - h_ema_slow[hi-1])
            if ema_bull_cross and gap < prev_gap:
                ema_bull_cross = False
            if ema_bear_cross and gap < prev_gap:
                ema_bear_cross = False

        was_squeezed = bb_width[hi-1] <= bb_squeeze_thresh[hi-1] if hi > 0 else False
        bb_bull_breakout = hc[hi] > bb_upper[hi] and was_squeezed
        bb_bear_breakout = hc[hi] < bb_lower[hi] and was_squeezed

        any_bull = (ema_bull_cross or bb_bull_breakout) and bull_trend
        any_bear = (ema_bear_cross or bb_bear_breakout) and bear_trend

        if not any_bull and not any_bear:
            continue

        if USE_VOLUME_CONFIRMATION and hi >= VOL_LOOKBACK:
            if float(hv[hi]) < float(np.median(hv[hi - VOL_LOOKBACK : hi])):
                continue

        sm_trend = detect_trend(
            [(j, p) for j, p in swing_highs if j <= hi],
            [(j, p) for j, p in swing_lows if j <= hi])
        in_demand = any(zl <= price <= zh for zl, zh, zi in demand_zones if zi < hi)
        in_supply = any(zl <= price <= zh for zl, zh, zi in supply_zones if zi < hi)

        if any_bull:
            confluence = int(sm_trend == "up") + int(in_demand)
            mult = ATR_SL_MULT + confluence * CONF_BONUS
            stop_loss = price - current_atr * mult
            take_profit = price + current_atr * mult * RR_RATIO
            entry_price = price
            positions[i] = 1
            detail_entry[i] = entry_price
            detail_sl[i] = stop_loss
            detail_tp[i] = take_profit
            hold_duration = 0
            max_favorable = 0.0
            breakeven_activated = False
            continue

        if any_bear:
            confluence = int(sm_trend == "down") + int(in_supply)
            mult = ATR_SL_MULT + confluence * CONF_BONUS
            stop_loss = price + current_atr * mult
            take_profit = price - current_atr * mult * RR_RATIO
            entry_price = price
            positions[i] = -1
            detail_entry[i] = entry_price
            detail_sl[i] = stop_loss
            detail_tp[i] = take_profit
            hold_duration = 0
            max_favorable = 0.0
            breakeven_activated = False
            continue

    return positions, detail_entry, detail_sl, detail_tp


if __name__ == "__main__":
    from prepare import (
        INITIAL_CAPITAL,
        load_pair_data,
        evaluate_strategy,
        log_experiment,
        hash_file,
        get_best_experiment,
    )
    from telegram_alerts import notify_trades_from_backtest
    import time

    print("=" * 70)
    print("  ETH HYBRID EMA+BB SMART MONEY v3 - PRODUCTION")
    print("  Config: am2.1 rr3.0 mh180 et44 bb15/2.0/sq40 cb0.45 bt0.75 accel")
    print("=" * 70)

    train_df, val_df = load_pair_data(PAIR)
    train_htf = aggregate_htf(train_df)
    val_htf = aggregate_htf(val_df)

    val_pos, val_ent, val_sl, val_tp = generate_positions(val_df, val_htf)
    train_pos, _, _, _ = generate_positions(train_df, train_htf)

    notify_trades_from_backtest(
        pair=PAIR,
        times=val_df["open_time"],
        closes=val_df["close"].values,
        positions=val_pos,
        entry_levels=val_ent,
        sl_levels=val_sl,
        tp_levels=val_tp,
        initial_capital=INITIAL_CAPITAL,
        fee=TRADING_FEE,
    )

    val_metrics = evaluate_strategy(val_pos, val_df["close"].values, "val")
    train_metrics = evaluate_strategy(train_pos, train_df["close"].values, "train")

    print(f"\n  VALIDATION:")
    print(f"    Total Return: {val_metrics['total_return_pct']:>8.4f}%")
    print(f"    Sharpe Ratio: {val_metrics['sharpe_ratio']:>8.2f}")
    print(f"    Max Drawdown: {val_metrics['max_drawdown_pct']:>8.4f}%")
    print(f"    Trades:       {val_metrics['n_trades']:>8d}")

    print(f"\n  TRAINING:")
    print(f"    Total Return: {train_metrics['total_return_pct']:>8.4f}%")
    print(f"    Sharpe Ratio: {train_metrics['sharpe_ratio']:>8.2f}")
    print(f"    Max Drawdown: {train_metrics['max_drawdown_pct']:>8.4f}%")
    print(f"    Trades:       {train_metrics['n_trades']:>8d}")

    total_sum = val_metrics['total_return_pct'] + train_metrics['total_return_pct']
    print(f"\n  ROBUSTNESS SUM: {total_sum:>8.4f}%")

    sh = hash_file("strategy.py")
    best = get_best_experiment()
    br = best["metrics"]["total_return_pct"] if best else None

    log_experiment(f"prod_v3_{int(time.time())}", "ETH Hybrid v3 Production", val_metrics, sh)

    if br:
        print(f"\n  All-time best: {br:.4f}%")
        if val_metrics["total_return_pct"] > br:
            print("  >>> NEW ALL-TIME BEST! <<<")
        elif val_metrics["total_return_pct"] >= br:
            print("  >>> MATCHES ALL-TIME BEST <<<")
    print("=" * 70)
