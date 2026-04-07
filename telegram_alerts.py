"""
Telegram alerts for position open/close. Uses Bot API (bot token + chat_id).

Setup:
  1. Message @BotFather on Telegram, create a bot, copy the token.
  2. Start a chat with your bot, send any message.
  3. Open https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates and copy
     "chat":{"id": ... } — that is TELEGRAM_CHAT_ID (not your phone number).

Env:
  TELEGRAM_BOT_TOKEN — required to send
  TELEGRAM_CHAT_ID — required to send
  TELEGRAM_BACKTEST_ALERTS=1 — send alerts when running backtests (strategy.py)
"""

from __future__ import annotations

import os
import urllib.error
import urllib.parse
import urllib.request


def telegram_configured() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID"))


def backtest_alerts_enabled() -> bool:
    return os.environ.get("TELEGRAM_BACKTEST_ALERTS", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def send_telegram_message(text: str, *, parse_mode: str | None = None) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False

    payload: dict[str, str] = {"chat_id": str(chat_id), "text": text[:4000]}
    if parse_mode:
        payload["parse_mode"] = parse_mode

    data = urllib.parse.urlencode(payload).encode("utf-8")
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    req = urllib.request.Request(url, data=data, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        ok = '"ok":true' in body
        if not ok:
            print(f"[telegram] API error: {body[:500]}")
        return ok
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace") if e.fp else str(e)
        print(f"[telegram] HTTP {e.code}: {err[:500]}")
        return False
    except OSError as e:
        print(f"[telegram] request failed: {e}")
        return False


def _round_trip_return_long(entry: float, exit_: float, fee: float) -> float:
    """Net return fraction for spot long, fee per trade leg as fraction of notional (prepare.py model)."""
    return (1.0 - fee) ** 2 * (exit_ / entry) - 1.0


def _round_trip_return_short(entry: float, exit_: float, fee: float) -> float:
    return (1.0 - fee) ** 2 * (entry / exit_) - 1.0


def notify_trades_from_backtest(
    *,
    pair: str,
    times,
    closes,
    positions,
    entry_levels,
    sl_levels,
    tp_levels,
    initial_capital: float,
    fee: float,
) -> None:
    """
    Walk position series and send Telegram messages on open/close transitions.
    entry_levels[i], sl_levels[i], tp_levels[i] should be set when positions[i] != 0 (NaN when flat).
    """
    if not telegram_configured() or not backtest_alerts_enabled():
        return

    n = len(positions)
    if n != len(closes) or n != len(entry_levels):
        return

    open_side: int = 0
    open_i: int = -1
    open_entry = open_sl = open_tp = 0.0
    open_time = None

    for i in range(1, n):
        prev, cur = int(positions[i - 1]), int(positions[i])

        if prev == 0 and cur != 0:
            # open
            side = "LONG" if cur == 1 else "SHORT"
            ep = float(entry_levels[i]) if not (entry_levels[i] != entry_levels[i]) else float(closes[i])
            sl = float(sl_levels[i]) if not (sl_levels[i] != sl_levels[i]) else float("nan")
            tp = float(tp_levels[i]) if not (tp_levels[i] != tp_levels[i]) else float("nan")
            t = times[i] if times is not None else i
            rr = abs((tp - ep) / (ep - sl)) if sl == sl and abs(ep - sl) > 1e-12 else float("nan")

            lines = [
                f"OPEN {side} | {pair}",
                f"time: {t}",
                f"entry: {ep:.6f}",
                f"stop: {sl:.6f}" if sl == sl else "stop: n/a",
                f"take profit: {tp:.6f}" if tp == tp else "take profit: n/a",
            ]
            if rr == rr:
                lines.append(f"R:R (approx): {rr:.2f}")
            lines.append(f"capital (backtest): ${initial_capital:.2f}")
            send_telegram_message("\n".join(lines))

            open_side = cur
            open_i = i
            open_entry = ep
            open_sl = sl
            open_tp = tp
            open_time = t
            continue

        if prev != 0 and cur == 0 and open_side != 0:
            # close
            exit_px = float(closes[i])
            t = times[i] if times is not None else i
            if open_side == 1:
                net_r = _round_trip_return_long(open_entry, exit_px, fee)
            else:
                net_r = _round_trip_return_short(open_entry, exit_px, fee)

            pnl_pct = net_r * 100.0
            profit_usd = initial_capital * net_r
            side = "LONG" if open_side == 1 else "SHORT"

            lines = [
                f"CLOSE {side} | {pair}",
                f"opened: {open_time}  closed: {t}",
                f"entry: {open_entry:.6f}  exit: {exit_px:.6f}",
                f"PnL (net of fees, this leg): {pnl_pct:+.4f}%",
                f"profit (est. on ${initial_capital:.0f} full size): ${profit_usd:+.4f}",
            ]
            send_telegram_message("\n".join(lines))

            open_side = 0
            open_i = -1
            open_time = None

        if prev != 0 and cur != 0 and prev != cur:
            # flip: close previous then open new — report close first
            exit_px = float(closes[i])
            t = times[i] if times is not None else i
            if open_side == 1:
                net_r = _round_trip_return_long(open_entry, exit_px, fee)
            else:
                net_r = _round_trip_return_short(open_entry, exit_px, fee)

            pnl_pct = net_r * 100.0
            profit_usd = initial_capital * net_r
            side_prev = "LONG" if open_side == 1 else "SHORT"
            lines = [
                f"CLOSE {side_prev} (flip) | {pair}",
                f"opened: {open_time}  closed: {t}",
                f"entry: {open_entry:.6f}  exit: {exit_px:.6f}",
                f"PnL (net of fees): {pnl_pct:+.4f}%",
                f"profit (est.): ${profit_usd:+.4f}",
            ]
            send_telegram_message("\n".join(lines))

            side = "LONG" if cur == 1 else "SHORT"
            ep = float(entry_levels[i]) if not (entry_levels[i] != entry_levels[i]) else float(closes[i])
            sl = float(sl_levels[i]) if not (sl_levels[i] != sl_levels[i]) else float("nan")
            tp = float(tp_levels[i]) if not (tp_levels[i] != tp_levels[i]) else float("nan")
            rr = abs((tp - ep) / (ep - sl)) if sl == sl and abs(ep - sl) > 1e-12 else float("nan")
            lines2 = [
                f"OPEN {side} | {pair}",
                f"time: {t}",
                f"entry: {ep:.6f}",
                f"stop: {sl:.6f}" if sl == sl else "stop: n/a",
                f"take profit: {tp:.6f}" if tp == tp else "take profit: n/a",
            ]
            if rr == rr:
                lines2.append(f"R:R (approx): {rr:.2f}")
            lines2.append(f"capital (backtest): ${initial_capital:.2f}")
            send_telegram_message("\n".join(lines2))

            open_side = cur
            open_i = i
            open_entry = ep
            open_sl = sl
            open_tp = tp
            open_time = t
