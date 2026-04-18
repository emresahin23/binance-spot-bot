#!/usr/bin/env python3
"""
Binance Spot Breakout Bot v1
- Spot only
- Single-position style
- Scans configured USDT symbols
- Buys the strongest closed-candle breakout
- Places OCO exit after fill
- DRY_RUN defaults to True for safety

Before live use:
1) Start with Binance Spot Demo / Testnet or keep DRY_RUN=True
2) Create API key with Spot trading permission only
3) Add IP whitelist
4) Test with small size
"""

import os
import time
import hmac
import math
import json
import hashlib
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from typing import Dict, List, Optional, Tuple

import requests


# =========================
# CONFIG
# =========================
API_KEY = os.getenv("BINANCE_API_KEY", "")
API_SECRET = os.getenv("BINANCE_API_SECRET", "")

# Safer defaults
DRY_RUN = os.getenv("DRY_RUN", "true").lower() == "true"
USE_TEST_ORDER = os.getenv("USE_TEST_ORDER", "false").lower() == "true"
USE_TESTNET = os.getenv("USE_TESTNET", "false").lower() == "true"

# Binance URLs
BASE_URL = "https://testnet.binance.vision" if USE_TESTNET else "https://api.binance.com"

# Telegram (optional)
TG_BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "")
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "")

# Strategy
SYMBOLS = [s.strip().upper() for s in os.getenv(
    "SYMBOLS",
    "BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT,DOGEUSDT,ADAUSDT,LINKUSDT,AVAXUSDT"
).split(",") if s.strip()]

INTERVAL = os.getenv("INTERVAL", "15m")
KLINE_LIMIT = int(os.getenv("KLINE_LIMIT", "120"))

EMA_LEN = int(os.getenv("EMA_LEN", "20"))
RSI_LEN = int(os.getenv("RSI_LEN", "14"))
VOL_LEN = int(os.getenv("VOL_LEN", "20"))
BREAKOUT_LOOKBACK = int(os.getenv("BREAKOUT_LOOKBACK", "20"))
RSI_MIN = float(os.getenv("RSI_MIN", "55"))
VOL_MULT = float(os.getenv("VOL_MULT", "1.5"))

QUOTE_AMOUNT_USDT = float(os.getenv("QUOTE_AMOUNT_USDT", "50"))  # buy size per trade
TAKE_PROFIT_PCT = float(os.getenv("TAKE_PROFIT_PCT", "3.0")) / 100.0
STOP_LOSS_PCT = float(os.getenv("STOP_LOSS_PCT", "1.5")) / 100.0
STOP_LIMIT_BUFFER_PCT = float(os.getenv("STOP_LIMIT_BUFFER_PCT", "0.2")) / 100.0

POLL_SECONDS = int(os.getenv("POLL_SECONDS", "60"))


# =========================
# DATA CLASSES
# =========================
@dataclass
class SymbolFilters:
    tick_size: Decimal
    step_size: Decimal
    min_qty: Decimal
    min_notional: Decimal


@dataclass
class Candidate:
    symbol: str
    close: float
    ema: float
    rsi: float
    volume: float
    vol_avg: float
    resistance: float
    score: float


# =========================
# HELPERS
# =========================
def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def telegram_send(text: str) -> None:
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": text},
            timeout=10,
        )
    except Exception as exc:
        log(f"Telegram send failed: {exc}")


def sign_params(params: Dict[str, str]) -> str:
    query = "&".join(f"{k}={params[k]}" for k in sorted(params.keys()))
    signature = hmac.new(API_SECRET.encode(), query.encode(), hashlib.sha256).hexdigest()
    return query + f"&signature={signature}"


def signed_request(method: str, path: str, params: Dict[str, str]) -> dict:
    if not API_KEY or not API_SECRET:
        raise RuntimeError("Set BINANCE_API_KEY and BINANCE_API_SECRET first.")

    params = dict(params)
    params["timestamp"] = str(int(time.time() * 1000))
    params["recvWindow"] = "5000"
    qs = sign_params(params)
    url = f"{BASE_URL}{path}?{qs}"
    headers = {"X-MBX-APIKEY": API_KEY}

    resp = requests.request(method, url, headers=headers, timeout=20)
    if resp.status_code >= 400:
        raise RuntimeError(f"{resp.status_code} {resp.text}")
    return resp.json() if resp.text else {}


def public_get(path: str, params: Optional[Dict[str, str]] = None) -> dict:
    url = f"{BASE_URL}{path}"
    resp = requests.get(url, params=params or {}, timeout=20)
    if resp.status_code >= 400:
        raise RuntimeError(f"{resp.status_code} {resp.text}")
    return resp.json()


def decimal_places(step: Decimal) -> int:
    return max(0, -step.normalize().as_tuple().exponent)


def floor_to_step(value: Decimal, step: Decimal) -> Decimal:
    if step == 0:
        return value
    return (value // step) * step


def round_qty(qty: Decimal, filt: SymbolFilters) -> Decimal:
    q = floor_to_step(qty, filt.step_size)
    if q < filt.min_qty:
        return Decimal("0")
    return q


def round_price(price: Decimal, filt: SymbolFilters) -> Decimal:
    return floor_to_step(price, filt.tick_size)


# =========================
# MARKET DATA / FILTERS
# =========================
_filters_cache: Dict[str, SymbolFilters] = {}


def get_symbol_filters(symbol: str) -> SymbolFilters:
    if symbol in _filters_cache:
        return _filters_cache[symbol]

    info = public_get("/api/v3/exchangeInfo", {"symbol": symbol})
    sym = info["symbols"][0]

    tick_size = step_size = min_qty = min_notional = None
    for f in sym["filters"]:
        if f["filterType"] == "PRICE_FILTER":
            tick_size = Decimal(f["tickSize"])
        elif f["filterType"] == "LOT_SIZE":
            step_size = Decimal(f["stepSize"])
            min_qty = Decimal(f["minQty"])
        elif f["filterType"] == "MIN_NOTIONAL":
            min_notional = Decimal(f["minNotional"])

    sf = SymbolFilters(
        tick_size=tick_size or Decimal("0.0001"),
        step_size=step_size or Decimal("0.000001"),
        min_qty=min_qty or Decimal("0.000001"),
        min_notional=min_notional or Decimal("5"),
    )
    _filters_cache[symbol] = sf
    return sf


def get_open_spot_positions() -> List[str]:
    """Detect symbols with free balance > dust for configured base assets."""
    data = signed_request("GET", "/api/v3/account", {"omitZeroBalances": "true"})
    assets = {b["asset"]: Decimal(b["free"]) for b in data.get("balances", [])}
    held = []
    for symbol in SYMBOLS:
        base = symbol.replace("USDT", "")
        free_amt = assets.get(base, Decimal("0"))
        if free_amt > Decimal("0"):
            held.append(symbol)
    return held


def get_klines(symbol: str, interval: str, limit: int) -> List[dict]:
    rows = public_get("/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": str(limit)})
    candles = []
    for r in rows:
        candles.append({
            "open_time": int(r[0]),
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5]),
            "close_time": int(r[6]),
        })
    return candles


# =========================
# INDICATORS
# =========================
def ema(values: List[float], length: int) -> List[float]:
    if len(values) < length:
        return []
    k = 2 / (length + 1)
    out = [sum(values[:length]) / length]
    for v in values[length:]:
        out.append(v * k + out[-1] * (1 - k))
    # pad to original length
    return [None] * (length - 1) + out


def rsi(values: List[float], length: int = 14) -> List[float]:
    if len(values) < length + 1:
        return []
    gains, losses = [], []
    for i in range(1, len(values)):
        ch = values[i] - values[i - 1]
        gains.append(max(ch, 0))
        losses.append(max(-ch, 0))

    avg_gain = sum(gains[:length]) / length
    avg_loss = sum(losses[:length]) / length
    rsis = [None] * length

    first_rs = avg_gain / avg_loss if avg_loss != 0 else math.inf
    rsis.append(100 - (100 / (1 + first_rs)))

    for i in range(length, len(gains)):
        avg_gain = (avg_gain * (length - 1) + gains[i]) / length
        avg_loss = (avg_loss * (length - 1) + losses[i]) / length
        rs = avg_gain / avg_loss if avg_loss != 0 else math.inf
        rsis.append(100 - (100 / (1 + rs)))

    return [None] + rsis  # align to prices


def sma(values: List[float], length: int) -> List[float]:
    if len(values) < length:
        return []
    out = [None] * (length - 1)
    s = sum(values[:length])
    out.append(s / length)
    for i in range(length, len(values)):
        s += values[i] - values[i - length]
        out.append(s / length)
    return out


# =========================
# STRATEGY
# =========================
def build_candidate(symbol: str) -> Optional[Candidate]:
    candles = get_klines(symbol, INTERVAL, KLINE_LIMIT)
    if len(candles) < max(EMA_LEN, RSI_LEN + 1, VOL_LEN, BREAKOUT_LOOKBACK + 1) + 2:
        return None

    # Use only CLOSED candles
    closes = [c["close"] for c in candles[:-1]]
    highs = [c["high"] for c in candles[:-1]]
    vols = [c["volume"] for c in candles[:-1]]

    ema_vals = ema(closes, EMA_LEN)
    rsi_vals = rsi(closes, RSI_LEN)
    vol_sma = sma(vols, VOL_LEN)

    if not ema_vals or not rsi_vals or not vol_sma:
        return None

    i = len(closes) - 1
    last_close = closes[i]
    last_ema = ema_vals[i]
    last_rsi = rsi_vals[i]
    last_vol = vols[i]
    last_vol_avg = vol_sma[i]
    resistance = max(highs[max(0, i - BREAKOUT_LOOKBACK):i])

    trend_ok = last_ema is not None and last_close > last_ema
    rsi_ok = last_rsi is not None and last_rsi > RSI_MIN
    vol_ok = last_vol_avg is not None and last_vol > last_vol_avg * VOL_MULT
    breakout_ok = last_close > resistance

    if not (trend_ok and rsi_ok and vol_ok and breakout_ok):
        return None

    # Simple score for ranking
    score = 0.0
    score += min((last_rsi - RSI_MIN) / 10.0, 3.0)
    score += min((last_vol / max(last_vol_avg, 1e-9)) - VOL_MULT, 3.0)
    score += min(((last_close / resistance) - 1) * 100, 2.0)
    score += min(((last_close / last_ema) - 1) * 100, 2.0)

    return Candidate(
        symbol=symbol,
        close=last_close,
        ema=float(last_ema),
        rsi=float(last_rsi),
        volume=last_vol,
        vol_avg=float(last_vol_avg),
        resistance=resistance,
        score=score,
    )


def scan_best_symbol() -> Optional[Candidate]:
    candidates = []
    for symbol in SYMBOLS:
        try:
            c = build_candidate(symbol)
            if c:
                candidates.append(c)
        except Exception as exc:
            log(f"{symbol} scan error: {exc}")

    if not candidates:
        return None
    candidates.sort(key=lambda x: x.score, reverse=True)
    return candidates[0]


# =========================
# ORDERS
# =========================
def place_market_buy(symbol: str, quote_amount: float) -> dict:
    params = {
        "symbol": symbol,
        "side": "BUY",
        "type": "MARKET",
        "quoteOrderQty": f"{quote_amount:.2f}",
        "newOrderRespType": "FULL",
    }

    if DRY_RUN or USE_TEST_ORDER:
        log(f"DRY RUN / TEST ORDER BUY {symbol} {quote_amount:.2f} USDT")
        if USE_TEST_ORDER:
            return signed_request("POST", "/api/v3/order/test", params)
        return {"dryRun": True, "symbol": symbol, "quoteOrderQty": quote_amount}

    return signed_request("POST", "/api/v3/order", params)


def place_oco_sell(symbol: str, quantity: Decimal, entry_price: Decimal, filt: SymbolFilters) -> dict:
    take_profit = round_price(entry_price * Decimal(str(1 + TAKE_PROFIT_PCT)), filt)
    stop_price = round_price(entry_price * Decimal(str(1 - STOP_LOSS_PCT)), filt)
    stop_limit_price = round_price(stop_price * Decimal(str(1 - STOP_LIMIT_BUFFER_PCT)), filt)
    sell_qty = round_qty(quantity, filt)

    if sell_qty <= 0:
        raise RuntimeError("Rounded sell quantity is zero.")
    if stop_limit_price <= 0 or stop_price <= 0 or take_profit <= 0:
        raise RuntimeError("Invalid OCO prices.")

    params = {
        "symbol": symbol,
        "side": "SELL",
        "quantity": str(sell_qty),
        "aboveType": "LIMIT_MAKER",
        "abovePrice": str(take_profit),
        "belowType": "STOP_LOSS_LIMIT",
        "belowStopPrice": str(stop_price),
        "belowPrice": str(stop_limit_price),
        "belowTimeInForce": "GTC",
        "newOrderRespType": "RESULT",
    }

    if DRY_RUN:
        log(
            f"DRY RUN OCO SELL {symbol} qty={sell_qty} tp={take_profit} stop={stop_price} stopLimit={stop_limit_price}"
        )
        return {"dryRun": True, "symbol": symbol, "quantity": str(sell_qty)}

    return signed_request("POST", "/api/v3/orderList/oco", params)


def extract_fill_price_and_qty(order_resp: dict, fallback_close: float) -> Tuple[Decimal, Decimal]:
    if order_resp.get("dryRun"):
        # approximate for dry run
        qty = Decimal(str(QUOTE_AMOUNT_USDT / fallback_close))
        price = Decimal(str(fallback_close))
        return price, qty

    executed_qty = Decimal(order_resp.get("executedQty", "0"))
    cumm_quote_qty = Decimal(order_resp.get("cummulativeQuoteQty", "0"))
    if executed_qty > 0 and cumm_quote_qty > 0:
        avg_price = cumm_quote_qty / executed_qty
        return avg_price, executed_qty

    fills = order_resp.get("fills", [])
    if fills:
        total_qty = sum(Decimal(f["qty"]) for f in fills)
        total_quote = sum(Decimal(f["qty"]) * Decimal(f["price"]) for f in fills)
        if total_qty > 0:
            return total_quote / total_qty, total_qty

    return Decimal(str(fallback_close)), Decimal("0")


def execute_trade(candidate: Candidate) -> None:
    filt = get_symbol_filters(candidate.symbol)
    min_notional = float(filt.min_notional)

    if QUOTE_AMOUNT_USDT < min_notional:
        raise RuntimeError(
            f"{candidate.symbol}: QUOTE_AMOUNT_USDT ({QUOTE_AMOUNT_USDT}) is below MIN_NOTIONAL ({min_notional})"
        )

    buy_resp = place_market_buy(candidate.symbol, QUOTE_AMOUNT_USDT)
    fill_price, raw_qty = extract_fill_price_and_qty(buy_resp, candidate.close)
    qty = round_qty(raw_qty, filt)
    if qty <= 0:
        # derive qty from quote size for dry run
        qty = round_qty(Decimal(str(QUOTE_AMOUNT_USDT)) / Decimal(str(candidate.close)), filt)

    msg = (
        f"AL Sinyali / BUY\n"
        f"Coin: {candidate.symbol}\n"
        f"Fiyat: {candidate.close:.6f}\n"
        f"EMA{EMA_LEN}: {candidate.ema:.6f}\n"
        f"RSI: {candidate.rsi:.2f}\n"
        f"Skor: {candidate.score:.2f}\n"
        f"İşlem modu: {'DRY RUN' if DRY_RUN else ('TEST ORDER' if USE_TEST_ORDER else 'LIVE')}"
    )
    log(msg.replace("\n", " | "))
    telegram_send(msg)

    # In TEST ORDER mode there is no fill, so skip OCO placement
    if USE_TEST_ORDER and not DRY_RUN:
        log("USE_TEST_ORDER active: market order validated only, OCO not placed.")
        telegram_send("USE_TEST_ORDER aktif: market order doğrulandı, OCO yerleştirilmedi.")
        return

    oco_resp = place_oco_sell(candidate.symbol, qty, fill_price, filt)

    tp = float(fill_price) * (1 + TAKE_PROFIT_PCT)
    sl = float(fill_price) * (1 - STOP_LOSS_PCT)
    msg2 = (
        f"OCO Çıkış Yerleştirildi\n"
        f"Coin: {candidate.symbol}\n"
        f"Miktar: {qty}\n"
        f"Giriş ort.: {float(fill_price):.6f}\n"
        f"Hedef: {tp:.6f}\n"
        f"Stop: {sl:.6f}\n"
        f"Mod: {'DRY RUN' if DRY_RUN else 'LIVE'}"
    )
    log(msg2.replace("\n", " | "))
    telegram_send(msg2)


# =========================
# MAIN LOOP
# =========================
def main() -> None:
    log(f"Starting bot | symbols={SYMBOLS} | interval={INTERVAL} | dry_run={DRY_RUN} | testnet={USE_TESTNET}")
    telegram_send(f"Bot başladı | interval={INTERVAL} | dry_run={DRY_RUN} | symbols={', '.join(SYMBOLS)}")

    while True:
        try:
            held = get_open_spot_positions() if API_KEY and API_SECRET else []
            if held:
                log(f"Open/held spot asset detected, skipping new entries: {held}")
            else:
                best = scan_best_symbol()
                if best:
                    log(
                        f"Best candidate: {best.symbol} close={best.close:.6f} rsi={best.rsi:.2f} "
                        f"vol={best.volume:.2f}/{best.vol_avg:.2f} score={best.score:.2f}"
                    )
                    execute_trade(best)
                else:
                    log("No valid breakout candidate this cycle.")
        except Exception as exc:
            log(f"Main loop error: {exc}")
            telegram_send(f"Bot hata verdi: {exc}")

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
