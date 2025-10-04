# bot_mt5.py
import os, time, math, json, threading
from datetime import datetime, timedelta
from dotenv import load_dotenv

import pandas as pd
import MetaTrader5 as mt5
from telegram import Bot
import matplotlib.pyplot as plt  # optional chart
# NOTE: matplotlib default style used (do not set custom colors)

load_dotenv()

# ---------- Config from .env ----------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

PAIRS = [p.strip() for p in os.getenv("PAIRS", "EURUSD").split(",")]
TIMEFRAME_MIN = int(os.getenv("TIMEFRAME", "1"))   # minutes: 1,5,15...
BARS = int(os.getenv("BARS", "300"))

POLL_SECONDS = int(os.getenv("POLL_SECONDS", "20"))
SUMMARY_MINUTES = int(os.getenv("SUMMARY_MINUTES", "60"))

ENABLE_MT5 = os.getenv("ENABLE_MT5", "1") == "1"
AUTO_EXECUTE = os.getenv("AUTO_EXECUTE", "0") == "1"
CONFIRM_BEFORE_EXECUTE = os.getenv("CONFIRM_BEFORE_EXECUTE", "1") == "1"
RISK_PERCENT = float(os.getenv("RISK_PERCENT", "1.0"))
SL_PIPS = int(os.getenv("SL_PIPS", "20"))
TP_PIPS = int(os.getenv("TP_PIPS", "40"))
MAX_DAILY_LOSS_PCT = float(os.getenv("MAX_DAILY_LOSS_PCT", "3.0"))

SIGNALS_LOG = os.getenv("SIGNALS_LOG", "signals_log.json")
TRADES_LOG = os.getenv("TRADES_LOG", "trades_log.json")
TMP_DIR = os.getenv("TMP_DIR", "tmp_charts")

# ---------- Clients ----------
bot = Bot(token=TELEGRAM_BOT_TOKEN)

# ---------- Utilities ----------
def tf_to_mt5_const(minutes:int):
    # Map minutes to mt5 timeframe constants
    if minutes == 1: return mt5.TIMEFRAME_M1
    if minutes == 5: return mt5.TIMEFRAME_M5
    if minutes == 15: return mt5.TIMEFRAME_M15
    if minutes == 30: return mt5.TIMEFRAME_M30
    if minutes == 60: return mt5.TIMEFRAME_H1
    if minutes == 240: return mt5.TIMEFRAME_H4
    if minutes == 1440: return mt5.TIMEFRAME_D1
    return mt5.TIMEFRAME_M1

def append_json(fname, entry):
    arr = []
    try:
        if os.path.exists(fname):
            with open(fname,"r") as f: arr = json.load(f)
    except Exception:
        arr = []
    arr.append(entry)
    with open(fname,"w") as f: json.dump(arr, f, default=str)

def read_since_minutes(fname, minutes):
    if not os.path.exists(fname): return []
    try:
        with open(fname,"r") as f: arr = json.load(f)
    except Exception:
        return []
    cutoff = datetime.utcnow() - timedelta(minutes=minutes)
    res = []
    for e in arr:
        try:
            t = datetime.fromisoformat(e.get("time"))
        except Exception:
            continue
        if t >= cutoff:
            res.append(e)
    return res

# ---------- Indicators (internal) ----------
def ema(series: pd.Series, period:int):
    return series.ewm(span=period, adjust=False).mean()

def rsi(series: pd.Series, period:int=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1*delta.clip(upper=0)
    ma_up = up.ewm(com=period-1, adjust=False).mean()
    ma_down = down.ewm(com=period-1, adjust=False).mean()
    rs = ma_up / ma_down.replace(0, pd.NA)
    res = 100 - (100 / (1 + rs))
    return res.fillna(50)

def qqe_mod(series: pd.Series, rsi_period:int=14, fast:int=5, slow:int=14):
    r = rsi(series, rsi_period)
    fast_s = r.ewm(span=fast, adjust=False).mean()
    slow_s = r.ewm(span=slow, adjust=False).mean()
    diff = fast_s - slow_s
    denom = diff.abs().rolling(rsi_period, min_periods=1).max().replace(0,1)
    norm = 50 + (diff / denom) * 50
    return norm.fillna(50)

# ---------- MT5 helpers ----------
def mt5_init():
    if not ENABLE_MT5:
        print("MT5 disabled by config.")
        return False
    ok = mt5.initialize()
    if not ok:
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    print("MT5 initialized")
    return True

def mt5_shutdown():
    try: mt5.shutdown()
    except: pass

def get_account_info():
    info = mt5.account_info()
    if info is None:
        raise RuntimeError("MT5 account_info() None — terminal not logged in?")
    return info

def symbol_info_or_raise(sym):
    si = mt5.symbol_info(sym)
    if si is None: raise RuntimeError(f"Symbol {sym} not found in MT5 MarketWatch")
    return si

def pip_value_per_lot(si):
    # approximate pip value per lot in account currency
    # pip = point * 10 for 5-digit quotes; uses contract size if available
    point = si.point
    pip = point * 10
    contract = getattr(si, "trade_contract_size", None) or getattr(si, "contract_size", None) or 100000
    return contract * pip

def round_volume_to_step(vol, step, min_v):
    if step <= 0: return round(max(vol, min_v),2)
    steps = math.floor((vol - min_v)/step) if vol>min_v else 0
    return round(max(min_v + steps*step, min_v), 2)

def calculate_lots(symbol_mt5, risk_pct, stop_loss_pips):
    si = symbol_info_or_raise(symbol_mt5)
    account = get_account_info()
    balance = float(account.balance)
    risk_amount = balance * (risk_pct/100.0)
    pip_val_per_lot = pip_value_per_lot(si)
    if pip_val_per_lot <= 0:
        return getattr(si, "volume_min", 0.01)
    lots = risk_amount / (stop_loss_pips * pip_val_per_lot)
    min_vol = getattr(si, "volume_min", 0.01)
    max_vol = getattr(si, "volume_max", 100.0)
    step = getattr(si, "volume_step", 0.01) or 0.01
    lots = max(lots, min_vol)
    lots = min(lots, max_vol)
    lots = round_volume_to_step(lots, step, min_vol)
    return float(lots)

def place_market_order(symbol_mt5, side, volume, sl_pips, tp_pips):
    if not mt5.symbol_select(symbol_mt5 := symbol_mt5 := symbol_mt5 if False else symbol_mt5):
        pass  # placeholder to satisfy linter (we override below)
    # real code below
def place_market_order(symbol_mt5, side, volume, sl_pips, tp_pips):
    if not mt5.symbol_select(symbol_mt5, True):
        raise RuntimeError(f"symbol_select failed {symbol_mt5}")
    si = symbol_info_or_raise(symbol_mt5)
    tick = mt5.symbol_info_tick(symbol_mt5)
    if tick is None: raise RuntimeError("No tick")
    price = float(tick.ask) if side=="BUY" else float(tick.bid)
    point = si.point
    pip = point * 10
    if side=="BUY":
        sl_price = price - sl_pips * pip
        tp_price = price + tp_pips * pip
        order_type = mt5.ORDER_TYPE_BUY
    else:
        sl_price = price + sl_pips * pip
        tp_price = price - tp_pips * pip
        order_type = mt5.ORDER_TYPE_SELL
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol_mt5,
        "volume": float(volume),
        "type": order_type,
        "price": price,
        "sl": float(round(sl_price, si.digits)),
        "tp": float(round(tp_price, si.digits)),
        "deviation": 20,
        "magic": 324567,
        "comment": "auto-signal",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    if result is None:
        raise RuntimeError("order_send returned None")
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        raise RuntimeError(f"Order failed retcode={result.retcode} comment={getattr(result,'comment',None)}")
    return result

# ---------- Data & signal ----------
def fetch_mt5_candles(symbol, minutes, bars):
    tf = tf_to_mt5_const(minutes)
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)
    if rates is None or len(rates)==0:
        raise RuntimeError(f"No rates for {symbol}")
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.rename(columns={'time':'datetime','close':'close','open':'open','high':'high','low':'low'}, inplace=True)
    return df

def generate_signal_and_meta(df):
    close = df['close']
    e8 = ema(close,8).iloc[-1]
    e21 = ema(close,21).iloc[-1]
    r = rsi(close,14).iloc[-1]
    q = qqe_mod(close).iloc[-1]
    bullish = (e8 > e21) and (r > 50) and (q > 52)
    bearish = (e8 < e21) and (r < 50) and (q < 48)
    if bullish: sig="BUY"
    elif bearish: sig="SELL"
    else: sig="HOLD"
    return sig, e8, e21, r, q

def confidence_level(e8,e21,r,q):
    score = 0
    ema_diff = abs(e8-e21)
    score += min(ema_diff * 10000, 30)  # scaled for decimal FX
    if r>70 or r<30: score += 30
    elif r>60 or r<40: score += 20
    else: score += 10
    if q>55 or q<45: score += 30
    else: score += 15
    return round(min(score,100),1)

# ---------- Chart (optional) ----------
def save_chart(df, symbol, out_path):
    dfc = df.tail(100).reset_index(drop=True)
    plt.figure(figsize=(10,6))
    plt.plot(dfc['datetime'], dfc['close'], label='Close')
    plt.plot(dfc['datetime'], ema(dfc['close'],8), label='EMA8')
    plt.plot(dfc['datetime'], ema(dfc['close'],21), label='EMA21')
    plt.title(f"{symbol} last {len(dfc)} candles")
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()

# ---------- Execution guard ----------
def daily_loss_exceeded(max_loss_pct, trades_log):
    if not os.path.exists(trades_log): return False
    try:
        with open(trades_log,"r") as f: logs = json.load(f)
    except Exception:
        return False
    today = datetime.utcnow().date()
    pl = 0.0; start_balance = None
    for t in logs:
        try: tt = datetime.fromisoformat(t.get("time"))
        except: continue
        if tt.date() == today:
            pl += float(t.get("pnl",0.0)) if t.get("pnl") is not None else 0.0
            if start_balance is None:
                start_balance = float(t.get("balance_before",0.0) or 0.0)
    if start_balance is None or start_balance <= 0: return False
    loss_pct = (-pl / start_balance)*100 if pl < 0 else 0.0
    return loss_pct >= max_loss_pct

# ---------- Main send & maybe-exec ----------
def send_signal_and_exec(symbol, df, sig, conf):
    timestr = df['datetime'].iloc[-1].strftime("%Y-%m-%d %H:%M:%S")
    text = f"📊 Auto Forex Signal\nPair: {symbol}\nTF: {TIMEFRAME_MIN}m\nTime(UTC): {timestr}\nSignal: {sig}\nConfidence: {conf}%"
    # chart
    outp = f"{TMP_DIR}/{symbol}_{int(time.time())}.png"
    try:
        save_chart(df, symbol, outp)
        with open(outp,"rb") as img:
            bot.send_photo(chat_id=TELEGRAM_CHAT_ID, photo=img, caption=text)
    except Exception:
        bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=text)
    # log signal
    append_json(SIGNALS_LOG, {"pair":symbol,"time":datetime.utcnow().isoformat(),"signal":sig,"confidence":conf})
    # try exec
    if sig in ("BUY","SELL") and ENABLE_MT5 and AUTO_EXECUTE:
        if daily_loss_exceeded(MAX_DAILY_LOSS_PCT, TRADES_LOG):
            bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=f"⚠️ Auto-exec blocked: daily loss > {MAX_DAILY_LOSS_PCT}%")
            return
        symbol_mt5 = symbol  # already MT5 format expected
        try:
            lots = calculate_lots(symbol_mt5, RISK_PERCENT, SL_PIPS)
        except Exception as e:
            bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=f"⚠️ Lot calc failed for {symbol_mt5}: {e}")
            return
        if CONFIRM_BEFORE_EXECUTE:
            bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=f"[CONFIRM] Would execute {sig} {symbol_mt5} lots={lots} SL={SL_PIPS} TP={TP_PIPS}. Set CONFIRM_BEFORE_EXECUTE=0 & AUTO_EXECUTE=1 to enable.")
            append_json(TRADES_LOG, {"time":datetime.utcnow().isoformat(),"pair":symbol_mt5,"signal":sig,"lots":lots,"status":"confirm"})
            return
        # place market order
        try:
            res = place_market_order(symbol_mt5, sig, lots, SL_PIPS, TP_PIPS)
            # best-effort fetch balance after
            try:
                bal = float(get_account_info().balance)
            except: bal = None
            entry = {"time":datetime.utcnow().isoformat(),"pair":symbol_mt5,"signal":sig,"lots":lots,"result":str(res._asdict() if hasattr(res,"_asdict") else res),"balance_after":bal}
            append_json(TRADES_LOG, entry)
            bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=f"✅ Executed {sig} {symbol_mt5} lots={lots}")
        except Exception as e:
            bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=f"❌ Execution failed for {symbol_mt5}: {e}")
            append_json(TRADES_LOG, {"time":datetime.utcnow().isoformat(),"pair":symbol_mt5,"signal":sig,"error":str(e)})
    else:
        # not executing (either HOLD or AUTO_EXECUTE disabled)
        pass

# ---------- Workers ----------
def pair_worker(symbol):
    last_signal = None
    while True:
        try:
            df = fetch_mt5_candles(symbol, TIMEFRAME_MIN, BARS)
            sig,e8,e21,r,q = generate_signal_and_meta(df)
            if sig in ("BUY","SELL") and sig != last_signal:
                conf = confidence_level(e8,e21,r,q)
                send_signal_and_exec(symbol, df, sig, conf)
                last_signal = sig
            time.sleep(POLL_SECONDS)
        except Exception as ex:
            print(f"[{symbol}] error:", ex)
            time.sleep(5)

def summary_worker():
    while True:
        try:
            ents = read_since_minutes(SIGNALS_LOG, SUMMARY_MINUTES)
            if not ents:
                bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=f"⏱ Summary: No signals last {SUMMARY_MINUTES} minutes.")
            else:
                by = {}
                for e in ents:
                    p = e.get("pair"); by.setdefault(p, []).append(e)
                parts = [f"⏱ Summary (last {SUMMARY_MINUTES} min):"]
                for p, lst in by.items():
                    total = len(lst); buy=sum(1 for x in lst if x.get("signal")=="BUY"); sell=sum(1 for x in lst if x.get("signal")=="SELL")
                    avgc = round(sum(x.get("confidence",0) for x in lst)/total,1)
                    parts.append(f"{p}: total {total} | BUY {buy} | SELL {sell} | avg conf {avgc}%")
                bot.send_message(chat_id=TELEGRAM_CHAT_ID, text="\n".join(parts))
        except Exception as e:
            print("summary error:", e)
        time.sleep(SUMMARY_MINUTES*60)

# ---------- Main ----------
def main():
    os.makedirs(TMP_DIR, exist_ok=True)
    if ENABLE_MT5:
        try:
            mt5_init()
            try:
                acc = get_account_info()
                print("MT5 account:", acc.login, "balance:", acc.balance)
            except Exception as e:
                print("Warning: cannot read account info:", e)
        except Exception as e:
            print("MT5 init failed, running signal-only:", e)
    # start workers
    for s in PAIRS:
        t = threading.Thread(target=pair_worker, args=(s,), daemon=True)
        t.start()
    st = threading.Thread(target=summary_worker, daemon=True)
    st.start()
    print("Workers started for:", PAIRS)
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        mt5_shutdown()

if __name__ == "__main__":
    main()
