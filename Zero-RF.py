import requests
import pandas as pd
import sqlite3
import time
from datetime import datetime, timedelta
import numpy as np

# ماژول warnings را برای نادیده گرفتن هشدارهای آینده اضافه می‌کنیم
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# --- 1. تنظیمات اصلی ---
SYMBOLS_TO_ANALYZE = [
    "BTCUSDT", "ETHUSDT", "XRPUSDT", "BNBUSDT", "SOLUSDT", "TRXUSDT", 
    "DOGEUSDT", "ADAUSDT", "LINKUSDT", "WBTCUSDT", "XLMUSDT", "SUIUSDT", 
    "BCHUSDT", "OKBUSDT", "HBARUSDT", "AVAXUSDT", "LTCUSDT", "TONUSDT", 
    "SHIBUSDT", "UNIUSDT", "DOTUSDT", "XMRUSDT", "CROUSDT", "AAVEUSDT", 
    "PEPEUSDT", "MNTUSDT", "ENAUSDT", "TAOUSDT", "ETCUSDT", "NEARUSDT", 
    "APTUSDT", "ICPUSDT", "ARBUSDT", "POLUSDT", "KASUSDT", "CETUSDT"
]
RESOLUTIONS_TO_ANALYZE = [60]
CANDLE_COUNT = 300 

# --- تنظیمات اندیکاتور Range Filter ---
RF_SETTINGS = {
    'f_type': "Type 1", 'mov_src': "Close", 'rng_qty': 2.618,
    'rng_scale': "Average Change", 'rng_per': 14, 'smooth_range': True,
    'smooth_per': 27, 'av_vals': True, 'av_samples': 2
}

# --- تنظیمات تلگرام ---
TELEGRAM_BOT_TOKEN = "7435237309:AAEAXXkce1VU8Wk-NqxX1v6VKnSMaydbErs"
TELEGRAM_CHAT_ID = "-1002460571945"

DB_FILE = "coinex_analysis_telegram.db"

# --- 2. توابع ---

def send_telegram_signal(bot_token, chat_id, message, reply_to_message_id=None):
    """یک پیام سیگنال به تلگرام ارسال کرده و آیدی پیام جدید را برمی‌گرداند."""
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        'chat_id': chat_id,
        'text': message,
        'parse_mode': 'HTML'
    }
    if reply_to_message_id:
        payload['reply_to_message_id'] = reply_to_message_id
    
    try:
        response = requests.post(url, json=payload, timeout=10)
        response.raise_for_status()
        data = response.json()
        if data.get('ok'):
            print(f"✅ پیام با موفقیت به تلگرام ارسال شد.")
            return data['result']['message_id']
        else:
            print(f"❌ خطای تلگرام: {data.get('description')}")
            return None
    except requests.exceptions.RequestException as e:
        print(f"❌ خطا در ارسال پیام به تلگرام: {e}")
        return None

def convert_resolution_to_period(resolution_minutes):
    if resolution_minutes < 60: return f"{resolution_minutes}min"
    elif resolution_minutes >= 60: return f"{resolution_minutes // 60}hour"
    return None

def conditional_ema(source, condition, length):
    alpha = 2 / (length + 1)
    ema_values = pd.Series(np.nan, index=source.index)
    last_ema = np.nan
    for i in range(len(source)):
        if condition.iloc[i]:
            if np.isnan(last_ema): last_ema = source.iloc[i]
            else: last_ema = (source.iloc[i] - last_ema) * alpha + last_ema
        ema_values.iloc[i] = last_ema
    return ema_values.ffill()

def fetch_coinex_data(market, resolution, limit):
    url = "https://api.coinex.com/v2/spot/kline"
    period = convert_resolution_to_period(resolution)
    if not period: return None
    params = {'market': market, 'period': period, 'limit': limit}
    print(f"در حال دریافت داده‌ها برای {market} | تایم فریم: {period}...")
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        if data.get('code') != 0 or not data.get('data'): return None
        df = pd.DataFrame(data['data'])
        df = df[['created_at', 'open', 'high', 'low', 'close', 'volume']]
        df.rename(columns={'created_at': 'timestamp'}, inplace=True)
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        for col in ['open', 'high', 'low', 'close', 'volume']: df[col] = pd.to_numeric(df[col])
        df.set_index('timestamp', inplace=True)
        return df
    except Exception as e:
        print(f"--> خطای دریافت داده: {e}")
        return None

def calculate_range_filter(df, settings):
    h_val = df['high'] if settings['mov_src'] == 'Wicks' else df['close']
    l_val = df['low'] if settings['mov_src'] == 'Wicks' else df['close']
    avg_price = (h_val + l_val) / 2
    ac = abs(avg_price - avg_price.shift(1)).ewm(span=settings['rng_per'], adjust=False).mean()
    rng = settings['rng_qty'] * ac
    if settings['smooth_range']: rng = rng.ewm(span=settings['smooth_per'], adjust=False).mean()
    filt_raw = pd.Series(np.nan, index=df.index)
    filt_raw.iloc[0] = avg_price.iloc[0]
    for i in range(1, len(df)):
        prev_filt = filt_raw.iloc[i-1]
        r = rng.iloc[i]
        if h_val.iloc[i] - r > prev_filt: filt_raw.iloc[i] = h_val.iloc[i] - r
        elif l_val.iloc[i] + r < prev_filt: filt_raw.iloc[i] = l_val.iloc[i] + r
        else: filt_raw.iloc[i] = prev_filt
    if settings['av_vals']:
        condition = (filt_raw != filt_raw.shift(1))
        filt = conditional_ema(filt_raw, condition, settings['av_samples'])
    else: filt = filt_raw
    df['filter'] = filt
    df['fdir'] = 0
    df.loc[df['filter'] > df['filter'].shift(1), 'fdir'] = 1
    df.loc[df['filter'] < df['filter'].shift(1), 'fdir'] = -1
    df['fdir'] = df['fdir'].replace(0, method='ffill').astype(int)
    upward = (df['fdir'] == 1)
    downward = (df['fdir'] == -1)
    long_cond = (df['close'] > df['filter']) & upward
    short_cond = (df['close'] < df['filter']) & downward
    cond_ini = pd.Series(0, index=df.index)
    for i in range(1, len(df)):
        if long_cond.iloc[i]: cond_ini.iloc[i] = 1
        elif short_cond.iloc[i]: cond_ini.iloc[i] = -1
        else: cond_ini.iloc[i] = cond_ini.iloc[i-1]
    long_condition = long_cond & (cond_ini.shift(1) == -1)
    short_condition = short_cond & (cond_ini.shift(1) == 1)
    df['signal'] = "NO_SIGNAL"
    df.loc[long_condition, 'signal'] = "BUY"
    df.loc[short_condition, 'signal'] = "SELL"
    return df

def store_in_db(df, table_name, db_file):
    try:
        with sqlite3.connect(db_file) as conn:
            df.to_sql(table_name, conn, if_exists='replace', index=True)
        print(f"--> نتایج در جدول '{table_name}' ذخیره شد.")
    except Exception as e:
        print(f"--> خطا در ذخیره‌سازی دیتابیس: {e}")

# --- 3. حلقه اصلی برنامه ---
if __name__ == "__main__":
    last_signal_message_ids = {}
    
    print("🚀 ربات تحلیلگر شروع به کار کرد...")
    
    # --- کد جدید برای ارسال پیام استارت ---
    startup_message = (
        f"✅ <b>Bot Started Successfully!</b>\n\n"
        f"<b>Time:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    send_telegram_signal(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, startup_message)
    # ------------------------------------
    
    while True:
        print(f"\nچرخه تحلیل در ساعت {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} شروع شد.")
        for symbol in SYMBOLS_TO_ANALYZE:
            print(f"\n{'='*20} پردازش {symbol} {'='*20}")
            for resolution in RESOLUTIONS_TO_ANALYZE:
                ohlc_df = fetch_coinex_data(symbol, resolution, CANDLE_COUNT)
                if ohlc_df is not None and not ohlc_df.empty:
                    analysis_df = calculate_range_filter(ohlc_df, RF_SETTINGS)
                    table_name = f"{symbol}_{resolution}m_analysis"
                    store_in_db(analysis_df, table_name, DB_FILE)
                    
                    last_candle = analysis_df.iloc[-1]
                    last_signal = last_candle['signal']
                    
                    if last_signal in ["BUY", "SELL"]:
                        key = f"{symbol}_{resolution}m"
                        
                        signal_emoji = "🟢" if last_signal == "BUY" else "🔴"
                        message = (
                            f"{signal_emoji} <b>New Signal!</b> {signal_emoji}\n\n"
                            f"<b>Symbol:</b> #{symbol}\n"
                            f"<b>Timeframe:</b> {resolution} min\n"
                            f"<b>Signal:</b> {last_signal}\n"
                            f"<b>Price:</b> {last_candle['close']}\n"
                            f"<b>Time:</b> {last_candle.name.strftime('%Y-%m-%d %H:%M')}"
                        )
                        
                        previous_message_id = last_signal_message_ids.get(key)
                        
                        new_message_id = send_telegram_signal(
                            TELEGRAM_BOT_TOKEN, 
                            TELEGRAM_CHAT_ID, 
                            message, 
                            reply_to_message_id=previous_message_id
                        )
                        
                        if new_message_id:
                            last_signal_message_ids[key] = new_message_id
            
            time.sleep(2)

        sleep_minutes = 15
        print(f"\n✅ تحلیل تمام شد. در حال استراحت به مدت {sleep_minutes} دقیقه...")
        time.sleep(sleep_minutes * 60)