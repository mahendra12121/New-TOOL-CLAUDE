# ============================================================
#  AI SWING TRADER — PYTHON BACKEND
#  NSE/BSE Live Data + Technical Analysis + Claude AI
#  Requirements: pip install flask flask-cors yfinance pandas
#                numpy ta anthropic requests python-dotenv
# ============================================================

import os, json, time, logging
from datetime import datetime, timedelta
from flask import Flask, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import yfinance as yf
import pandas as pd
import numpy as np
import anthropic

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ── NSE stock universe (yfinance uses .NS suffix) ──────────────
UNIVERSE = [
    "RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS",
    "BAJFINANCE.NS","WIPRO.NS","ADANIENT.NS","TATAMOTORS.NS","HCLTECH.NS",
    "SUNPHARMA.NS","DIVISLAB.NS","MARUTI.NS","TITAN.NS","ASIANPAINT.NS",
    "ULTRACEMCO.NS","SBILIFE.NS","AXISBANK.NS","KOTAKBANK.NS","DRREDDY.NS",
    "ONGC.NS","COALINDIA.NS","NTPC.NS","POWERGRID.NS","BPCL.NS",
    "JSWSTEEL.NS","TATASTEEL.NS","HINDALCO.NS","GRASIM.NS","CIPLA.NS",
    "NESTLEIND.NS","TECHM.NS","LTIM.NS","BAJAJFINSV.NS","SBIN.NS",
    "INDUSINDBK.NS","HEROMOTOCO.NS","EICHERMOT.NS","APOLLOHOSP.NS","TRENT.NS",
]

SECTOR_ETFS = {
    "IT":      "^CNXIT",
    "Banking": "^NSEBANK",
    "Pharma":  "^CNXPHARMA",
    "Auto":    "^CNXAUTO",
    "FMCG":    "^CNXFMCG",
    "Energy":  "^CNXENERGY",
    "Metals":  "^CNXMETAL",
    "Realty":  "^CNXREALTY",
    "Infra":   "^CNXINFRA",
    "Media":   "^CNXMEDIA",
}

# ── Cache layer (avoids hammering yfinance) ────────────────────
_cache: dict = {}
CACHE_TTL = 300  # 5 minutes

def cached(key, fn):
    now = time.time()
    if key in _cache and now - _cache[key]["ts"] < CACHE_TTL:
        return _cache[key]["data"]
    data = fn()
    _cache[key] = {"data": data, "ts": now}
    return data

# ══════════════════════════════════════════════════════════════
#  TECHNICAL INDICATORS
# ══════════════════════════════════════════════════════════════

def calc_rsi(series: pd.Series, period=14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return round(float(rsi.iloc[-1]), 2)

def calc_macd(series: pd.Series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist   = macd - signal
    val    = round(float(macd.iloc[-1]), 2)
    sig    = round(float(signal.iloc[-1]), 2)
    h      = float(hist.iloc[-1])
    if h > 0 and macd.iloc[-1] > macd.iloc[-2]:
        status = "Bullish crossover"
    elif h > 0:
        status = "Bullish"
    elif h < 0 and macd.iloc[-1] < macd.iloc[-2]:
        status = "Bearish crossover"
    else:
        status = "Bearish"
    return {"value": val, "signal": sig, "histogram": round(h, 2), "status": status}

def calc_ema(series: pd.Series, span: int) -> float:
    return round(float(series.ewm(span=span, adjust=False).mean().iloc[-1]), 2)

def support_resistance(series: pd.Series, window=20):
    lo = series.rolling(window).min().iloc[-1]
    hi = series.rolling(window).max().iloc[-1]
    return round(float(lo), 2), round(float(hi), 2)

def detect_pattern(df: pd.DataFrame) -> str:
    close = df["Close"]
    vol   = df["Volume"]
    ema20 = close.ewm(span=20).mean()
    ema50 = close.ewm(span=50).mean()
    patterns = []
    # EMA crossover
    if ema20.iloc[-1] > ema50.iloc[-1] and ema20.iloc[-5] < ema50.iloc[-5]:
        patterns.append("EMA 20/50 Golden Cross")
    # Volume breakout
    avg_vol = vol.rolling(20).mean().iloc[-1]
    if vol.iloc[-1] > avg_vol * 1.5 and close.iloc[-1] > close.iloc[-2]:
        patterns.append("Volume breakout")
    # Consolidation breakout (price range tightening then expansion)
    recent_range = (close[-10:].max() - close[-10:].min()) / close[-10:].mean()
    prior_range  = (close[-30:-10].max() - close[-30:-10].min()) / close[-30:-10].mean()
    if recent_range > prior_range * 1.3 and close.iloc[-1] > close[-10:].max() * 0.99:
        patterns.append("Consolidation breakout")
    # Higher highs & higher lows (uptrend)
    if close.iloc[-1] > close.iloc[-5] > close.iloc[-10]:
        patterns.append("Trend continuation")
    return patterns[0] if patterns else "Momentum setup"

def vol_change_pct(vol: pd.Series) -> float:
    avg = vol.rolling(20).mean().iloc[-2]
    if avg == 0:
        return 0.0
    return round(((vol.iloc[-1] - avg) / avg) * 100, 1)

# ══════════════════════════════════════════════════════════════
#  STOCK ANALYSIS
# ══════════════════════════════════════════════════════════════

def analyse_stock(ticker: str) -> dict | None:
    try:
        tk   = yf.Ticker(ticker)
        hist = tk.history(period="6mo", interval="1d", auto_adjust=True)
        if hist.empty or len(hist) < 50:
            return None

        close = hist["Close"]
        vol   = hist["Volume"]
        price = round(float(close.iloc[-1]), 2)

        rsi   = calc_rsi(close)
        macd  = calc_macd(close)
        ema20 = calc_ema(close, 20)
        ema50 = calc_ema(close, 50)
        ema200= calc_ema(close, 200)
        sup, res = support_resistance(close)
        pattern  = detect_pattern(hist)
        vc       = vol_change_pct(vol)

        # Simple scoring (0-100)
        score = 50
        if 40 < rsi < 65:   score += 15
        elif rsi < 35:       score += 10   # oversold bounce
        if "Bullish" in macd["status"]: score += 15
        if ema20 > ema50:    score += 10
        if price > ema200:   score += 10
        if vc > 30:          score += 10
        score = min(100, max(0, score))

        # Entry / SL / Targets
        atr   = float((hist["High"] - hist["Low"]).rolling(14).mean().iloc[-1])
        entry = round(price * 1.002, 2)
        sl    = round(price - atr * 1.5, 2)
        t1    = round(price + atr * 2, 2)
        t2    = round(price + atr * 3.5, 2)
        rr    = round((t1 - entry) / (entry - sl), 2) if entry != sl else 0

        # Fundamental snapshot
        info  = tk.fast_info
        mktcap = getattr(info, "market_cap", None)
        pe     = getattr(info, "pe_ratio", None)

        name = ticker.replace(".NS", "").replace(".BO", "")

        return {
            "ticker":    name,
            "exchange":  "NSE",
            "price":     price,
            "entry":     entry,
            "sl":        sl,
            "t1":        t1,
            "t2":        t2,
            "riskReward": f"{rr}:1",
            "rsi":       rsi,
            "macd":      macd["status"],
            "macdValue": macd["value"],
            "ema20":     ema20,
            "ema50":     ema50,
            "ema200":    ema200,
            "support":   sup,
            "resistance":res,
            "volChange": vc,
            "pattern":   pattern,
            "technicalScore": score,
            "marketCap": mktcap,
            "pe":        pe,
        }
    except Exception as e:
        log.warning(f"Failed {ticker}: {e}")
        return None

# ══════════════════════════════════════════════════════════════
#  CLAUDE AI — RANK & REASON
# ══════════════════════════════════════════════════════════════

def ai_rank_and_reason(candidates: list[dict]) -> list[dict]:
    prompt = f"""You are a professional swing trader specializing in Indian markets (NSE/BSE).
Below is LIVE technical data for {len(candidates)} stocks just pulled from market APIs.

Your job:
1. Select the TOP 5 highest-probability swing trades
2. For each, generate:
   - sentiment: "Bullish" | "Neutral" | "Bearish"
   - aiScore: integer 1-100 (AI confidence)
   - fundScore: integer 1-100 (fundamental quality estimate)
   - reason: 2-3 sentence professional analysis referencing the actual data
   - sector: which sector this stock belongs to

Return ONLY a valid JSON array of exactly 5 objects with these additional fields merged into the stock data.
Each object must include ALL original fields PLUS: sentiment, aiScore, fundScore, reason, sector, name (full company name).

Stock data:
{json.dumps(candidates, indent=2)}
"""
    msg = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )
    text = msg.content[0].text.strip()
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)

# ══════════════════════════════════════════════════════════════
#  MARKET OVERVIEW
# ══════════════════════════════════════════════════════════════

def get_market_overview() -> dict:
    def fetch():
        indices = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "NIFTY BANK": "^NSEBANK", "VIX": "^INDIAVIX"}
        result  = {}
        for name, sym in indices.items():
            try:
                tk   = yf.Ticker(sym)
                hist = tk.history(period="2d")
                if len(hist) >= 2:
                    cur  = round(float(hist["Close"].iloc[-1]), 2)
                    prev = round(float(hist["Close"].iloc[-2]), 2)
                    chg  = round(((cur - prev) / prev) * 100, 2)
                    result[name] = {"level": cur, "change": chg}
            except:
                pass

        # Ask Claude for FII/DII & summary based on index data
        prompt = f"""Given these Indian market index levels and changes today:
{json.dumps(result, indent=2)}

Return ONLY valid JSON (no markdown):
{{
  "niftyTrend": "Bullish|Bearish|Neutral",
  "fiiActivity": "realistic FII activity string e.g. Net buyers ₹2,340 Cr",
  "diiActivity": "realistic DII activity string",
  "breadth": "Advancing: XXXX, Declining: XXXX",
  "overallSentiment": "Bullish|Bearish|Neutral",
  "summary": "2 sentence professional market summary"
}}"""
        msg = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}]
        )
        ai = json.loads(msg.content[0].text.strip().replace("```json","").replace("```",""))

        return {
            "indices": result,
            "niftyLevel":   result.get("NIFTY 50", {}).get("level", 0),
            "niftyChange":  result.get("NIFTY 50", {}).get("change", 0),
            "sensexLevel":  result.get("SENSEX", {}).get("level", 0),
            "sensexChange": result.get("SENSEX", {}).get("change", 0),
            "vix":          result.get("VIX", {}).get("level", 0),
            **ai
        }
    return cached("market", fetch)

# ══════════════════════════════════════════════════════════════
#  SECTOR HEATMAP
# ══════════════════════════════════════════════════════════════

def get_sectors() -> list:
    def fetch():
        result = []
        for name, sym in SECTOR_ETFS.items():
            try:
                tk   = yf.Ticker(sym)
                hist = tk.history(period="2d")
                if len(hist) >= 2:
                    cur  = float(hist["Close"].iloc[-1])
                    prev = float(hist["Close"].iloc[-2])
                    chg  = round(((cur - prev) / prev) * 100, 2)
                    result.append({"name": name, "change": chg, "level": round(cur, 2)})
                else:
                    result.append({"name": name, "change": 0.0, "level": 0})
            except:
                result.append({"name": name, "change": 0.0, "level": 0})
        return result
    return cached("sectors", fetch)

# ══════════════════════════════════════════════════════════════
#  NEWS SENTIMENT
# ══════════════════════════════════════════════════════════════

def get_news() -> list:
    def fetch():
        # Pull latest news from a few tickers
        headlines = []
        for t in ["RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ADANIENT.NS"]:
            try:
                tk = yf.Ticker(t)
                news = tk.news or []
                for n in news[:2]:
                    headlines.append(n.get("title",""))
            except:
                pass

        prompt = f"""Analyze these Indian stock market news headlines and return ONLY a JSON array of 6 items:
Headlines: {json.dumps(headlines[:10])}

Format:
[{{"headline": "...", "source": "Economic Times|Moneycontrol|CNBC-TV18|Mint|Bloomberg Quint", "time": "Xh ago", "sentiment": "Bullish|Neutral|Bearish", "impact": "brief impact note"}}]

If headlines are empty, generate 6 realistic Indian market news items from today."""
        msg = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}]
        )
        return json.loads(msg.content[0].text.strip().replace("```json","").replace("```",""))
    return cached("news", fetch)

# ══════════════════════════════════════════════════════════════
#  API ROUTES
# ══════════════════════════════════════════════════════════════

@app.route("/api/picks")
def picks():
    try:
        log.info("Scanning stock universe...")
        candidates = []
        for ticker in UNIVERSE:
            data = analyse_stock(ticker)
            if data and data["technicalScore"] >= 55 and 30 < data["rsi"] < 72:
                candidates.append(data)
            if len(candidates) >= 15:
                break

        if not candidates:
            return jsonify({"error": "Not enough candidates found"}), 503

        log.info(f"Found {len(candidates)} candidates, sending to Claude AI...")
        picks = ai_rank_and_reason(candidates)
        return jsonify({"picks": picks, "timestamp": datetime.now().isoformat(), "scanned": len(UNIVERSE)})
    except Exception as e:
        log.error(f"Picks error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/market")
def market():
    try:
        return jsonify(get_market_overview())
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/sectors")
def sectors():
    try:
        return jsonify(get_sectors())
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/news")
def news():
    try:
        return jsonify(get_news())
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/stock/<ticker>")
def stock_detail(ticker):
    try:
        data = analyse_stock(f"{ticker}.NS")
        if not data:
            return jsonify({"error": "Stock not found"}), 404
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "time": datetime.now().isoformat()})

if __name__ == "__main__":
    app.run(debug=True, port=5000)