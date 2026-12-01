import io, os, time, json, datetime, urllib.request, urllib.parse
import xml.etree.ElementTree as ET
import pandas as pd, yfinance as yf

MIN_PRICE = 30        # ignore BUY signals below this price (Rs)
MIN_MCAP_CR = 5000    # ignore BUY signals below this market cap (Rs crore)
MAX_AI = 25           # max AI explanations per run (free-tier friendly)


def nifty500():
    try:
        req = urllib.request.Request(
            "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
            headers={"User-Agent": "Mozilla/5.0"})
        df = pd.read_csv(io.BytesIO(urllib.request.urlopen(req, timeout=30).read()))
        return dict(zip(df["Symbol"].str.strip().str.upper(), df["Company Name"].str.strip()))
    except Exception as e:
        print("Nifty 500 list failed:", e)
        return {}


def extras():
    try:
        return [s.strip().upper() for s in open("stocks.txt") if s.strip() and not s.startswith("#")]
    except FileNotFoundError:
        return []


def mcap_cr(sym):
    try:
        return round(yf.Ticker(sym + ".NS").fast_info["market_cap"] / 1e7)
    except Exception:
        return None


def rsi(c, n=14):
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + g / l)


def atr(df, n=14):
    pc = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def news(sym):
    try:
        q = urllib.parse.quote(f"{sym} share NSE")
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        root = ET.fromstring(urllib.request.urlopen(url, timeout=15).read())
        return [i.findtext("title") for i in root.iter("item")][:3]
    except Exception:
        return []


def ai(x):
    """Hindi explanation of the news risk, from headlines only. Needs GEMINI_API_KEY."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key or not x["news"]:
        return None
    model = os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash"
    heads = "\n".join("- " + h for h in x["news"])
    prompt = (
        f"आप एक सावधान स्टॉक-विश्लेषक हैं। नीचे NSE स्टॉक {x.get('name', x['symbol'])} ({x['symbol']}) "
        "की ताज़ा खबरों की सिर्फ हेडलाइन हैं। निवेशक इसे 1 से 2.5 महीने के लिए रखता है। "
        "सरल हिंदी में 3 छोटे वाक्य लिखिए: (1) खबरें क्या बताती हैं, (2) इसमें क्या खतरा हो सकता है, "
        "(3) निवेशक को किस बात पर नज़र रखनी चाहिए। सिर्फ हेडलाइन से जो पता चलता है वही लिखिए। "
        "अपनी तरफ से कोई तथ्य, आंकड़ा या भाव मत जोड़िए। अगर हेडलाइन साफ़ नहीं हैं तो साफ़ कहिए कि जानकारी अधूरी है। "
        "खरीदने या बेचने की सलाह मत दीजिए।\n\nहेडलाइन:\n" + heads)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    try:
        req = urllib.request.Request(url, json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode(),
                                     {"Content-Type": "application/json"})
        d = json.loads(urllib.request.urlopen(req, timeout=60).read())
        return d["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        print("AI failed", x["symbol"], e)
        return None


def analyse(sym, df, want_news):
    df = df.dropna()
    if len(df) < 210:
        return None
    c, v = df.Close, df.Volume
    r, a = rsi(c), atr(df)
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    x = dict(
        symbol=sym,
        close=round(float(c.iloc[-1]), 2), prev=round(float(c.iloc[-2]), 2),
        rsi=round(float(r.iloc[-1]), 1), rsi_prev=round(float(r.iloc[-2]), 1),
        rsi_min5=round(float(r.iloc[-6:-1].min()), 1), rsi_max10=round(float(r.iloc[-11:].max()), 1),
        sma50=round(float(s50.iloc[-1]), 2), sma200=round(float(s200.iloc[-1]), 2),
        atr=round(float(a.iloc[-1]), 2),
        vol_ratio=round(float(v.iloc[-1] / v.iloc[-21:-1].mean()), 2),
        high60=round(float(c.iloc[-60:].max()), 2),
    )
    turning = x["rsi"] > x["rsi_prev"] and x["close"] > x["prev"]
    setup = None
    if x["rsi_min5"] <= 25 and turning and x["close"] > 0.8 * x["sma200"] and x["vol_ratio"] >= 1.2:
        setup = "Oversold bounce: RSI dipped below 25, now turning up on high volume"
    elif x["close"] > x["sma200"] and x["rsi_min5"] <= 40 and turning and x["rsi"] < 60:
        setup = "Pullback in uptrend: above 200-DMA, RSI dipped below 40 and is recovering"
    x["buy"] = setup is not None and x["close"] >= MIN_PRICE
    x["setup"] = setup
    x["stop"] = round(max(x["close"] - 2 * x["atr"], x["close"] * 0.92), 2)
    x["news"] = news(sym) if (want_news or x["buy"]) else []
    return x


def main():
    mine = extras()
    names = nifty500()
    syms = list(dict.fromkeys(list(names) + mine))
    data = yf.download([s + ".NS" for s in syms], period="2y", group_by="ticker",
                       auto_adjust=True, progress=False, threads=True)
    out = []
    for s in syms:
        try:
            res = analyse(s, data[s + ".NS"], s in mine)
            if res:
                res["name"] = names.get(s, s)
                if res["buy"]:
                    res["mcap_cr"] = mcap_cr(s)
                    if res["mcap_cr"] is None or res["mcap_cr"] < MIN_MCAP_CR:
                        res["buy"] = False
                out.append(res)
        except Exception as e:
            print("skip", s, e)
    n_ai = 0
    for x in out:
        if n_ai < MAX_AI and x["news"] and (x["buy"] or x["symbol"] in mine):
            x["ai"] = ai(x)
            n_ai += 1
            time.sleep(5)
    last = data.index.max()
    json.dump({"updated": str(last.date()),
               "scanned": datetime.datetime.utcnow().isoformat() + "Z",
               "stocks": out}, open("signals.json", "w"), ensure_ascii=False, indent=1)
    print(len(out), "stocks,", sum(s["buy"] for s in out), "buy signals,", n_ai, "AI notes")


if __name__ == "__main__":
    main()
