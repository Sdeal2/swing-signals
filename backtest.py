import json, datetime
import numpy as np, pandas as pd, yfinance as yf
from scanner import nifty500, extras, rsi, MIN_PRICE

COST = 0.003  # round-trip cost per trade (brokerage, taxes, slippage)


def trades_for(df):
    df = df.dropna()
    if len(df) < 260:
        return []
    c, o, v = df.Close, df.Open, df.Volume
    r = rsi(c)
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    rmin5 = r.shift(1).rolling(5).min()
    rmax = r.rolling(11).max()
    vr = v / v.shift(1).rolling(20).mean()
    turn = (r > r.shift()) & (c > c.shift())
    buy = (((rmin5 <= 25) & turn & (c > 0.8 * s200) & (vr >= 1.2)) |
           ((c > s200) & (rmin5 <= 40) & turn & (r < 60))) & (c >= MIN_PRICE)
    cl, op, b = c.values, o.values, buy.values
    s50v, rv, rm, idx = s50.values, r.values, rmax.values, df.index
    n, i, out = len(df), 200, []
    while i < n - 1:
        if not b[i]:
            i += 1
            continue
        ei, ep = i + 1, op[i + 1]
        stop, j, xp = ep * 0.92, i + 1, None
        while j < n - 1:
            pnl = cl[j] / ep - 1
            st = stop if pnl < 0.10 else max(stop, s50v[j])
            if cl[j] < st or (rm[j] >= 80 and rv[j] <= 75) or (j - ei > 75 and pnl <= 0) or j - ei >= 250:
                xp = op[j + 1]
                break
            j += 1
        if xp is None:
            xp, j = cl[n - 1], n - 2
        out.append((idx[ei], xp / ep - 1 - COST, j + 1 - ei))
        i = j + 1
    return out


def stats(t):
    if not t:
        return None
    r = np.array([x[1] for x in t]) * 100
    w, l = r[r > 0], r[r <= 0]
    return dict(trades=len(r), win_rate=round(len(w) / len(r) * 100, 1),
                avg_win=round(float(w.mean()), 1) if len(w) else 0,
                avg_loss=round(float(l.mean()), 1) if len(l) else 0,
                expectancy=round(float(r.mean()), 2),
                profit_factor=round(float(w.sum() / -l.sum()), 2) if l.sum() < 0 else None,
                avg_days=int(np.mean([x[2] for x in t])))


def main():
    syms = list(dict.fromkeys(list(nifty500()) + extras()))
    data = yf.download([s + ".NS" for s in syms], period="10y", group_by="ticker",
                       auto_adjust=True, progress=False, threads=True)
    allt = []
    for s in syms:
        try:
            allt += trades_for(data[s + ".NS"])
        except Exception as e:
            print("skip", s, e)
    allt.sort(key=lambda x: x[0])
    mid = len(allt) // 2
    nf = yf.download("^NSEI", period="10y", auto_adjust=True, progress=False)["Close"].squeeze().dropna()
    yrs = (nf.index[-1] - nf.index[0]).days / 365.25
    res = dict(updated=datetime.datetime.utcnow().strftime("%Y-%m-%d"), years=round(yrs),
               all=stats(allt), first_half=stats(allt[:mid]), second_half=stats(allt[mid:]),
               nifty_cagr=round(((nf.iloc[-1] / nf.iloc[0]) ** (1 / yrs) - 1) * 100, 1))
    json.dump(res, open("backtest.json", "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
