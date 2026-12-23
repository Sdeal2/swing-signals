import io, requests, pandas as pd, yfinance as yf

u = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
r = requests.get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
r.raise_for_status()
syms = [s + ".NS" for s in pd.read_csv(io.StringIO(r.text))["Symbol"]]

d = yf.download(syms, period="8y", auto_adjust=True, progress=False)
px, vol = d["Close"].sort_index(), d["Volume"].sort_index()
bench = yf.download("^CRSLDX", period="8y", auto_adjust=True,
                    progress=False)["Close"].squeeze()
bench = bench.reindex(px.index).ffill()

diff = px.diff()
up = diff.clip(lower=0).ewm(alpha=1/14, min_periods=14).mean()
dn = (-diff.clip(upper=0)).ewm(alpha=1/14, min_periods=14).mean()
rsi = 100 - 100 / (1 + up / dn)
peak = rsi.rolling(20).max()
pchg = px.pct_change(20, fill_method=None)
vchg = vol.rolling(20).mean() / vol.rolling(60).mean() - 1
mom = (px.pct_change(126, fill_method=None) +
       px.pct_change(252, fill_method=None)) / 2

ends = px.groupby(px.index.to_period("M")).tail(1).index[:-1]
held, rows = [], []
for s, e in zip(ends[:-1], ends[1:]):
    a, b = px.index.get_loc(s) + 1, px.index.get_loc(e) + 1
    tech = (((pchg.loc[s] < 0) & (vchg.loc[s] > 0)).astype(int)
          - ((pchg.loc[s] > 0) & (vchg.loc[s] < 0)).astype(int)
          + (rsi.loc[s] < 30).astype(int)
          - ((peak.loc[s] >= 80) & (rsi.loc[s] <= 75)).astype(int))
    m = mom.loc[s].dropna()
    if len(m) < 50:
        continue
    score = 0.75 * m.rank(pct=True) + 0.25 * (tech[m.index] + 2) / 4
    rank = score.sort_values(ascending=False).index
    new = [x for x in held if x in rank[:30]]
    new += [x for x in rank if x not in new][:15 - len(new)]
    cost = len(set(new) ^ set(held)) / 15 * 0.0025
    ret = (px.iloc[b][new] / px.iloc[a][new] - 1).fillna(0).mean() - cost
    rows.append((e, ret, bench.iloc[b] / bench.iloc[a] - 1))
    held = new

t = pd.DataFrame(rows, columns=["date", "strategy", "nifty500"]).set_index("date")
for c in t:
    w = (1 + t[c]).cumprod()
    cagr = w.iloc[-1] ** (12 / len(w)) - 1
    dd = (w / w.cummax().clip(lower=1) - 1).min()
    print(f"{c}: Rs100 -> {w.iloc[-1]*100:.0f} | yearly {cagr:.1%} | worst fall {dd:.1%}")
print("Months beating index:", f"{(t.strategy > t.nifty500).mean():.0%}")
