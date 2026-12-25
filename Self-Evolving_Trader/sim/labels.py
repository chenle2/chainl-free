from __future__ import annotations

from . import config as C, data as D
from .engine import Position


def settlement_labels(steps, bars, position, outcome):
    fill = next((s for s in steps if s.get("decision", {}).get("action") == "filled"), None)
    if not fill or not bars:
        return {}
    seg = [b for b in bars if int(b["time"]) >= fill["t"]]
    risk = position.initial_risk or abs(position.entry - position.sl)
    if not seg or risk <= 0:
        return {}
    sign = 1 if position.side == "buy" else -1

    def r(price):
        return sign * (float(price) - position.entry) / risk

    # 成交前的反向极值与出场后的价格都不能作为持仓期间的有利或不利波动。
    prices = [(0, 0.)]
    for k, bar in enumerate(seg):
        last = k == len(seg) - 1
        if last and outcome in ("止盈", "止损", "反向平仓"):
            prices.append((k, r(steps[-1]["extra"]["exit"])))
        else:
            prices.append((k, r(bar["close"])))
            if k or bar["open"] == position.entry:
                prices.extend((k, r(bar[key])) for key in ("low", "high"))
            elif not fill.get("extra", {}).get("intrabar"):
                side = "high" if bar["open"] < position.entry else "low"
                prices.append((k, r(bar[side])))
        if position.tp1_t == int(bar["time"]):
            prices.append((k, r(position.tp1)))
    mfe_bar, mfe = max(prices, key=lambda item: item[1])
    label = "tp" if position.half_closed or outcome == "止盈" else "sl" if outcome == "止损" else "time"
    tb_bar = next((i for i, b in enumerate(seg) if b["time"] == position.tp1_t), len(seg) - 1)
    return dict(tb_label=label, tb_bar=tb_bar, mfe_R=round(mfe, 3),
                mae_R=round(min(value for _, value in prices), 3), mfe_bar=mfe_bar,
                hold_to_time_R=round(r(seg[-1]["close"]), 3),
                entry=position.entry, risk=risk, window_end=int(seg[-1]["time"]),
                bars=len(seg), version=2)


def compute_labels(ep, df):
    if (ep.get("labels") or {}).get("version") == 2:
        return ep["labels"]
    steps = ep["steps"]
    fill = next((s for s in steps if s.get("decision", {}).get("action") == "filled"), None)
    if fill is None or not fill.get("position"):
        return {}
    pos = Position(**next(s["position"] for s in reversed(steps) if s.get("position")))
    start = int(fill["t"])
    last = steps[-1]
    end = last.get("t", start)
    if ep.get("outcome") == "超时平仓":
        end = int(ep["real_time_start"]) + (C.MAX_BARS - 1) * C.TF_SECONDS.get(
            ep.get("meta", {}).get("interval"), C.BASE_TF_SEC)
    seg = df[(df.time >= start) & (df.time <= end)].iloc[:C.MAX_BARS]
    if seg.empty or int(seg.time.iloc[0]) != start or int(seg.time.iloc[-1]) != end:
        return {}
    return settlement_labels(steps, seg.to_dict("records"), pos, ep.get("outcome"))


if __name__ == "__main__":
    import glob
    import json
    df = D.load_m15()
    n = 0
    for p in sorted(glob.glob(str(C.EPISODES_DIR / "ep_*.json"))):
        ep = json.loads(open(p, encoding="utf-8").read())
        lab = compute_labels(ep, df)
        if lab:
            ep["labels"] = lab
            open(p, "w", encoding="utf-8").write(json.dumps(ep, ensure_ascii=False, indent=2))
            n += 1
    print(f"补打标签: {n} 局")
