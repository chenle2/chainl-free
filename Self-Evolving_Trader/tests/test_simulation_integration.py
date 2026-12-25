import json
import random
from dataclasses import asdict

import pandas as pd
import pytest

from sim import cards, config as C, labels
from sim.dummy_decider import DummyDecider
from sim.engine import BarDecision, ExecutionCosts, run_episode
from sim.evaluate import build_libraries, evaluate, split_windows
from web import live, live_checkpoint, markets


def prices(n):
    frame = pd.DataFrame(dict(time=[j * 900 for j in range(n)], open=100., high=101., low=99.,
                              close=100., tick_volume=50., taker_buy_volume=20.))
    frame.loc[:200, ["open", "high", "low", "close"]] = [100., 113., 99., 99.5]
    frame.loc[201, "open"] = 99.5
    return live.F.add_indicators(frame, "15m")


def simulate(frame, costs):
    rng = random.Random(42)
    return run_episode(frame, DummyDecider(rng), "case", rng, start_index=200, costs=costs)


def engine(tmp_path):
    e = live.LiveEngine("BTCUSDT", "15m", settings_path=tmp_path / "config.json",
                        episode_dir=tmp_path / "episodes", heat_cache=None)
    e.m15 = prices(202).iloc[:201].copy()
    e.h1 = prices(202).iloc[:40].copy()
    e.forming = dict(time=201 * 900, open=99.5, high=100.5, low=99.2, close=99.5)
    e._prepare_ai(e.m15, 199)
    e.runner.decider = DummyDecider(random.Random(42))
    e.runner.begin(e.m15, 199)
    e.queue.append(200)
    e._worker_step()
    return e


def test_order_time_and_restore(tmp_path):
    e = engine(tmp_path)
    assert e.runner.state.pending.entry == 100
    assert not e._check_live_execution(e.m15)
    assert not e._view_pos_pend(e.runner.state)[2]
    restored = live.LiveEngine("BTCUSDT", settings_path=e.settings_path, episode_dir=e.episode_dir, heat_cache=None)
    restored.m15 = live_checkpoint.restore(restored, e._checkpoint_path, e.m15)
    restored.forming = e.forming
    restored._observe_after_order(restored.forming)
    assert not restored._check_live_execution(restored.m15)
    restored.forming["high"] = 101.
    restored._observe_after_order(restored.forming)
    assert restored._check_live_execution(restored.m15)
    assert restored.runner.state.position.entry == 100
    restored.forming.update(high=107., close=107.)
    assert restored._check_live_execution(restored.m15)
    assert restored.runner.ep.labels["tb_bar"] == 0
    assert restored.runner.ep.net_R == pytest.approx(2.15)


def test_inflight_quote_cannot_fill_new_order(tmp_path):
    e = engine(tmp_path)
    before = dict(e.forming, high=101., close=100.25)
    e._publish_window(e._order_window, None, before)
    assert not e._check_live_execution(e.m15)
    after = dict(before, close=99.5)
    e._publish_window(e._order_window, e._order_window, after)
    assert not e._check_live_execution(e.m15)
    assert e.runner.state.pending.entry == 100


def test_stale_decision_and_gap_cancel(tmp_path):
    e = engine(tmp_path)
    e.m15 = prices(202)
    assert not e._commit_current(e.m15, 200, BarDecision("cancel"))
    assert e.runner.state.pending is not None
    e.forming.update(high=108., close=107.)
    e._observe_after_order(e.forming)
    assert e._check_live_execution(e.m15.iloc[:-1])
    assert e.runner.ep.steps[-1]["decision"]["action"] == "gap_cancel"
    assert not e._intrabar_fill and not e.runner.state.position


def test_gap_and_deduction_use_actual_entry():
    frame = prices(282)
    frame.loc[201, ["open", "high", "low", "close"]] = [101., 107., 100.5, 106.]
    frame.loc[202, "low"] = 94.
    ep = simulate(frame, ExecutionCosts(2, 1, 2))
    assert ep.steps[2]["extra"]["filled_at"] == 101
    assert ep.gross_R == pytest.approx((104.3 - 101) / 3)
    assert ep.cost_R == pytest.approx((101 + 104.3) * .0004 / 3)
    assert ep.steps[1]["extra"]["counterfactual"]["delta_R"] == ep.net_R
    assert ep.labels["tb_label"] == "tp" and ep.labels["tb_bar"] == 0
    assert labels.compute_labels(asdict(ep), frame) == ep.labels


def test_protective_stop_gap_and_timeout():
    frame = prices(282)
    frame.loc[202, ["open", "high", "low", "close"]] = [95., 107., 94., 97.]
    ep = simulate(frame, ExecutionCosts(0, 0, 0))
    assert ep.labels["tb_label"] == "sl"
    assert ep.steps[-1]["extra"]["exit"] == 95
    assert ep.net_R == -2.5
    frame = prices(282)
    frame.loc[280, "high"] = 107.
    ep = simulate(frame, ExecutionCosts(0, 0, 0))
    assert ep.end_time == 280 * 900
    assert ep.labels["tb_label"] == "time"
    assert ep.labels["window_end"] == 279 * 900
    legacy = asdict(ep)
    del legacy["labels"]
    assert labels.compute_labels(legacy, frame) == ep.labels


def test_single_cost_settings_and_checkpoint(tmp_path):
    e = engine(tmp_path)
    assert e.set_config(dict(cost_bps={"commission": 7}, atr_mult=1.5))["ok"]
    assert e.runner.costs.commission == 0
    assert not e.set_config(dict(cost_bps={"slippage": -1}))["ok"]
    assert not e.set_config(dict(cost_bps={"spread": float("nan")}))["ok"]
    restored = live.LiveEngine("BTCUSDT", settings_path=e.settings_path, episode_dir=e.episode_dir, heat_cache=None)
    assert restored.costs.commission == 7
    live_checkpoint.restore(restored, e._checkpoint_path, e.m15)
    assert restored.runner.costs.commission == 0
    assert restored.runner.context.rules.atr_mult == .75
    assert restored.rules.atr_mult == 1.5


def test_multimarket_settings_round_trip(tmp_path):
    path = tmp_path / "multi.json"
    manager = markets.MarketManager(path, single_settings_path=None)
    assert manager.set_config({"cost_bps": {"slippage": 2.5}, "atr_mult": 1.1})["ok"]
    assert manager.add(dict(source="binance_spot", symbols=["ETHUSDT"], intervals=["5m"]))["ok"]
    assert manager.set_config({"cost_bps": {"slippage": 4}, "atr_mult": .2})["ok"]
    restored = markets.MarketManager(path)
    a, b = restored.engines.values()
    assert (a.costs.slippage, b.costs.slippage) == (2.5, 4.)
    assert (a.rules.atr_mult, b.rules.atr_mult) == (1.1, .2)
    assert C.ATR_MULT == .75


def test_temporal_holdout_and_compression():
    f = prices(1640)
    windows = split_windows(f, 1000 * 900, 1320 * 900, 1640 * 900)
    for early, later in [("train", "validation"), ("validation", "test")]:
        assert windows[early][-1] + C.MAX_BARS <= windows[later][0]
    with pytest.raises(ValueError):
        split_windows(f.drop(index=750), 1000 * 900, 1320 * 900, 1640 * 900)
    market = dict(source="binance_spot", symbol="BTCUSDT", interval="15m",
                  cost_bps=asdict(ExecutionCosts(0, 0, 0)))
    report = evaluate(f, windows, market, ExecutionCosts(), "ridge")
    changed = f.copy()
    changed.loc[1320:, "high"] += 5
    later = evaluate(changed, windows, market, ExecutionCosts(), "ridge")
    for field in ("ridge", "threshold", "validation", "cards"):
        assert report[field] == later[field]
    assert len(report["test_rows"]) == 4
    json.dumps(report, allow_nan=False)
    sample = [dict(card_id=str(i), cycle="震荡区间", counterfactual=dict(delta_R=i + 1),
                   meta=dict(real_time_start=i, end_time=i+1), **market) for i in range(45)]
    libs, methods = build_libraries(sample, False)
    pool = libs["compressed"]["震荡区间"]
    assert len(pool) == 30 and len(libs["raw"]["震荡区间"]) == 45 and methods
    assert not cards.select_cards(pool, 50, dict(market, symbol="ETHUSDT"), 30)
    assert not cards.select_cards(pool, 50, dict(market, cost_bps={"spread": 2}), 30)
    assert all(c["meta"]["end_time"] < 32 for c in cards.select_cards(pool, 32, market, 30))
