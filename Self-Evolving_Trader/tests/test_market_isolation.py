from concurrent.futures import ThreadPoolExecutor
import threading

import pandas as pd
import pytest

from sim import config as C, data as D, prompt
from sim.engine import BarDecision, ZonePlan
from web import live, live_checkpoint


@pytest.fixture
def make(tmp_path):
    def engine(mid, interval):
        e = live.LiveEngine('BTCUSDT', interval, instance_id=mid, heat_cache=tmp_path / 'cache.jsonl',
                            settings_path=None, episode_dir=tmp_path / "episodes")
        e.m15 = pd.DataFrame(dict(time=[i*e.tf_sec for i in range(210)], open=100.,
                                  high=101., low=99., close=100., atr=2., tick_volume=1))
        e.h1 = pd.DataFrame(dict(time=[0], open=[100.], high=[3601.], low=[99.], close=[e.tf_sec]))
        e.orderflow_on = e.heat_ai_on = False
        e._prepare_ai(e.m15, len(e.m15) - 1)
        return e
    return engine


def place(e):
    j = len(e.m15) - 1
    e.runner.plan = ZonePlan("震荡区间", 120, 80)
    e.runner._after_plan(e.m15, j)
    assert e._commit_current(e.m15, j, BarDecision("place_stop", "buy", 102, 98, 106, 110))
    e._save_active()


def test_two_saved_positions_and_context(make):
    a, b = make('m1', '5m'), make('m2', '1h')
    for e in (a, b):
        place(e)
        e.m15.loc[210] = [210*e.tf_sec, 100., 103., 99., 102., 2., 1]
        e.queue.append(210)
        e._worker_step()
        assert e.runner.state.position.entry == 102
        assert e._pending_file().name == f'.pending_labels_{e.instance_id}.json'
        assert e.heat.cache_path.name == f'.heat_{e.instance_id}_spot_cache.jsonl'
    assert a._checkpoint_path != b._checkpoint_path
    for e in (b, a):
        other = make(e.instance_id, e.interval)
        other.m15 = live_checkpoint.restore(other, other._checkpoint_path, e.m15)
        assert other.runner.episode_id == f'live_{e.instance_id}_0001'
        assert other.runner.state.position.entry == 102 and not other.queue
        assert other.runner._reviews[0][1] is other.runner.ep.steps[1]
    with pytest.raises(ValueError, match='校验失败'):
        live_checkpoint.restore(make('m3', '1h'), b._checkpoint_path, b.m15)


def test_workers_overlap_without_leaking_context(make):
    a, b = make("m1", "5m"), make("m2", "1h")
    gate = threading.Barrier(2, timeout=5)

    def process(engine):
        with engine._market_lock:
            gate.wait()
            context = engine.runner.context
            place(engine)
            _, text = prompt.build_plan_prompt(engine.m15, context=context)
            gate.wait()
            assert f"当前周期 {engine.interval}" in text
            assert f"大周期 {engine.high_interval}" in text
            return context.base_sec, D.h1_closed_before(100000, 1, context=context).close.iloc[0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(process, [a, b])) == [(300, 300), (3600, 3600)]
    assert C.BASE_TF_LABEL == "M15"


def test_single_mode_checkpoint_transfers_only_once(make):
    old = make(None, '15m')
    old._checkpoint_path = old.episode_dir / '.active.json.gz'
    place(old)
    old.pending_labels.append('live_0001')
    old._save_pending()
    a = make('m1', '15m')
    a.import_single_checkpoint()
    a.import_single_checkpoint()
    assert not old._checkpoint_path.exists()
    assert a.pending_labels == old.pending_labels
    live_checkpoint.restore(a, a._checkpoint_path, a.m15)
    assert a.runner.state.pending.entry == 102
    assert a.runner.episode_id == old.runner.episode_id
    assert a._next_id() == 'live_m1_0001'
    assert old._next_id() != a.runner.episode_id
