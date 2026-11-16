"""Loop watchdog (src/watchdog.py): the poll loop froze 105 h on Nov 8-13 2026 while the service looked healthy."""
import inspect
import io
import logging
import sys
import threading
import time

import pytest

from src import watchdog as W


class TestStallBar:
  def test_minutes_with_a_floor_of_ten_poll_intervals(self):
    assert W.stall_after_sec(15, 60) == 900
    assert W.stall_after_sec(15, 600) == 6000          # a slow poll can never trip it by itself
    assert W.stall_after_sec(0, 60) == 0 and W.stall_after_sec(-1, 60) == 0
    assert W.stall_after_sec("junk", 60) == 0 and W.stall_after_sec(15, None) == 900

  def test_config_default_and_loader_agree(self, monkeypatch):
    from src.config import TradingConfig, load_config
    assert TradingConfig.__dataclass_fields__["loop_watchdog_min"].default == 15.0
    monkeypatch.delenv("LOOP_WATCHDOG_MIN", raising=False)
    assert load_config().trading.loop_watchdog_min == 15.0
    monkeypatch.setenv("LOOP_WATCHDOG_MIN", "0")
    assert load_config().trading.loop_watchdog_min == 0.0


class _Clock:
  def __init__(self):
    self.t = 1000.0

  def __call__(self):
    return self.t


class TestHeartbeat:
  def test_fires_once_after_the_bar_and_a_beat_resets_it(self):
    clock, fired = _Clock(), []
    wd = W.LoopWatchdog(900, on_stall=lambda idle, where: fired.append((idle, where)), clock=clock)
    wd.beat("protection")
    clock.t += 899
    assert wd.check() is False and fired == []
    wd.beat("sleep")
    clock.t += 899
    assert wd.check() is False
    clock.t += 2
    assert wd.check() is True and fired == [(901, "sleep")]
    clock.t += 10_000
    assert wd.check() is False and len(fired) == 1     # once: the restart is already under way

  def test_a_clean_stop_never_fires(self):
    clock, fired = _Clock(), []
    wd = W.LoopWatchdog(900, on_stall=lambda *a: fired.append(a), clock=clock)
    wd.stop()
    clock.t += 10_000
    assert wd.check() is False and fired == []

  def test_the_thread_catches_a_silent_loop_and_ignores_a_beating_one(self):
    fired = threading.Event()
    quiet = W.LoopWatchdog(0.2, on_stall=lambda *a: fired.set(), check_sec=0.02).start()
    assert fired.wait(2.0)
    quiet.stop()

    fired2 = threading.Event()
    busy = W.LoopWatchdog(0.3, on_stall=lambda *a: fired2.set(), check_sec=0.02).start()
    end = time.monotonic() + 0.8
    while time.monotonic() < end:
      busy.beat()
      time.sleep(0.02)
    busy.stop()
    assert not fired2.is_set()

  def test_off_builds_nothing(self):
    class Cfg:
      class trading:
        loop_watchdog_min = 0
        poll_interval_sec = 60
    assert W.start_loop_watchdog(Cfg()) is None


class TestRestart:
  def test_dumps_stacks_alerts_and_exits_for_a_restart(self, tmp_path, monkeypatch, caplog):
    log_file = tmp_path / "traide.log"
    err = tmp_path / "stderr.txt"
    sent, codes = [], []
    with open(err, "w") as fake_stderr:
      monkeypatch.setattr(sys, "__stderr__", fake_stderr)
      with caplog.at_level(logging.CRITICAL, logger="src.watchdog"):
        W.restart_process(960, "dashboard publish", log_file=str(log_file), send_now=sent.append,
                          grace_sec=5, exit_fn=codes.append)
    raw = log_file.read_text()
    assert "LOOP WATCHDOG: no poll heartbeat for 16.0 min (last step: dashboard publish)" in raw
    assert "most recent call first" in raw                      # faulthandler's own dump, lock-free
    assert "most recent call first" in err.read_text()          # and on stderr, which journald keeps
    assert any("thread stacks" in r.getMessage() and "MainThread" in r.getMessage() for r in caplog.records)
    assert len(sent) == 1 and "16 min" in sent[0] and "dashboard publish" in sent[0]
    assert codes == [W.EXIT_CODE]

  def test_a_stuck_alert_cannot_stop_the_exit(self, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "__stderr__", io.StringIO())   # no fileno: the raw dump is skipped, not fatal
    hang = threading.Event()
    codes = []
    t0 = time.monotonic()
    W.restart_process(960, "snapshot", send_now=lambda text: hang.wait(30), grace_sec=0.2, exit_fn=codes.append)
    assert codes == [W.EXIT_CODE] and time.monotonic() - t0 < 5
    hang.set()


class TestWiring:
  def test_the_loop_beats_every_pass_and_stops_the_watchdog_only_on_a_clean_exit(self):
    import src.main as main_mod
    src = inspect.getsource(main_mod.trading_loop)
    start = src.index("start_loop_watchdog(cfg, notifier)")
    loop = src.index("while not stop_event.is_set():")
    first = src.index("_beat(\"snapshot\")")
    stop = src.index("_watchdog.stop()")
    shutdown = src.index("safety.begin_shutdown()")
    assert start < loop < first < stop < shutdown
    # the first statement of every pass is the beat, so a `continue` anywhere still beats on the next pass
    assert src[loop:first].count("\n") == 1
    # never in a finally: an exception that kills the loop must leave the watchdog running to restart it
    assert "finally:\n    if _watchdog" not in src and "finally:\n  if _watchdog" not in src

  def test_the_notifier_can_send_before_the_process_exits(self, monkeypatch):
    from src.telegram import TelegramNotifier
    n = TelegramNotifier.__new__(TelegramNotifier)
    n.enabled, n.token = True, "x"
    calls = []
    monkeypatch.setattr(n, "_send_raw", lambda text: calls.append(text), raising=False)
    n.send_now("hi")
    assert calls == ["hi"]
    n.enabled = False
    n.send_now("again")
    assert calls == ["hi"]


def test_the_dashboard_azure_clients_are_bounded():
  # Nov 8-13 2026: the loop stopped right before a publish; the Tables SDK default is 300 s + 300 s x 11 tries.
  import src.dashboard_publisher as dp
  assert dp.AZURE_CLIENT_KW == {"connection_timeout": 10, "read_timeout": 30, "retry_total": 2}
  src = inspect.getsource(dp.DashboardPublisher._ensure_clients)
  assert src.count("**AZURE_CLIENT_KW") == 2
