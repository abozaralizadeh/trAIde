"""Loop watchdog: survival code that restarts a poll loop which has stopped moving.

On 2026-11-08 at 20:57 UTC the poll loop stopped dead after "Agent idle/throttled. Idle polls: 5/30" and stayed
silent for 105 hours, until a manual restart on Nov 13. Gunicorn and the Telegram poller stayed alive, so
systemd saw a healthy service, and nothing in the log said where the loop was stuck (KuCoin and Azure SDK calls
are not logged). The book was flat that time. With a position open, ProtectionManager (which runs on the same
loop) would have been dead too.

So the loop beats a heartbeat every pass, and a separate thread watches it. When no beat lands for
``stall_after_sec`` it:

1. dumps every thread's stack with ``faulthandler`` straight to stderr (journald) and the log file. That path
   takes no Python locks, because the hang itself may be holding the logging lock;
2. on a helper thread with a deadline, logs the same stacks with thread names (through the redacting log
   handlers) and sends one Telegram line synchronously (the notifier's queue would die with the process);
3. exits the process with ``os._exit``. Under gunicorn the master spawns a fresh worker, which re-imports
   ``src.wsgi`` and starts a new loop; under ``python -m src.main`` systemd's ``Restart=always`` does it.

A restart is safe here: positions keep their exchange-side brackets, and the restart audit covers what is
re-seeded (see CLAUDE.md). An exception that kills the loop thread is caught the same way: the watchdog is
only stopped on a clean shutdown, so a dead loop stops beating and gets restarted.
"""
from __future__ import annotations

import faulthandler
import logging
import os
import sys
import threading
import time
import traceback
from typing import Callable, Optional

logger = logging.getLogger(__name__)

EXIT_CODE = 70   # EX_SOFTWARE: tells a restart from a crash and from a clean stop in `systemctl status`

# Poll passes measured Oct 28 - Nov 16 2026: 16,374 passes, median 1.2 min apart (60 s sleep plus the pass), the
# longest 2.7 min. The default 15 min is about 5x the worst real pass, and the bar never sits under ten poll
# intervals, so a longer POLL_INTERVAL_SEC can never trip it by itself.
MIN_POLL_INTERVALS = 10


def stall_after_sec(watchdog_min: float, poll_interval_sec: float) -> float:
  """Seconds without a heartbeat that count as a stall; 0 means the watchdog is off (``LOOP_WATCHDOG_MIN <= 0``)."""
  try:
    minutes = float(watchdog_min)
  except (TypeError, ValueError):
    return 0.0
  if minutes <= 0:
    return 0.0
  try:
    poll = max(0.0, float(poll_interval_sec or 0.0))
  except (TypeError, ValueError):
    poll = 0.0
  return max(minutes * 60.0, MIN_POLL_INTERVALS * poll)


class LoopWatchdog:
  """A heartbeat and the thread that watches it. ``beat`` is cheap (two attribute writes) and thread-safe."""

  def __init__(self, stall_sec: float, *, on_stall: Callable[[float, str], None],
               clock: Callable[[], float] = time.monotonic, check_sec: Optional[float] = None) -> None:
    self.stall_sec = float(stall_sec)
    self._on_stall = on_stall
    self._clock = clock
    self._check_sec = float(check_sec) if check_sec else max(5.0, min(60.0, self.stall_sec / 10.0))
    self._last = clock()
    self._where = "start"
    self._fired = False
    self._stop = threading.Event()
    self._thread: Optional[threading.Thread] = None

  def beat(self, where: str = "poll") -> None:
    self._last = self._clock()
    self._where = where

  def idle_sec(self, now: Optional[float] = None) -> float:
    return max(0.0, (self._clock() if now is None else now) - self._last)

  def check(self, now: Optional[float] = None) -> bool:
    """Fire ``on_stall`` once when the heartbeat is older than the bar. True when it fired on this call."""
    if self._fired or self.stall_sec <= 0 or self._stop.is_set():
      return False
    idle = self.idle_sec(now)
    if idle < self.stall_sec:
      return False
    self._fired = True
    self._on_stall(idle, self._where)
    return True

  def start(self) -> "LoopWatchdog":
    if self.stall_sec > 0 and self._thread is None:
      self._thread = threading.Thread(target=self._run, daemon=True, name="loop-watchdog")
      self._thread.start()
    return self

  def stop(self) -> None:
    self._stop.set()

  def _run(self) -> None:
    while not self._stop.wait(self._check_sec):
      try:
        if self.check():
          return
      except Exception:   # the watchdog must never die quietly; one bad check is retried next tick
        logger.exception("LOOP WATCHDOG: check failed")


def format_thread_stacks() -> str:
  """Every live thread's stack with its NAME (faulthandler prints only ids)."""
  names = {t.ident: t.name for t in threading.enumerate()}
  parts = []
  for ident, frame in sys._current_frames().items():
    parts.append(f"--- thread {names.get(ident, '?')} ({ident}) ---\n" + "".join(traceback.format_stack(frame)))
  return "\n".join(parts)


def restart_process(idle_sec: float, where: str, *, log_file: Optional[str] = None,
                    send_now: Optional[Callable[[str], None]] = None, grace_sec: float = 20.0,
                    exit_fn: Callable[[int], None] = os._exit) -> None:
  """What a stall does: raw stack dump, named stacks + alert inside ``grace_sec``, then exit for a restart."""
  head = (f"LOOP WATCHDOG: no poll heartbeat for {idle_sec / 60:.1f} min (last step: {where}). "
          "Dumping every thread's stack and exiting so the service restarts.")
  # 1. Lock-free first. faulthandler writes to the file descriptor directly.
  targets = [sys.__stderr__]
  fh = None
  if log_file:
    try:
      fh = open(log_file, "a")
      targets.append(fh)
    except OSError:
      fh = None
  for stream in targets:
    if stream is None:
      continue
    try:
      stream.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} CRITICAL src.watchdog: {head}\n")
      stream.flush()
      faulthandler.dump_traceback(file=stream, all_threads=True)
      stream.flush()
    except Exception:
      pass
  if fh is not None:
    try:
      fh.close()
    except Exception:
      pass

  # 2. The readable record and the alert, on a helper thread: a stuck log handler or Telegram call must not
  # stop the exit.
  done = threading.Event()

  def _report() -> None:
    try:
      logger.critical(head)
      logger.critical("LOOP WATCHDOG: thread stacks\n%s", format_thread_stacks())
    except Exception:
      pass
    try:
      if send_now is not None:
        send_now(f"trAIde loop watchdog: no poll for {idle_sec / 60:.0f} min (last step: {where}). "
                 "Restarting the service; thread stacks are in traide.log.")
    except Exception:
      pass
    done.set()

  threading.Thread(target=_report, daemon=True, name="loop-watchdog-report").start()
  done.wait(grace_sec)
  exit_fn(EXIT_CODE)


def start_loop_watchdog(cfg, notifier=None) -> Optional[LoopWatchdog]:
  """The poll loop's watchdog, started, or None when ``LOOP_WATCHDOG_MIN <= 0``. Never raises."""
  try:
    stall = stall_after_sec(getattr(cfg.trading, "loop_watchdog_min", 0.0), cfg.trading.poll_interval_sec)
    if stall <= 0:
      logger.info("LOOP WATCHDOG: off (LOOP_WATCHDOG_MIN <= 0).")
      return None
    log_file = getattr(getattr(cfg, "supervisor", None), "log_file", None) or None
    send_now = getattr(notifier, "send_now", None) if notifier is not None else None

    def _on_stall(idle: float, where: str) -> None:
      restart_process(idle, where, log_file=log_file, send_now=send_now)

    wd = LoopWatchdog(stall, on_stall=_on_stall).start()
    logger.info("LOOP WATCHDOG: on. A poll loop silent for %.0f min dumps every thread's stack to the log, "
                "alerts Telegram and restarts the service.", stall / 60)
    return wd
  except Exception as exc:
    logger.warning("LOOP WATCHDOG: could not start (%s); the loop runs unwatched", exc)
    return None
