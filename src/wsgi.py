from __future__ import annotations

import asyncio
import sys
import os
import logging
import threading
from logging.handlers import RotatingFileHandler
from typing import Iterable

# Configure logging before anything else so all modules emit to stdout/stderr
# (captured by gunicorn and forwarded to journald).
logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

from .config import load_config
from .redact import install_log_redaction
from .main import trading_loop

logger = logging.getLogger(__name__)

cfg = load_config()

if cfg.supervisor.log_file:
  _fh = RotatingFileHandler(
    cfg.supervisor.log_file,
    maxBytes=cfg.supervisor.log_max_bytes,
    backupCount=cfg.supervisor.log_backup_count,
  )
  _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
  logging.getLogger().addHandler(_fh)
# journald (stdout via gunicorn) and the log file both scrub secrets from every line (src/redact.py).
install_log_redaction()

_started = False
_lock = threading.Lock()


def _start_background_loop() -> None:
  """Run the trading loop in a dedicated thread event loop."""
  loop = asyncio.new_event_loop()
  asyncio.set_event_loop(loop)
  logger.info("Starting trading loop (background thread via wsgi)...")
  loop.run_until_complete(trading_loop())


def _start_supervisor_bot() -> None:
  """Run the Telegram supervisor bot (blocking long-poll)."""
  from .telegram_bot import start_telegram_bot
  start_telegram_bot(cfg)


# Start immediately at module import so no HTTP hit is required — gunicorn imports this module and
# never calls `application` until a request arrives, and the loop must run regardless.
#
# But "on import" means ANY import, and `tests/test_module_imports.py` imports every module in `src`
# to catch partial commits. That silently started a LIVE trading loop and the Telegram bot against the
# real account on every `pytest` run (verified 2026-09-20: importing this module under pytest spawns
# `Thread-1 (_start_background_loop)` and `supervisor-bot`). A daemon thread in a 5-second test cannot
# finish an agent run, but ProtectionManager can place and move real orders well inside that window.
# Test runners never serve traffic, so skip the auto-start there; production is untouched.
_under_test = "pytest" in sys.modules or bool(os.getenv("PYTEST_CURRENT_TEST"))
_autostart = os.getenv("TRAIDE_WSGI_AUTOSTART", "").strip().lower()
if _autostart in ("0", "false", "no"):
  _under_test = True          # explicit off-switch, e.g. for a shell that only wants the module
elif _autostart in ("1", "true", "yes"):
  _under_test = False         # explicit on-switch, if something ever needs it under a test runner

if _under_test:
  logger.info("wsgi auto-start skipped (test runner detected); no trading loop or Telegram bot started.")

with _lock:
  if not _started and not _under_test:
    thread = threading.Thread(target=_start_background_loop, daemon=True)
    thread.start()

    if cfg.supervisor.enabled and cfg.telegram.enabled:
      bot_thread = threading.Thread(target=_start_supervisor_bot, daemon=True, name="supervisor-bot")
      bot_thread.start()
      logger.info("Supervisor Telegram bot started.")

    _started = True


def application(environ, start_response) -> Iterable[bytes]:
  """
  Minimal WSGI entrypoint so gunicorn can supervise the trading loop.
  """
  start_response("200 OK", [("Content-Type", "text/plain")])
  return [b"trAIde trading loop running"]
