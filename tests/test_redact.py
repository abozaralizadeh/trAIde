"""Secrets never reach a log line (2026-10-17: the Telegram bot token was in the system log, 8 lines)."""

import io
import logging

import pytest
import requests

from src.redact import REDACTED, RedactingFormatter, install_log_redaction, redact, secret_values_from_env

FAKE_TOKEN = "123456789:AAFakeTokenForTestsOnly_abcdefghijklmnop"
URL = f"https://api.telegram.org/bot{FAKE_TOKEN}/getUpdates?offset=0"


def test_a_telegram_token_is_redacted_by_its_shape_even_when_nobody_listed_it():
  text = f"HTTPSConnectionPool(host='api.telegram.org', port=443): Max retries exceeded with url: /bot{FAKE_TOKEN}/sendMessage"
  out = redact(text)
  assert FAKE_TOKEN not in out and "/bot" + REDACTED + "/sendMessage" in out


def test_listed_secrets_and_azure_account_keys_are_redacted_and_ordinary_text_is_not():
  out = redact("key=sk-live-0123456789abcdef conn=DefaultEndpointsProtocol=https;AccountKey=abc+/123==;EndpointSuffix=x",
               ["sk-live-0123456789abcdef"])
  assert "sk-live-0123456789abcdef" not in out and "AccountKey=" + REDACTED + ";" in out and "abc+/123" not in out
  assert redact("ETH-USDT long 0.72 at 12:34, stop 2429.5", ["short"]) == "ETH-USDT long 0.72 at 12:34, stop 2429.5"


def test_secret_values_come_from_secret_looking_env_names_only():
  env = {"TELEGRAM_BOT_TOKEN": FAKE_TOKEN, "KUCOIN_API_SECRET": "s3cr3t-value-xyz", "KUCOIN_API_PASSPHRASE": "short",
         "JEV_MODE": "live-mode-value", "AZURE_STORAGE_CONNECTION_STRING": "DefaultEndpointsProtocol=https;AccountKey=k"}
  vals = secret_values_from_env(env)
  assert FAKE_TOKEN in vals and "s3cr3t-value-xyz" in vals and "short" not in vals and "live-mode-value" not in vals


def test_every_handler_scrubs_messages_and_tracebacks():
  log = logging.getLogger("test_redact_handler")
  log.propagate = False
  log.setLevel(logging.INFO)
  buf = io.StringIO()
  handler = logging.StreamHandler(buf)
  handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
  log.handlers = [handler]
  assert install_log_redaction(log, secrets=["sk-live-0123456789abcdef"]) == 1
  assert install_log_redaction(log, secrets=["sk-live-0123456789abcdef"]) == 1     # idempotent: never wrapped twice
  assert isinstance(handler.formatter, RedactingFormatter) and not isinstance(handler.formatter._inner, RedactingFormatter)
  try:
    raise requests.ConnectionError(f"Max retries exceeded with url: {URL}")
  except requests.ConnectionError as exc:
    log.warning("Telegram getUpdates failed: %s", exc, exc_info=True)
  log.info("key in a message: %s", "sk-live-0123456789abcdef")
  out = buf.getvalue()
  assert FAKE_TOKEN not in out and "sk-live-0123456789abcdef" not in out
  assert out.count(REDACTED) >= 3 and "Traceback" in out                     # the traceback was formatted, then scrubbed


def test_the_telegram_modules_scrub_their_own_errors(monkeypatch, caplog):
  from src.telegram_bot import TelegramBotPoller
  poller = TelegramBotPoller(FAKE_TOKEN, "1", lambda t: t)

  def boom(*a, **k):
    raise requests.ConnectionError(f"Max retries exceeded with url: {URL}")

  monkeypatch.setattr("src.telegram_bot.requests.get", boom)
  monkeypatch.setattr("src.telegram_bot.requests.post", boom)
  monkeypatch.setattr("src.telegram_bot.time.sleep", lambda *_: None)
  with caplog.at_level(logging.WARNING):
    assert poller._get_updates() == []
    poller._send_reply("1", "hi")
  assert caplog.records and all(FAKE_TOKEN not in r.getMessage() for r in caplog.records)


def test_both_entry_points_install_it_after_the_config_is_loaded():
  import inspect
  import src.main as main_mod
  src = inspect.getsource(main_mod.main)
  assert src.index("cfg = load_config()") < src.index("install_log_redaction()")
  wsgi_src = open(main_mod.__file__.replace("main.py", "wsgi.py")).read()
  assert wsgi_src.index("cfg = load_config()") < wsgi_src.index("install_log_redaction()")
