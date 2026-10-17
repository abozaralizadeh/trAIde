"""Keep secrets out of every log line (journald via gunicorn's stdout, and the rotating log file).

2026-10-17: the Telegram bot token reached the system log — 8 lines in one log file. Telegram puts the token in
the URL (``api.telegram.org/bot<TOKEN>/sendMessage``), and when a request fails, ``requests`` writes that URL
into the exception text, which both Telegram modules logged as-is. A per-call fix only covers the call sites
someone remembered, so the handlers themselves scrub every formatted line — message and traceback alike — for:

- a Telegram bot token, by its shape (``<bot id>:<30+ url-safe chars>``);
- the exact value of every secret in the environment (names containing KEY / SECRET / TOKEN / PASSPHRASE /
  PASSWORD / CONNECTION_STRING, 8+ characters — shorter values would match ordinary text);
- an Azure storage ``AccountKey=...`` inside a connection string.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Iterable, List, Mapping, Optional

SECRET_ENV_HINTS = ("KEY", "SECRET", "TOKEN", "PASSPHRASE", "PASSWORD", "CONNECTION_STRING")
MIN_SECRET_LEN = 8
# No \b: in ".../bot123456789:AA..." the "t" and the "1" are both word characters, so a word boundary never matches
# exactly where the token leaks; "not preceded by a digit" does.
_TELEGRAM_TOKEN = re.compile(r"(?<!\d)\d{6,12}:[A-Za-z0-9_-]{30,}")
_ACCOUNT_KEY = re.compile(r"(AccountKey=)[^;\s'\"]+", re.IGNORECASE)
REDACTED = "<redacted>"


def secret_values_from_env(env: Optional[Mapping[str, str]] = None) -> List[str]:
  """The values of secret-looking environment variables (longest first, so a secret containing another is
  replaced whole)."""
  env = os.environ if env is None else env
  vals = {
    str(v).strip() for k, v in env.items()
    if v and any(h in str(k).upper() for h in SECRET_ENV_HINTS) and len(str(v).strip()) >= MIN_SECRET_LEN
  }
  return sorted(vals, key=len, reverse=True)


def redact(text: object, secrets: Iterable[str] = ()) -> str:
  """``text`` with every known secret, Telegram token and Azure AccountKey replaced. Never raises."""
  try:
    out = str(text)
    for s in secrets:
      if s and len(s) >= MIN_SECRET_LEN:
        out = out.replace(s, REDACTED)
    out = _TELEGRAM_TOKEN.sub(REDACTED, out)
    return _ACCOUNT_KEY.sub(r"\1" + REDACTED, out)
  except Exception:
    return "<log line withheld: redaction failed>"


class RedactingFormatter(logging.Formatter):
  """Wraps a handler's formatter and scrubs the finished line (exception text included)."""

  def __init__(self, inner: Optional[logging.Formatter], secrets: Iterable[str]) -> None:
    super().__init__()
    self._inner = inner or logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    self._secrets = list(secrets)

  def format(self, record: logging.LogRecord) -> str:
    return redact(self._inner.format(record), self._secrets)


def install_log_redaction(logger: Optional[logging.Logger] = None, secrets: Optional[Iterable[str]] = None) -> int:
  """Put a RedactingFormatter on every handler of ``logger`` (default: root). Idempotent; returns the count."""
  root = logger or logging.getLogger()
  values = secret_values_from_env() if secrets is None else list(secrets)
  done = 0
  for h in root.handlers:
    if isinstance(h.formatter, RedactingFormatter):
      h.formatter._secrets = values          # refresh the secret list, never wrap twice
    else:
      h.setFormatter(RedactingFormatter(h.formatter, values))
    done += 1
  return done
