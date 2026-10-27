"""One live round trip to the judge's endpoint, to check it answers (setup_service.sh runs it on every deploy).

Sends a tiny synthetic market state with the judge's real questions (the call question and the triage pair)
and prints one line: ok with the model and latency, or the reason it failed (scrubbed, never a key). It costs
a fraction of a cent. The Decisions API only exists where gpt-6-luna is deployed and not in East US 2, so a
404 here usually means the region or the deployment name (JUDGE_MODEL / AZURE_OPENAI_DEPLOYMENT).

Usage: TRAIDE_WSGI_AUTOSTART=0 python -m scripts.judge_smoke
"""
from __future__ import annotations

import asyncio
import sys

from src.config import load_config
from src import judge as J

STATE = {
  "situation": J.CALL_SITUATION,
  "symbol": "BTC-USDT",
  "instrument": "USDT-margined perpetual future",
  "summary": {"overallBias": "neutral", "signalStrength": "weak", "dailyBias": "bearish"},
  "session": "US session, weekday",
}


def main() -> int:
  cfg = load_config()
  judge = J.Judge(cfg)
  if not judge.active:
    print(f"JUDGE smoke: {cfg.judge.mode}, nothing to check ({J.startup_line(cfg)})")
    return 0
  questions = J.call_questions(60, 0.0018) + J.triage_questions()
  primary, control = asyncio.run(judge._both(STATE, questions, []))
  st = J.status()
  for which, out in (("primary", primary), ("control", control)):
    tgt = judge.primary if which == "primary" else judge.control
    if tgt is None:
      continue
    if out:
      probs, spread = J.averaged_choice(out["answers"], "move", ("up", "down", "flat"))
      p, _ = J.mirrored(out["answers"], J.TRIAGE_YES, J.TRIAGE_NO)
      print(f"JUDGE smoke ({which}, {tgt['backend']}): ok, model={out['model']} {out['ms']} ms, "
            f"move={probs} spread={spread} triage p={p}")
    else:
      print(f"JUDGE smoke ({which}, {tgt['backend']}): FAILED, {(st.get(which) or {}).get('reason') or 'no answer'}")
  return 0 if primary else 1


if __name__ == "__main__":
  sys.exit(main())
