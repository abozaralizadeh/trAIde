"""The Judge: a decision model that HELPS the trading agent (Luna). It never trades and never competes with her.

Jev (src/jev.py, archived Oct 27) asked "can a second classifier trade from the same labels?" and the answer was
no: its calls lost money, its confidence ran backwards, and 112 of 117 calls agreed with Luna's side. This
module keeps what that experiment taught (docs/story/jev, docs/analysis/2026-10-27-market-and-next-decision-model.md)
and points it at the two places a cheap, fast decision call can make the system more profitable:

* **Call judge.** Every direction call Luna makes is shown to the Decisions API BLIND to her side, family and
  confidence (lesson 6: a second opinion that can see the first one echoes it). It reads the coin in words
  (``jev.jev_state``, lesson 2: labels, not floats) plus 15m / 1h / 4h candle charts, an input Luna does not
  get as a picture, and answers one question: up beyond cost, down beyond cost, or flat, over the playbook's
  holding time. Asked in all three option orders and averaged, with the spread recorded (lesson 3); 'flat' is
  a real outcome with its own criteria (lessons 4 and 8). The answer is stamped on the call's signal probe and
  scored on the SAME settled, de-overlapped returns as Luna's stated confidence (lesson 5: calibrate before
  trusting). Live, and only once its own record says it ranks calls, a call in its proven-losing low band is
  sized at the explore floor. It never vetoes and never sizes up.
* **Run triage.** About 165 agent runs a day end with one order every two days, and each run costs more than
  most trades make (Oct 27 analysis, section 5). Before a flat-book run the judge is asked "will this review
  put a new call on record?" as a mirrored pair of predicates. Shadow: recorded and labelled by what the run
  did. Live, and only once its own record supports it: a run rated below a threshold the MISS BUDGET sets is
  skipped, one in ``1 / explore_rate`` of those still runs (inverse-propensity weighted, so the record stays
  honest), and no gap ever exceeds ``triage_max_skip_min`` (the Sep 26 lesson: fewer runs, fewer probes).

Code keeps control (lesson 1): every number the judge influences passes through a rule here, every answer is
optional (a failure costs only that answer, never a trade), and the version and question wording are hashed
onto every answer (lesson 7, ``judge_build``). Report-only surfaces: the dashboard (``judge``), the Supervisor
(``get_judge_report``) and an hourly log line. Nothing here is shown to the trading agent.

Backends: ``openai`` (Azure OpenAI ``/openai/v1/decisions``, gpt-6-luna, text + images) and ``microsoft``
(Foundry ``/providers/microsoft/v1/systemone``, Microsoft-Decision-1, text only). One is the judge; the other
can run as a control on the same questions (``JUDGE_CONTROL_*``).
"""
from __future__ import annotations

import asyncio
import base64
import functools
import inspect
import json
import logging
import math
import random
import statistics
import struct
import threading
import time
import zlib
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from .edge import (
  SETUP_FAMILIES,
  SIDES,
  _percentile,
  _probe_observations,
  _stratified_rank_corr,
  family_stake_status,
)
from .jev import _rotations, _session_label, build_context, jev_state, market_labels, scrub_detail
from .memory import JUDGE_DIRECTIONS, sanitize_judge_stamp
from .regime import PLAYBOOK_HOLD_MIN

logger = logging.getLogger(__name__)

STATE_VERSION = 1
OPENAI_PATH = "/openai/v1/decisions"
MICROSOFT_PATH = "/providers/microsoft/v1/systemone"
PROBE_HORIZONS = (5, 15, 60, 240)
HORIZON_WORDS = {5: "5 minutes", 15: "15 minutes", 60: "1 hour", 240: "4 hours"}
# (interval, bars, caption). Windows long enough to show structure, short enough to stay legible at 640 px.
CHART_FRAMES = (
  ("15min", 96, "15-minute candles over about the last day"),
  ("1hour", 96, "1-hour candles over about the last 4 days"),
  ("4hour", 90, "4-hour candles over about the last 15 days"),
)
CHART_W, CHART_H = 640, 240
CALIBRATION_BUCKETS = ((0.0, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 1.01))
MIN_SAMPLES = 20                   # same sample bar as the stand-aside and the confidence report
INFORMATIVE_T = 2.0                # same bar as confidence_edge_stats' 'informative'

_warned: Dict[str, float] = {}
_status_lock = threading.Lock()
_status: Dict[str, Dict[str, Any]] = {}
_last_full_run = {"ts": 0.0}


def _num(value: Any) -> Optional[float]:
  try:
    v = float(value)
  except (TypeError, ValueError):
    return None
  return v if math.isfinite(v) else None


def _warn_once(key: str, msg: str, *args: Any, every_sec: float = 3600.0) -> None:
  now = time.time()
  if now - _warned.get(key, 0.0) >= every_sec:
    _warned[key] = now
    logger.warning(msg, *args)


# ── Health: one record per backend, in process ─────────────────────────────────────────────────────────────
# Jev's status read 'ok' for five days while every call returned 402 (Oct 22-27). Here every call updates its
# backend's record, the first failure after a success logs one WARNING, and the recovery logs one INFO.

def _note(which: str, ok: bool, *, ms: Optional[int] = None, reason: Optional[str] = None) -> None:
  now = int(time.time())
  with _status_lock:
    rec = _status.setdefault(which, {"ok": 0, "errors": 0, "state": "idle"})
    prev = rec.get("state")
    if ok:
      rec["ok"] = int(rec.get("ok", 0)) + 1
      rec["state"], rec["lastOkTs"] = "ok", now
      if ms is not None:
        lat = list(rec.get("_lat") or [])[-49:] + [int(ms)]
        rec["_lat"] = lat
        rec["latencyMsP50"] = int(statistics.median(lat))
    else:
      rec["errors"] = int(rec.get("errors", 0)) + 1
      rec["state"], rec["lastErrorTs"] = "error", now
      rec["reason"] = scrub_detail(reason) or "unknown"
  if ok and prev == "error":
    logger.info("JUDGE (%s): answering again", which)
  elif not ok and prev != "error":
    logger.warning("JUDGE (%s): calls are failing: %s", which, scrub_detail(reason) or "unknown")


def status() -> Dict[str, Dict[str, Any]]:
  """Health per backend since this process started (public: counts, state, scrubbed reason, latency)."""
  with _status_lock:
    return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in _status.items()}


def _reset_for_tests() -> None:
  with _status_lock:
    _status.clear()
  _warned.clear()
  _last_full_run["ts"] = 0.0


# ── What the judge reads: words, and (openai backend) pictures ────────────────────────────────────────────

CALL_SITUATION = ("A USDT-margined perpetual futures contract on a crypto exchange. Read the market state and the "
                  "charts and say honestly where price is likely to be. Most short-horizon moves are noise, so a "
                  "confident answer needs clear evidence.")


def call_state(symbol: str, analysis: Dict[str, Any], *, context: Optional[Dict[str, Any]] = None,
               oversold: float = 30.0, overbought: float = 70.0) -> Optional[Dict[str, Any]]:
  """One coin for the call judge: ``jev.jev_state`` (labels only, no balances, gates or scoreboards) with a
  plain description of the task. None when the analysis is unusable. Nothing about the call is in it."""
  state = jev_state(symbol, analysis, context=context, oversold=oversold, overbought=overbought)
  if state is None:
    return None
  return {"situation": CALL_SITUATION, **state}


def _move_size(pct: Any) -> str:
  v = abs(_num(pct) or 0.0)
  return ("a small" if v < 1 else "a moderate" if v < 3 else "a large" if v < 6 else "a very large")


def _trigger_words(triggers: Any) -> List[str]:
  """Why this review is happening, in words (main.py's trigger strings)."""
  out: List[str] = []
  for raw in list(triggers or [])[:24]:
    text = str(raw or "")
    parts = text.split(":")
    kind = parts[0]
    sym = parts[1] if len(parts) > 1 else ""
    if kind in ("price_move", "pending_price_move") and len(parts) >= 3:
      out.append(f"{sym}: {_move_size(parts[2].rstrip('%'))} price move since its last review")
    elif kind == "initial":
      out.append(f"{sym}: first look since the trader restarted")
    elif kind == "auto_trigger":
      out.append(f"{sym}: a price alert the trader set earlier has fired")
    elif kind == "idle_threshold":
      out.append("routine check: nothing specific changed")
    else:
      out.append(f"event: {kind.replace('_', ' ')}")
  return list(dict.fromkeys(out))[:12]


def _ago_words(minutes: Any) -> str:
  m = _num(minutes)
  if m is None:
    return "no new call on record yet"
  if m < 30:
    return "under half an hour ago"
  if m < 90:
    return "about an hour ago"
  if m < 240:
    return "a few hours ago"
  if m < 720:
    return "earlier today (4 to 12 hours ago)"
  if m < 2880:
    return "a day or two ago"
  return "more than two days ago"


def _count_words(k: int, n: int) -> str:
  if n <= 0:
    return "no earlier reviews on record"
  return f"{'none' if k == 0 else 'all' if k == n else k} of the last {n} reviews put a new call on record"


def playbook_words(signal_edge: Any) -> Dict[str, List[str]]:
  """Which playbook sides the trader may size now and which it may only submit for the record."""
  by_family = (signal_edge or {}).get("by_family") or {}
  open_, aside = [], []
  for fam in SETUP_FAMILIES:
    if fam == "other" or not isinstance(by_family.get(fam), dict):
      continue
    for side in SIDES:
      try:
        bench = bool(family_stake_status(signal_edge, fam, side=side).get("standAside"))
      except Exception:
        continue
      (aside if bench else open_).append(f"{fam.replace('_', ' ')} {side}")
  return {"tradeable": open_, "recordOnly": aside}


TRIAGE_SITUATION = ("An automated crypto futures trader is about to run a full market review. It holds no position "
                    "and no resting order. A review costs money and most end with no new trade. It proposes a "
                    "trade only when a playbook fits a coin; on a playbook that is 'record only' it may still "
                    "submit a setup so the call is measured, knowing it will be refused.")


def triage_state(*, triggers: Any, market_state: Any, signal_edge: Any, recent_useful: Tuple[int, int],
                 last_call_age_min: Any, now: Optional[float] = None) -> Dict[str, Any]:
  """What triage decides on: why the review is happening, the market, which playbooks are open, and how the
  last reviews went, all in words. No balances, no prices, no account numbers."""
  now = float(now if now is not None else time.time())
  state: Dict[str, Any] = {
    "situation": TRIAGE_SITUATION,
    "session": _session_label(now),
    "whyThisReview": _trigger_words(triggers) or ["routine check: nothing specific changed"],
    "playbooks": playbook_words(signal_edge),
    "recentReviews": _count_words(*recent_useful),
    "lastNewCall": _ago_words(last_call_age_min),
  }
  market = market_labels(market_state)
  if market:
    state["market"] = market
  return state


def render_candles(bars: List[List[float]], width: int = CHART_W, height: int = CHART_H) -> Optional[bytes]:
  """A candlestick chart as PNG bytes: green closed up, red closed down, a grey dashed line at the last close.
  No text, no axes, no numbers (the caption says what it is). Pure Python (zlib only). None if unusable."""
  rows = []
  for b in bars or []:
    try:
      o, h, l, c = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    except (TypeError, ValueError, IndexError):
      continue
    if all(math.isfinite(v) and v > 0 for v in (o, h, l, c)):
      rows.append((o, max(h, o, c), min(l, o, c), c))
  if len(rows) < 10:
    return None
  hi, lo = max(r[1] for r in rows), min(r[2] for r in rows)
  pad = (hi - lo) * 0.04 or hi * 0.001
  hi, lo = hi + pad, lo - pad
  w, hgt = int(width), int(height)
  px = bytearray(b"\xff" * (w * hgt * 3))
  up, down, grey = b"\x26\xa6\x5b", b"\xdc\x35\x45", b"\x90\x90\x90"

  def y_of(v: float) -> int:
    return max(0, min(hgt - 1, int(round((hi - v) / (hi - lo) * (hgt - 1)))))

  def fill(x0: int, x1: int, y0: int, y1: int, color: bytes) -> None:
    x0, x1 = max(0, x0), min(w - 1, x1)
    if x1 < x0:
      return
    span = color * (x1 - x0 + 1)
    for y in range(min(y0, y1), max(y0, y1) + 1):
      off = (y * w + x0) * 3
      px[off:off + len(span)] = span

  y_last = y_of(rows[-1][3])
  for x in range(0, w, 8):
    fill(x, x + 3, y_last, y_last, grey)
  slot = w / len(rows)
  body = max(1, int(slot * 0.7))
  for i, (o, h, l, c) in enumerate(rows):
    color = up if c >= o else down
    x0 = int(i * slot + (slot - body) / 2)
    xc = x0 + body // 2
    fill(xc, xc, y_of(h), y_of(l), color)
    fill(x0, x0 + body - 1, y_of(max(o, c)), y_of(min(o, c)), color)
  raw = b"".join(b"\x00" + bytes(px[y * w * 3:(y + 1) * w * 3]) for y in range(hgt))

  def chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

  return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, hgt, 8, 2, 0, 0, 0))
          + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def chart_images(bars_by_interval: Any) -> List[Tuple[str, str]]:
  """``[(caption, data_url)]`` for the frames that have enough bars. Total: a broken frame is skipped."""
  out: List[Tuple[str, str]] = []
  for interval, n, caption in CHART_FRAMES:
    try:
      png = render_candles(list((bars_by_interval or {}).get(interval) or [])[-n:])
    except Exception:
      png = None
    if png:
      text = (f"Chart {len(out) + 1}: {caption}, oldest on the left, newest on the right. Green candles closed "
              "higher than they opened, red ones lower. The grey dashed line is the latest close.")
      out.append((text, "data:image/png;base64," + base64.b64encode(png).decode("ascii")))
  return out


# ── The questions ──────────────────────────────────────────────────────────────────────────────────────────

def call_questions(horizon_min: int, cost_pct: float) -> List[Dict[str, Any]]:
  """One question in every cyclic order of its options (lesson 3), so a position bias averages out.

  ``cost_pct`` is the round-trip cost as a fraction (the probe cost). 'flat' is the no-match outcome with its
  own criteria: a move that would not pay the cost either way.
  """
  words = HORIZON_WORDS.get(int(horizon_min), f"{int(horizon_min)} minutes")
  cost = max(0.0, float(cost_pct or 0.0)) * 100
  instructions = (f"Where will this contract's price be {words} from now, compared with the price now? A round "
                  f"trip of trading costs is about {cost:.2f}% of the price, so a smaller move either way is "
                  "flat. Judge only from the market state and the charts.")
  criteria = {
    "up": f"Higher than now by more than about {cost:.2f}%.",
    "down": f"Lower than now by more than about {cost:.2f}%.",
    "flat": f"Within about {cost:.2f}% of the price now, either way.",
  }
  return [{"name": f"move_{i}", "type": "choice", "instructions": instructions,
           "options": {label: criteria[label] for label in order}}
          for i, order in enumerate(_rotations(JUDGE_DIRECTIONS))]


TRIAGE_YES = "calls"
TRIAGE_NO = "stays_flat"


def triage_questions() -> List[Dict[str, Any]]:
  """The same question asked both ways round (a predicate has no option order to rotate, so the framing is)."""
  return [
    {"name": TRIAGE_YES, "type": "predicate",
     "instructions": "Will the trader propose at least one new futures entry (a long or a short on any coin) "
                     "in this review, including a setup submitted only for the record?",
     "criteria": {"true": "It submits at least one new entry or setup.",
                  "false": "It ends the review without submitting any entry."}},
    {"name": TRIAGE_NO, "type": "predicate",
     "instructions": "Will the trader end this review without proposing any new futures entry, and stay flat?",
     "criteria": {"true": "It ends the review without submitting any entry.",
                  "false": "It submits at least one new entry or setup."}},
  ]


@functools.lru_cache(maxsize=1)
def judge_build() -> Dict[str, str]:
  """``{code, prompt}`` for the judge's answers: the running commit and a hash of everything that writes what the
  judge sees (lesson 7). Any wording, label or chart change gets a new hash."""
  from .buildinfo import build_stamp
  from .jev import jev_build
  try:
    parts = [inspect.getsource(f) for f in (
      call_state, triage_state, _trigger_words, _ago_words, _count_words, playbook_words, render_candles,
      chart_images, call_questions, triage_questions, _openai_body, _microsoft_body,
    )]
  except (OSError, TypeError):
    parts = []
  parts.append(CALL_SITUATION + TRIAGE_SITUATION + str((jev_build() or {}).get("prompt")))
  return build_stamp("".join(parts) + f"|judge-state-v{STATE_VERSION}")


def _prompt_hash() -> str:
  return str((judge_build() or {}).get("prompt") or "")[:16]


# ── Transport: both backends, one wire-neutral question form ──────────────────────────────────────────────

def _openai_body(model: str, state: Dict[str, Any], questions: List[Dict[str, Any]],
                 images: List[Tuple[str, str]]) -> Dict[str, Any]:
  text = json.dumps(state, ensure_ascii=False, sort_keys=True)
  if images:
    content: List[Dict[str, Any]] = [{"type": "input_text", "text": text}]
    for caption, url in images:
      content.append({"type": "input_text", "text": caption})
      content.append({"type": "input_image", "image_url": url})
    payload: Any = [{"role": "user", "content": content}]
  else:
    payload = text
  qs = []
  for q in questions:
    if q["type"] == "choice":
      qs.append({"type": "choice", "name": q["name"], "instructions": q["instructions"],
                 "choices": [{"value": k, "description": v} for k, v in q["options"].items()]})
    else:
      crit = q.get("criteria") or {}
      extra = (f" Yes means: {crit['true']} No means: {crit['false']}" if crit.get("true") and crit.get("false")
               else "")
      qs.append({"type": "predicate", "name": q["name"], "instructions": q["instructions"] + extra})
  return {"model": model, "input": payload, "questions": qs}


def _microsoft_body(model: str, state: Dict[str, Any], questions: List[Dict[str, Any]],
                    images: List[Tuple[str, str]]) -> Dict[str, Any]:
  qs: Dict[str, Any] = {}
  for q in questions:                     # text only: Microsoft-Decision-1 takes no images
    if q["type"] == "choice":
      qs[q["name"]] = {"type": "choice", "instructions": q["instructions"], "criteria": dict(q["options"])}
    else:
      item = {"type": "noul", "instructions": q["instructions"]}
      if q.get("criteria"):
        item["criteria"] = dict(q["criteria"])
      qs[q["name"]] = item
  return {"model": model, "state": state, "questions": qs}


def _prob_map(raw: Any) -> Dict[str, float]:
  out: Dict[str, float] = {}
  if isinstance(raw, dict):
    items = raw.items()
  elif isinstance(raw, list):
    items = [((r.get("value") if r.get("value") is not None else r.get("label")), r.get("probability"))
             for r in raw if isinstance(r, dict)]
  else:
    items = []
  for key, val in items:
    v = _num(val)
    if key is not None and v is not None:
      out[str(key)] = max(0.0, min(1.0, v))
  return out


def _parsed(answer: Any) -> Optional[Dict[str, Any]]:
  """One answer as ``{'probs': {...}}`` (choice) or ``{'p': x}`` (predicate / noul); None for a refusal."""
  if not isinstance(answer, dict) or str(answer.get("type") or "").lower() == "refusal":
    return None
  probs = _prob_map(answer.get("probabilities"))
  p = _num(answer.get("probability"))
  if p is None:                           # Microsoft-Decision-1 puts a noul's P(true) under "noul" (Nov 3 live reply)
    p = _num(answer.get("noul"))
  if p is None and probs and set(probs) <= {"true", "false"}:
    p = probs.get("true", 1.0 - probs.get("false", 0.5))
  if p is not None:
    return {"p": max(0.0, min(1.0, p))}
  if probs:
    return {"probs": probs}
  choice = answer.get("choice")
  if choice is not None:
    return {"probs": {str(choice): 1.0}}
  return None


def parse_response(payload: Any) -> Dict[str, Dict[str, Any]]:
  """``{question name: parsed answer}`` from either backend's response (openai: a list; microsoft: a dict)."""
  answers = (payload or {}).get("answers") if isinstance(payload, dict) else None
  out: Dict[str, Dict[str, Any]] = {}
  if isinstance(answers, list):
    for a in answers:
      if isinstance(a, dict) and a.get("name"):
        parsed = _parsed(a)
        if parsed:
          out[str(a["name"])] = parsed
  elif isinstance(answers, dict):
    for name, a in answers.items():
      parsed = _parsed(a)
      if parsed:
        out[str(name)] = parsed
  return out


def averaged_choice(answers: Dict[str, Dict[str, Any]], prefix: str,
                    labels: Tuple[str, ...]) -> Tuple[Dict[str, float], Optional[float]]:
  """Mean distribution over a question's rotations and the widest per-label gap between them ({}, None if none
  came back). Each rotation is renormalised over the offered labels first."""
  dists = []
  for i in range(len(labels)):
    probs = (answers.get(f"{prefix}_{i}") or {}).get("probs") or {}
    total = sum(probs.get(label, 0.0) for label in labels)
    if total > 0:
      dists.append({label: probs.get(label, 0.0) / total for label in labels})
  if not dists:
    return {}, None
  mean = {label: round(sum(d[label] for d in dists) / len(dists), 4) for label in labels}
  spread = max(max(d[label] for d in dists) - min(d[label] for d in dists) for label in labels) if len(dists) > 1 else 0.0
  return mean, round(spread, 4)


def mirrored(answers: Dict[str, Dict[str, Any]], yes: str, no: str) -> Tuple[Optional[float], Optional[float]]:
  """P(yes) from a question and its mirror: the mean of p(yes) and 1 - p(no), and the gap between them."""
  a, b = (answers.get(yes) or {}).get("p"), (answers.get(no) or {}).get("p")
  vals = [v for v in (a, None if b is None else 1.0 - b) if v is not None]
  if not vals:
    return None, None
  return round(sum(vals) / len(vals), 4), (round(abs(vals[0] - vals[1]), 4) if len(vals) == 2 else None)


def target(cfg: Any, which: str = "primary") -> Optional[Dict[str, str]]:
  """``{backend, url, key, model}`` for the judge or its control, or None when it is not configured."""
  j = cfg.judge
  azure = getattr(cfg, "azure", None)
  if which == "control":
    if not j.control_endpoint:
      return None
    backend, endpoint = j.control_backend, j.control_endpoint
    key, model = (j.control_api_key or j.api_key or getattr(azure, "api_key", "")), j.control_model
  else:
    backend = j.backend
    endpoint = j.endpoint or getattr(azure, "endpoint", "")
    key = j.api_key or getattr(azure, "api_key", "")
    model = j.model or getattr(azure, "deployment", "")
  if not (endpoint and key and model):
    return None
  path = OPENAI_PATH if backend == "openai" else MICROSOFT_PATH
  return {"backend": backend, "url": str(endpoint).rstrip("/") + path, "key": str(key), "model": str(model)}


async def _ask(tgt: Dict[str, str], state: Dict[str, Any], questions: List[Dict[str, Any]],
               images: List[Tuple[str, str]], *, timeout: float, transport: Any = None) -> Dict[str, Any]:
  """One request. A fresh client per call, so nothing async outlives its event loop (the Sep 2026 'Event loop
  is closed' lesson). Raises on any failure; the caller turns that into a health note."""
  build_body = _openai_body if tgt["backend"] == "openai" else _microsoft_body
  body = build_body(tgt["model"], state, questions, images if tgt["backend"] == "openai" else [])
  t0 = time.monotonic()
  async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
    resp = await client.post(tgt["url"], json=body,
                             headers={"api-key": tgt["key"], "Content-Type": "application/json"})
  ms = int((time.monotonic() - t0) * 1000)
  if resp.status_code >= 400:
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
  payload = resp.json()
  answers = parse_response(payload)
  if not answers:
    raise RuntimeError("no usable answers (every question refused or missing)")
  return {"answers": answers, "model": str(payload.get("model") or tgt["model"])[:80], "ms": ms}


def call_horizon(family: Any, weights: Any) -> int:
  """The horizon the call judge asks about: a time-held playbook's hold, else the horizon carrying the most
  weight in the family's own holding-time mix, else 1 hour. Frozen on the stamp, so the call is scored at the
  horizon it was asked about (no knife-edge when the mix moves later)."""
  fam = str(family or "").strip().lower() or "other"
  held = PLAYBOOK_HOLD_MIN.get(fam)
  if held:
    return min(PROBE_HORIZONS, key=lambda h: abs(math.log(h) - math.log(held)))
  mix = (weights or {}).get(fam) if isinstance(weights, dict) else None
  if isinstance(mix, dict) and mix:
    try:
      best = max(((float(w), int(h)) for h, w in mix.items() if int(h) in PROBE_HORIZONS and float(w) > 0))
      return best[1]
    except (TypeError, ValueError):
      pass
  return 60


class Judge:
  """The judge's runtime: config, the two targets, and the two questions. Holds no async state (each call makes
  its own client). Built once in main.py and handed to every agent run; tests pass fake transports."""

  def __init__(self, cfg: Any, *, transport: Any = None, control_transport: Any = None,
               rng: Optional[random.Random] = None):
    self.cfg = cfg
    self.mode = str(cfg.judge.mode or "off")
    self.primary = target(cfg, "primary")
    self.control = target(cfg, "control")
    self.transport = transport
    self.control_transport = control_transport
    self.rng = rng or random.Random()

  @property
  def active(self) -> bool:
    return self.mode in ("shadow", "live") and self.primary is not None

  @property
  def live(self) -> bool:
    return self.active and self.mode == "live"

  async def _both(self, state: Dict[str, Any], questions: List[Dict[str, Any]],
                  images: List[Tuple[str, str]]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    timeout = float(self.cfg.judge.timeout_sec)

    async def one(which: str, tgt: Optional[Dict[str, str]], transport: Any) -> Optional[Dict[str, Any]]:
      if tgt is None:
        return None
      try:
        out = await asyncio.wait_for(_ask(tgt, state, questions, images, timeout=timeout, transport=transport),
                                     timeout=timeout + 1.0)
        _note(which, True, ms=out["ms"])
        return out
      except Exception as exc:
        _note(which, False, reason=f"{type(exc).__name__}: {exc}")
        return None

    primary, control = await asyncio.gather(
      one("primary", self.primary, self.transport),
      one("control", self.control, self.control_transport),
    )
    return primary, control

  async def judge_call(self, *, symbol: str, side: str, horizon_min: int, cost_pct: float,
                       analysis: Dict[str, Any], context: Optional[Dict[str, Any]] = None,
                       bars: Any = None, bench: Optional[bool] = None) -> Optional[Dict[str, Any]]:
    """The blind second opinion on one call, as a probe stamp (``memory.sanitize_judge_stamp``), or None.

    ``side`` is used only to score the answer (support = P(side) minus P(opposite)); the judge never sees it."""
    if not (self.active and self.cfg.judge.call_judge):
      return None
    rc = getattr(self.cfg, "regime", None)
    state = call_state(symbol, analysis, context=context,
                       oversold=float(getattr(rc, "fade_extreme_oversold_rsi", 30.0) or 30.0),
                       overbought=float(getattr(rc, "fade_extreme_overbought_rsi", 70.0) or 70.0))
    if state is None:
      return None
    images = chart_images(bars) if (self.cfg.judge.chart_images and self.primary["backend"] == "openai") else []
    primary, control = await self._both(state, call_questions(horizon_min, cost_pct), images)
    side_dir = "up" if str(side).lower() in ("buy", "long") else "down"
    opp_dir = "down" if side_dir == "up" else "up"

    def answer(out: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
      if not out:
        return None
      probs, spread = averaged_choice(out["answers"], "move", JUDGE_DIRECTIONS)
      if not probs:
        return None
      return {"p": probs, "s": round(probs[side_dir] - probs[opp_dir], 4), "spread": spread,
              "model": out["model"], "build": _prompt_hash(), "ms": out["ms"]}

    main, ctrl = answer(primary), answer(control)
    if main is None and ctrl is None:
      return None
    stamp: Dict[str, Any] = {"h": int(horizon_min), **(main or {})}
    if ctrl is not None:
      stamp["c"] = ctrl
    if bench is not None:
      stamp["bench"] = bool(bench)
    if images and main is not None:
      stamp["img"] = len(images)
    return sanitize_judge_stamp(stamp)

  async def ask_triage(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """P(this review puts a new call on record), both ways round, from the judge (and the control)."""
    if not (self.active and self.cfg.judge.triage):
      return None
    primary, control = await self._both(state, triage_questions(), [])

    def answer(out: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
      if not out:
        return None
      p, spread = mirrored(out["answers"], TRIAGE_YES, TRIAGE_NO)
      return None if p is None else {"p": p, "spread": spread, "model": out["model"], "ms": out["ms"]}

    main, ctrl = answer(primary), answer(control)
    if main is None and ctrl is None:
      return None
    out = dict(main or {"p": None})
    out["build"] = _prompt_hash()
    if ctrl is not None:
      out["c"] = ctrl
    return out


# ── Scoring the call judge on our own outcomes (lesson 5) ─────────────────────────────────────────────────

def _side_prob(stamp: Dict[str, Any], side: str) -> Optional[float]:
  return _num((stamp.get("p") or {}).get("up" if side == "long" else "down"))


def _row(nets: List[float]) -> Dict[str, Any]:
  n = len(nets)
  if n == 0:
    return {"n": 0}
  mean = sum(nets) / n
  se = (statistics.stdev(nets) / math.sqrt(n)) if n > 1 else 0.0
  return {"n": n, "netPct": round(mean * 100, 4), "stderrPct": round(se * 100, 4),
          "t": round(mean / se, 2) if se > 0 else None,
          "rightWay": round(sum(1 for v in nets if v > 0) / n, 3)}


def call_scoreboard(probes: List[Dict[str, Any]], *, cost_pct: float, source: str = "judge",
                    min_samples: int = MIN_SAMPLES, informative_t: float = INFORMATIVE_T) -> Dict[str, Any]:
  """Does the judge's read rank Luna's calls? REPORT ONLY, except the one live rule ``live_size_factor`` reads.

  Each judged call is scored once, at the horizon it was asked about, on the same de-overlapped settled return
  (``edge._probe_observations``) every family verdict uses, net of ``cost_pct``. ``source`` 'judge' reads the
  primary answer, 'control' the control's.

  * ``ranking``: within-day rank correlation of the support (P(side) minus P(opposite)) with the net return,
    the same statistic ``confidence_edge_stats`` uses, so a level shift between days cannot pass for skill.
    ``lunaConfidence`` is Luna's stated confidence on the SAME calls, for a like-for-like comparison.
  * ``bands``: the calls split at the support's own rolling terciles (no fixed cut-offs), net per band.
  * ``agree`` / ``disagree``: calls where the judge leaned with Luna's side vs against it (lesson 6: echo).
  * ``onBenchedSides``: the top band on sides that were stood aside at the time. Evidence for the owner on
    whether the judge could ever re-open a benched side; nothing acts on it.
  * ``calibration``: right-way share per P(side) bucket.
  * ``verdict``: 'insufficient data' / 'informative' / 'inverted' / 'not demonstrated' (|t| vs ``informative_t``).
  """
  out: Dict[str, Any] = {"source": source, "costPct": round(float(cost_pct) * 100, 4), "n": 0,
                         "verdict": "insufficient data"}
  try:
    def pick(ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
      stamp = ctx.get("judge") if isinstance(ctx.get("judge"), dict) else None
      if stamp and source == "control":
        stamp = {**stamp.get("c"), "h": stamp.get("h"), "bench": stamp.get("bench")} if isinstance(stamp.get("c"), dict) else None
      return stamp if stamp and _num(stamp.get("s")) is not None and stamp.get("h") else None

    obs = []
    for row, ctx, horizon, signed in _probe_observations(probes, PROBE_HORIZONS, require=lambda c: pick(c) is not None):
      stamp = pick(ctx)
      if int(stamp["h"]) != int(horizon):
        continue
      side = str(ctx.get("positionSide") or "")
      obs.append({"ts": int(row.get("ts") or 0), "s": float(stamp["s"]), "net": signed - float(cost_pct),
                  "pSide": _side_prob(stamp, side), "conf": _num(ctx.get("confidence")),
                  "bench": bool(stamp.get("bench")), "spread": _num(stamp.get("spread"))})
    out["n"] = len(obs)
    if not obs:
      return out
    by_day: Dict[int, List[tuple]] = {}
    conf_day: Dict[int, List[tuple]] = {}
    for o in obs:
      by_day.setdefault(o["ts"] // 86400, []).append((o["s"], o["net"]))
      if o["conf"] is not None:
        conf_day.setdefault(o["ts"] // 86400, []).append((o["conf"], o["net"]))
    ranking = _stratified_rank_corr(list(by_day.values()))
    out["ranking"] = ranking
    out["lunaConfidence"] = _stratified_rank_corr(list(conf_day.values()))
    out["all"] = _row([o["net"] for o in obs])
    supports = sorted(o["s"] for o in obs)
    cuts = (_percentile(supports, 1 / 3), _percentile(supports, 2 / 3)) if len(supports) >= 3 else None
    if cuts:
      out["cuts"] = [round(cuts[0], 4), round(cuts[1], 4)]
      out["bands"] = {
        "low": _row([o["net"] for o in obs if o["s"] <= cuts[0]]),
        "mid": _row([o["net"] for o in obs if cuts[0] < o["s"] <= cuts[1]]),
        "high": _row([o["net"] for o in obs if o["s"] > cuts[1]]),
      }
      out["onBenchedSides"] = _row([o["net"] for o in obs if o["bench"] and o["s"] > cuts[1]])
    out["agree"] = _row([o["net"] for o in obs if o["s"] > 0])
    out["disagree"] = _row([o["net"] for o in obs if o["s"] < 0])
    out["agreeShare"] = round(sum(1 for o in obs if o["s"] > 0) / len(obs), 3)
    spreads = [o["spread"] for o in obs if o["spread"] is not None]
    if spreads:
      out["orderSpreadP50"] = round(statistics.median(spreads), 4)
    calib = []
    for lo, hi in CALIBRATION_BUCKETS:
      nets = [o["net"] for o in obs if o["pSide"] is not None and lo <= o["pSide"] < hi]
      if nets:
        calib.append({"band": f"{lo:.1f}-{min(hi, 1.0):.1f}", **_row(nets)})
    out["calibration"] = calib
    if len(obs) >= min_samples and ranking.get("n", 0) >= min_samples and ranking.get("t") is not None:
      t = float(ranking["t"])
      out["verdict"] = ("informative" if t >= informative_t else "inverted" if t <= -informative_t
                        else "not demonstrated")
    low = (out.get("bands") or {}).get("low") or {}
    out["shrinkLowBand"] = bool(
      out["verdict"] == "informative" and int(low.get("n") or 0) >= min_samples
      and (_num(low.get("netPct")) or 0.0) <= 0 and (_num(low.get("t")) or 0.0) <= -1.0
    )
  except Exception as exc:
    logger.warning("JUDGE: call scoreboard unavailable (%s)", exc)
  return out


def live_size_factor(stamp: Any, board: Any, *, explore_factor: float) -> float:
  """The size factor the judge applies in live mode: the explore floor for a call in its low band, ONLY while
  the board proves that band loses (``shrinkLowBand``); 1.0 otherwise. It never raises size and never refuses."""
  try:
    if not (isinstance(stamp, dict) and isinstance(board, dict) and board.get("shrinkLowBand")):
      return 1.0
    s, cut = _num(stamp.get("s")), _num((board.get("cuts") or [None])[0])
    if s is None or cut is None or s > cut:
      return 1.0
    return max(0.0, min(1.0, float(explore_factor)))
  except Exception:
    return 1.0


# ── Run triage: the policy, the decision, the report ──────────────────────────────────────────────────────

def _useful(row: Dict[str, Any]) -> Optional[bool]:
  oc = row.get("outcome")
  if not isinstance(oc, dict):
    return None
  return int(oc.get("probes") or 0) > 0 or int(oc.get("orders") or 0) > 0


def _auc_stats(rows: List[Tuple[Any, ...]]) -> Optional[Tuple[float, float]]:
  """``(auc, t)`` for ``(p, useful[, weight])`` rows, or None without both kinds. AUC = P(a useful run is rated
  above a useless one), ties count half, each pair weighted by both rows' weights (explore rows stand for the
  skips they represent, so live skipping does not bend the AUC it is armed on). ``t`` = (AUC - 0.5) / SE, SE by
  Hanley-McNeil (1982) on each side's Kish effective n (equal to the plain count when every weight is 1)."""
  rows = [(float(r[0]), bool(r[1]), float(r[2]) if len(r) > 2 and r[2] is not None else 1.0) for r in rows]
  rows = [r for r in rows if r[2] > 0]
  pos_w = [w for _, u, w in rows if u]
  neg_w = [w for _, u, w in rows if not u]
  if not pos_w or not neg_w:
    return None
  wp, wn = sum(pos_w), sum(neg_w)
  # one pass up the sorted scores: a useful row beats the useless weight strictly below it, ties count half
  below, wins, i = 0.0, 0.0, 0
  ordered = sorted(rows, key=lambda r: r[0])
  while i < len(ordered):
    j = i
    while j < len(ordered) and ordered[j][0] == ordered[i][0]:
      j += 1
    tie_neg = sum(w for _, u, w in ordered[i:j] if not u)
    wins += sum(w for _, u, w in ordered[i:j] if u) * (below + tie_neg / 2)
    below += tie_neg
    i = j
  a = wins / (wp * wn)
  n1 = wp * wp / sum(w * w for w in pos_w)
  n2 = wn * wn / sum(w * w for w in neg_w)
  q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
  var = (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n2 - 1) * (q2 - a * a)) / (n1 * n2)
  se = math.sqrt(var) if var > 0 else 0.0
  t = (a - 0.5) / se if se > 0 else (99.0 if a > 0.5 else -99.0 if a < 0.5 else 0.0)
  return round(a, 3), round(max(-99.0, min(99.0, t)), 2)   # capped so the dashboard JSON never holds inf


def _auc(rows: List[Tuple[Any, ...]]) -> Optional[float]:
  """The AUC of :func:`_auc_stats` alone."""
  st = _auc_stats(rows)
  return st[0] if st else None


def triage_policy(rows: List[Dict[str, Any]], cfg: Any) -> Dict[str, Any]:
  """The skip threshold the record supports: the highest p such that skipping every run rated below it would
  have missed at most ``triage_miss_budget`` of the (weighted) call-making runs. Explore runs carry weight
  1 / explore rate (inverse propensity), so live skipping does not bias the record it is judged on."""
  j = cfg.judge
  labelled = [(float(r["p"]), bool(_useful(r)), float(_num(r.get("w")) or 1.0)) for r in rows or []
              if isinstance(r, dict) and _num(r.get("p")) is not None and _useful(r) is not None]
  n, useful = len(labelled), sum(1 for _, u, _ in labelled if u)
  st = _auc_stats(labelled)
  out: Dict[str, Any] = {"armed": False, "threshold": None, "n": n, "useful": useful,
                         "auc": st[0] if st else None, "aucT": st[1] if st else None}
  if n < int(j.triage_min_runs) or useful < int(j.triage_min_useful):
    out["reason"] = f"needs {int(j.triage_min_runs)} labelled runs with {int(j.triage_min_useful)} that made a call"
    return out
  # A miss budget alone arms on noise: any score lets SOME low threshold skip a few runs inside the budget, so
  # until Nov 16 triage armed at AUC 0.454 (worse than a coin, n 568). The rating must first beat chance by the
  # same t >= 2 bar the call scoreboard uses for 'informative'.
  if not st or st[1] < INFORMATIVE_T:
    out["reason"] = (f"rating does not beat chance yet (AUC {st[0]:.2f}, t {st[1]:+.1f} < {INFORMATIVE_T:g})"
                     if st else "no AUC yet (needs both useful and useless runs)")
    return out
  total_w = sum(w for _, _, w in labelled)
  useful_w = sum(w for _, u, w in labelled if u)
  best = None
  for tau in sorted({p for p, _, _ in labelled}):
    missed = sum(w for p, u, w in labelled if u and p < tau)
    if missed / useful_w > float(j.triage_miss_budget):
      break
    skipped = sum(w for p, _, w in labelled if p < tau)
    best = (tau, skipped / total_w, missed / useful_w)
  if not best or best[1] <= 0:
    out["reason"] = "no threshold skips anything inside the miss budget"
    return out
  out.update({"armed": True, "threshold": round(best[0], 4), "skipShare": round(best[1], 3),
              "missShare": round(best[2], 3)})
  return out


def triage_decision(cfg: Any, policy: Dict[str, Any], p: Any, *, live: bool, eligible: bool,
                    since_full_run_sec: float, rng: random.Random) -> Tuple[str, float, bool]:
  """``(decision, weight, would_skip)`` for one triaged run. decision: 'ran' / 'skipped' / 'explore' /
  'cadence'. Only a live, eligible run rated below an armed threshold can be skipped, never after a gap of
  ``triage_max_skip_min``, and one in ``1 / explore_rate`` of them still runs as an 'explore' (weight 1/rate)."""
  pv = _num(p)
  tau = _num((policy or {}).get("threshold"))
  would_skip = bool(eligible and (policy or {}).get("armed") and pv is not None and tau is not None and pv < tau)
  if not (live and would_skip):
    return "ran", 1.0, would_skip
  if since_full_run_sec >= float(cfg.judge.triage_max_skip_min) * 60.0:
    return "cadence", 1.0, would_skip
  rate = float(cfg.judge.triage_explore_rate)
  if rng.random() < rate:
    return "explore", round(1.0 / rate, 4), would_skip
  return "skipped", 0.0, would_skip


def mark_full_run(ts: Optional[float] = None) -> None:
  _last_full_run["ts"] = float(ts if ts is not None else time.time())


def since_full_run(now: Optional[float] = None) -> float:
  last = _last_full_run["ts"]
  return float("inf") if last <= 0 else float(now if now is not None else time.time()) - last


def triage_report(rows: List[Dict[str, Any]], cfg: Any, *, now: Optional[float] = None) -> Dict[str, Any]:
  """Counts and shares only: how often triage was asked, how often the run made a call, what a skip rule would
  save and miss, and what live skipping actually did."""
  now = float(now if now is not None else time.time())
  rows = [r for r in rows or [] if isinstance(r, dict)]
  day = [r for r in rows if now - float(_num(r.get("ts")) or 0) <= 86400]
  labelled = [r for r in rows if _useful(r) is not None]

  def counts(sel: List[Dict[str, Any]]) -> Dict[str, Any]:
    lab = [r for r in sel if _useful(r) is not None]
    return {
      "asked": len(sel),
      "answered": sum(1 for r in sel if _num(r.get("p")) is not None),
      "usefulShare": round(sum(1 for r in lab if _useful(r)) / len(lab), 3) if lab else None,
      "wouldSkip": sum(1 for r in sel if r.get("wouldSkip")),
      "skipped": sum(1 for r in sel if r.get("decision") == "skipped"),
      "explored": sum(1 for r in sel if r.get("decision") == "explore"),
      "exploreMissed": sum(1 for r in sel if r.get("decision") == "explore" and _useful(r)),
    }

  ps = [float(r["p"]) for r in labelled if _num(r.get("p")) is not None]
  out = {"all": counts(rows), "last24h": counts(day), "policy": triage_policy(rows, cfg),
         "pP50": round(statistics.median(ps), 3) if ps else None}
  ctrl = [(float(r["c"]["p"]), bool(_useful(r))) for r in labelled
          if isinstance(r.get("c"), dict) and _num(r["c"].get("p")) is not None]
  if ctrl:
    out["control"] = {"n": len(ctrl), "auc": _auc(ctrl)}
  return out


# ── Reports ────────────────────────────────────────────────────────────────────────────────────────────────

def judge_report(memory: Any, cfg: Any, *, cost_pct: float) -> Dict[str, Any]:
  """Everything the dashboard and the Supervisor show about the judge. Ratios, shares and counts only: no $,
  no balance, no size. Never raises."""
  j = cfg.judge
  out: Dict[str, Any] = {"mode": j.mode, "backend": j.backend,
                         "control": j.control_backend if j.control_endpoint else None,
                         "status": status(), "build": _prompt_hash() or None}
  if j.mode == "off":
    return out
  # deployment names only (what the panel prints as "who is judging"); never the url or the key
  out["model"] = (target(cfg, "primary") or {}).get("model")
  out["controlModel"] = (target(cfg, "control") or {}).get("model")
  out["minSamples"] = MIN_SAMPLES
  try:
    probes = memory.signal_probes(limit=0)
    out["calls"] = call_scoreboard(probes, cost_pct=cost_pct)
    if j.control_endpoint:
      out["controlCalls"] = call_scoreboard(probes, cost_pct=cost_pct, source="control")
  except Exception as exc:
    logger.warning("JUDGE: call report unavailable (%s)", exc)
  try:
    out["triage"] = triage_report(memory.judge_triage(), cfg)
  except Exception as exc:
    logger.warning("JUDGE: triage report unavailable (%s)", exc)
  return out


def describe_report(report: Dict[str, Any]) -> Optional[str]:
  """One log line (hourly) with the judge's record."""
  if not isinstance(report, dict) or report.get("mode") == "off":
    return None
  calls = report.get("calls") or {}
  rk, lc = calls.get("ranking") or {}, calls.get("lunaConfidence") or {}
  bands = calls.get("bands") or {}
  tri = (report.get("triage") or {})
  pol = tri.get("policy") or {}
  day = tri.get("last24h") or {}

  def band(name: str) -> str:
    row = bands.get(name) or {}
    return f"{name} n={row.get('n', 0)} {row.get('netPct', 'na')}%" if row else f"{name} n=0"

  return (f"JUDGE ({report.get('mode')}): calls n={calls.get('n', 0)} verdict={calls.get('verdict')} "
          f"rho={rk.get('rho')} t={rk.get('t')} (Luna's confidence rho={lc.get('rho')} t={lc.get('t')}) "
          f"bands [{band('low')}, {band('mid')}, {band('high')}] agree={calls.get('agreeShare')} "
          f"shrink={'on' if calls.get('shrinkLowBand') else 'off'} | triage 24h asked={day.get('asked', 0)} "
          f"useful={day.get('usefulShare')} wouldSkip={day.get('wouldSkip', 0)} skipped={day.get('skipped', 0)} "
          f"auc={pol.get('auc')} t={pol.get('aucT')} armed={pol.get('armed')} threshold={pol.get('threshold')}")


def startup_line(cfg: Any) -> str:
  """What the judge will do, logged at every start (also when off)."""
  j = cfg.judge
  if j.mode == "off":
    return "JUDGE: off (JUDGE_MODE=off). No decision calls."
  tgt, ctrl = target(cfg, "primary"), target(cfg, "control")
  if tgt is None:
    return f"JUDGE: {j.mode} but not configured (no endpoint, key or model). Idle."
  jobs = [name for name, on in (("call judge", j.call_judge), ("run triage", j.triage)) if on]
  acts = ("acts once its own record proves it (shrink-only sizing, triage skips inside a "
          f"{j.triage_miss_budget:.0%} miss budget)" if j.mode == "live" else "records and scores only")
  return (f"JUDGE: {j.mode} on {tgt['backend']} model={tgt['model']} jobs={', '.join(jobs) or 'none'} "
          f"images={'on' if (j.chart_images and tgt['backend'] == 'openai') else 'off'} "
          f"control={(ctrl['backend'] + ' model=' + ctrl['model']) if ctrl else 'none'}. It {acts}.")


def build(cfg: Any) -> Optional[Judge]:
  """The process's Judge, or None when it is off or unconfigured. Never raises."""
  try:
    judge = Judge(cfg)
    return judge if judge.active else None
  except Exception as exc:
    _warn_once("build", "JUDGE: unavailable (%s)", exc)
    return None


def triage_run(judge: Optional[Judge], memory: Any, *, cfg: Any, eligible: bool, triggers: Any,
               market_state: Any, signal_edge: Any, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
  """Ask triage about the run that is about to start and record the answer. Returns the stored row (with
  ``id`` and ``decision``), or None when triage is off or the run is not eligible. Total.

  Runs in the agent's worker thread with its own event loop (``asyncio.run``), never on the poll loop."""
  if judge is None or not judge.active or not cfg.judge.triage or not eligible:
    return None
  now = float(now if now is not None else time.time())
  try:
    rows = memory.judge_triage()
    recent = [r for r in rows if _useful(r) is not None][-10:]
    last_call = None
    probes = [r for r in memory.signal_probes(limit=0) if isinstance(r, dict)]
    if probes:
      last_call = (now - max(float(r.get("ts") or 0) for r in probes)) / 60.0
    state = triage_state(triggers=triggers, market_state=market_state, signal_edge=signal_edge,
                         recent_useful=(sum(1 for r in recent if _useful(r)), len(recent)),
                         last_call_age_min=last_call, now=now)
    answer = asyncio.run(judge.ask_triage(state)) or {}
    policy = triage_policy(rows, cfg)
    decision, weight, would_skip = triage_decision(
      cfg, policy, answer.get("p"), live=judge.live, eligible=eligible,
      since_full_run_sec=since_full_run(now), rng=judge.rng,
    )
    row = {"ts": int(now), **{k: v for k, v in answer.items() if k in ("p", "spread", "model", "ms", "build", "c")},
           "decision": decision, "w": weight, "wouldSkip": would_skip, "live": judge.live,
           "threshold": policy.get("threshold")}
    row_id = memory.record_judge_triage(row)
    return {**row, "id": row_id}
  except Exception as exc:
    _warn_once("triage", "JUDGE: triage skipped this run (%s)", exc)
    return None
