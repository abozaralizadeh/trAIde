"""Agent tool definitions for trAIde — extracted from agent.py.

Every tool is a closure over per-run state: config, exchange clients, the MemoryStore, the live
TradingSnapshot, and a set of helper closures built in ``run_trading_agent``. ``build_tools(ctx)``
rebinds that context to locals so the tool bodies are byte-identical to their original form, then
returns them as a namespace. Sections below, in order: spot trading, market data & analysis, futures
trading, futures/account data & screening, transfers & account, planning/memory/curation, and news.

Import note: this module imports a few low-level helpers from ``agent`` and ``agent`` imports
``build_tools`` lazily (inside ``run_trading_agent``), so there is no import cycle at load time.
"""

from __future__ import annotations

import contextlib
import copy
import math
import threading
import time
import uuid
from decimal import Decimal, ROUND_HALF_UP
from types import SimpleNamespace
from typing import Any, Dict, List

import requests

from agents.tool import function_tool
from pydantic import BaseModel, ConfigDict
from .analytics import (
  INTERVAL_SECONDS,
  candle_quality_retry_after,
  candles_to_dataframe,
  compute_indicators,
  flow_reading_max_age_sec,
  summarize_interval,
  summarize_multi_timeframe,
  validate_candle_data,
)
from .kucoin import KucoinFuturesOrderRequest, KucoinOrderRequest
from .protection import should_block_chase
from .position_context import trade_context as _trade_context
from .regime import (
  allow_declared_setup,
  allow_mechanical_setup,
  verify_declared_setup,
  funding_carry_setup,
  funding_clock_from_rate,
  macro_event_entry_block,
  macro_event_window,
  allow_fade_extreme,
  fade_setup_available,
  allow_reversal_long,
  allow_reversal_short,
  allow_trend_aligned_short,
  add_on_guard_reason,
  block_alt_long_in_btc_downtrend,
  bracket_risk_scale,
  coherent_risk_fraction,
  combined_size_factor,
  concentration_scale,
  conviction_size_factor,
  risk_targeted_notional,
  effective_min_confidence,
  is_relative_strength_alt_long,
  oi_price_signal,
  net_reward_risk_ratio,
  noise_floored_stop,
  overextension_atr,
  scale_target_to_widened_stop,
  regime_size_factor,
  resolve_gate_deadlock,
  reward_risk_ratio,
  risk_capped_contracts,
  tf_conflict_opposes,
)
from .edge import (
  SETUP_FAMILIES,
  describe_stake_row,
  distance_bucket,
  family_explore_factor,
  family_size_factor,
  family_stake_status,
  open_families,
  passive_distance_atr,
)
from .buildinfo import sanitize_build
from .jev import build_context as jev_build_context
from .judge import (
  CHART_FRAMES as _JUDGE_CHART_FRAMES,
  call_horizon as judge_call_horizon,
  call_scoreboard as judge_call_scoreboard,
  live_size_factor as judge_live_size_factor,
)
from .memory import SCORED_GATES, sanitize_market_state
from .utils import SPOT_DUST_VALUE_USD, normalize_symbol as _normalize_symbol
from .agent import (
  NOT_TRADEABLE_HERE,
  logger,
  _aggregate_account_totals,
  _base_currency,
  _bot_can_trade,
  _build_compact_account_state,
  _resolve_allowed_spot_symbol,
  _screen_contracts,
  _to_float,
  _to_futures_symbol,
  _truncate_to_increment,
)


class _SpotSymbolCache:
  """The exchange's live, trading-enabled SPOT symbol set, cached ~1h across agent runs. Thread-safe.

  Execution in this bot is spot-anchored (see agent._bot_can_trade), so this one list decides what the
  screener may offer and what add_coin may accept — the same check in both places, so the discovery
  layer and the execution layer cannot drift apart. The /api/v2/symbols payload is ~0.7MB, hence the
  cache lives at module level rather than per run (an agent run builds its tools afresh). The cache is
  tied to the client object it was filled from, so a different client (another process, a test fake)
  never reads someone else's list. ``get`` returns None when the list is unavailable: every caller
  fails OPEN on None — a lookup outage must never blind the screener or block add_coin (the
  probe-starvation class of failure).
  """

  TTL_SEC = 3600
  # After a failed fetch, wait this long before asking again. The screener asks once per row, so without
  # it one outage would turn a single scan into a burst of failing calls and warnings.
  RETRY_SEC = 300

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self._client: Any = None
    self._ts = 0.0
    self._symbols: set[str] | None = None
    self._failed: tuple[Any, float] | None = None     # (client, when) of the last failed fetch

  def get(self, client: Any, *, now: float | None = None) -> set[str] | None:
    current = time.time() if now is None else float(now)
    with self._lock:
      if self._client is client and self._symbols is not None and current - self._ts < self.TTL_SEC:
        return self._symbols
      stale = self._symbols if self._client is client else None
      if self._failed is not None and self._failed[0] is client and current - self._failed[1] < self.RETRY_SEC:
        return stale
    fetch = getattr(client, "list_symbols", None)
    if not callable(fetch):
      return stale
    try:
      rows = fetch() or []
      symbols = {
        str(r.get("symbol") or "").strip().upper()
        for r in rows
        if isinstance(r, dict) and r.get("enableTrading") is True
      }
      symbols.discard("")
      if not symbols:
        raise ValueError("empty symbol list")
    except Exception as exc:
      logger.warning("SPOT SYMBOLS unavailable (%s) — screener tradeability and add_coin's spot check "
                     "fail open for the next %ds", exc, self.RETRY_SEC)
      with self._lock:
        self._failed = (client, current)
      return stale
    with self._lock:
      self._client, self._ts, self._symbols, self._failed = client, current, symbols, None
    return symbols

  def peek(self, client: Any) -> set[str] | None:
    """The cached list for ``client`` without ever fetching (stale is fine: listings change slowly), or None.
    For readers on the poll thread (the hedged-carry shadow), which must never wait on this 0.7MB call."""
    with self._lock:
      return self._symbols if self._client is client else None


_SPOT_SYMBOLS = _SpotSymbolCache()

# The intervals the judge draws charts from (src/judge.py CHART_FRAMES); bars are kept only when a judge runs.
JUDGE_CHART_INTERVALS = tuple(frame[0] for frame in _JUDGE_CHART_FRAMES)


def normalize_futures_side(side: str) -> str | None:
  value = str(side or "").strip().lower()
  return {"buy": "buy", "long": "buy", "sell": "sell", "short": "sell"}.get(value)


def round_price_to_tick(value: float, tick_size: float) -> float:
  tick = Decimal(str(tick_size))
  if tick <= 0:
    return float(value)
  steps = (Decimal(str(value)) / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
  return float(steps * tick)


def round_entry_contracts_down(contracts_raw: float, lot_size: int) -> int:
  """Round new exposure down so lot sizing cannot undo an adaptive/risk notional cap."""
  lot = max(1, int(lot_size or 1))
  try:
    raw = max(0.0, float(contracts_raw))
  except (TypeError, ValueError):
    return 0
  return int(math.floor(raw / lot) * lot)


def entry_contracts_at_least_one_lot(contracts_raw: float, lot_size: int) -> tuple[int, bool]:
  """Round an entry down to whole lots, but never below the one lot the exchange will accept.

  A size factor means "bet smaller", and on a ~$70 account the soft stack routinely asks for less than
  the smallest position the venue sells. Rounding to zero there turns caution into abstention: measured
  live over 2026-09-07→09, five of the eight entries that reached final sizing died on it — three PUMP
  ($2.83/$2.60/$2.58 against a $4.60 lot) and two XRP ($11.26/$11.38 against $14.54) — and every one of
  them, taken at one lot, would have risked only 26–52% of the hard per-trade budget. They were refused
  as too big while being a quarter to a half of what is allowed.

  So the soft stack stops at the exchange's floor and hands the survival question to the guards built
  for it: ``risk_capped_contracts`` returns 0 when one lot genuinely exceeds the risk budget, and the
  heat and concentration caps do the same for theirs. Those rejections are correct and still fire. The
  one this replaces was not — it tested an opinion-scaled budget, not a risk one.

  Returns the contract count and whether the floor had to be applied, so the caller can say so.
  """
  lot = max(1, int(lot_size or 1))
  contracts = round_entry_contracts_down(contracts_raw, lot)
  if contracts >= lot:
    return contracts, False
  return lot, True


def entry_cancel_guard_reason(
  order: Dict[str, Any],
  gate: Dict[str, Any],
  *,
  lease_minutes: float,
  now: float | None = None,
) -> str | None:
  """Block model churn of a valid atomic entry before its deterministic lease expires.

  A fresh completed-candle direction flip is objective invalidation and may release the lease.
  Manual/protective orders are outside this guard.
  """
  if not str(order.get("clientOid") or "").startswith("traide-entry-"):
    return None
  raw_created = order.get("createdAt") or order.get("orderTime") or order.get("created_at")
  try:
    created = float(raw_created)
    if created > 1e15:
      created /= 1e9
    elif created > 1e12:
      created /= 1e3
  except (TypeError, ValueError):
    return "Tagged entry age is unknown; preserve it until deterministic reconciliation"
  age_minutes = (float(now if now is not None else time.time()) - created) / 60.0
  if age_minutes >= max(0.0, float(lease_minutes)):
    return None
  side = str(order.get("side") or "").lower()
  opposing = "bearish" if side == "buy" else "bullish"
  one_hour = str(gate.get("intraday_bias_1h") or "neutral").lower()
  daily = str(gate.get("daily_bias") or "neutral").lower()
  if one_hour == opposing or daily == opposing:
    return None
  remaining = max(0.0, float(lease_minutes) - age_minutes)
  return (
    f"Atomic entry validity lease has {remaining:.1f}min remaining and no completed 1h/daily "
    "direction flip invalidates it"
  )


class MacroEventInput(BaseModel):
  """One scheduled macro release, as the Research Agent supplies it.

  Declared as an explicit model rather than ``Dict[str, Any]`` because the Agents SDK compiles tool
  parameters into a STRICT JSON schema, and a free-form dict emits ``additionalProperties``, which
  strict mode rejects — it raises at ``build_tools`` time and takes down every agent run, not just the
  tool. All three fields are required: strict schemas do not allow optional properties.
  """
  model_config = ConfigDict(extra="forbid")

  name: str
  ts: int
  impact: str


def lifecycle_for_close(action: str, position: Any) -> Dict[str, Any]:
  """Lifecycle fields to stamp on a model-logged close, or {} when the live book cannot vouch for it.

  The action names the side that was CLOSED; the position is whatever is open NOW. On a flip (close
  the long and open a short in the same run) those differ, and stamping the long's close with the new
  short's openTime/side made the row unmatchable to its own fill — no prices, an empty dashboard card
  and no exit probe (H-USDT, 2026-09-22 06:04). Only attach the lifecycle when the live side is the
  one the action closed; otherwise return {} and let the poll-loop reconciliation, which keys closes
  by the exchange's own lifecycle, own it. Actions that do not name a side keep the old behaviour.
  """
  if not isinstance(position, dict):
    return {}
  qty = _to_float(position.get("currentQty")) or 0.0
  live_side = "long" if qty > 0 else "short" if qty < 0 else None
  act = str(action or "").lower()
  closed_side = "long" if act.endswith("close_long") else ("short" if act.endswith("close_short") else None)
  if closed_side is not None and live_side != closed_side:
    return {}
  return {
    "position_id": position.get("id") or position.get("positionId"),
    "position_open_time": position.get("openTime") or position.get("openingTimestamp"),
    "position_side": live_side,
  }


def normalize_orderbook(ob: Any, depth: int, symbol: str) -> Dict[str, Any]:
  """Shape a raw level2 response into the tool's return value. Never raises.

  KuCoin answers ``code: 200000`` with a NULL ``data`` field for an unknown or delisted symbol, and
  the client returns ``payload["data"]`` straight through — so a "successful" call can hand back
  None. Reading ``.get()`` off that propagated out of ``fetch_orderbook`` as
  ``'NoneType' object has no attribute 'get'`` instead of returning something the model could reason
  about. Either side can also be absent or null on a genuinely thin book, which is data rather than a
  failure, so those trim to an empty list without an error.
  """
  if not isinstance(ob, dict):
    return {"symbol": symbol, "depth": depth,
            "error": "No orderbook returned (unknown or delisted symbol?)",
            "orderbook": {"bids": [], "asks": []}}
  book = dict(ob)
  book["bids"] = list(book.get("bids") or [])[:depth]
  book["asks"] = list(book.get("asks") or [])[:depth]
  return {"symbol": symbol, "depth": depth, "orderbook": book}


def entry_funding_stamp(gate: Any) -> Dict[str, Any]:
  """``entryContext['funding']``: the rate and the contract's own settlement clock at the call.

  Analysis and order placement are separate tool calls, so the clock read by analyze_market_context
  travels via the gate state. Stamped on EVERY futures entry (not only carry) so replays can tell
  which settlement a trade was open across, and so ``regime.carry_hold_deadline`` has the contract's
  real grid as a fallback when the live clock cannot be read. Values are None when unknown; epoch and
  interval are in SECONDS.
  """
  g = gate if isinstance(gate, dict) else {}

  def _num(value: Any) -> float | None:
    try:
      out = float(value)
    except (TypeError, ValueError):
      return None
    return out if math.isfinite(out) else None

  return {
    "rate": _num(g.get("funding_rate")),
    "intervalSec": _num(g.get("funding_interval_sec")),
    "nextSettlementTs": _num(g.get("funding_next_ts")),
  }


def live_entry_price_sourced(kucoin: Any, kucoin_futures: Any, symbol: str) -> tuple[float | None, str | None]:
  """The live price a new entry is judged against, and WHICH market it came from.

  New exposure is futures-only: size/deviation/brackets must use the same market that will fill.
  Spot/perp basis can be material around squeezes and listings, so spot is fallback only.

  The source travels with the price onto the signal probe (``priceSource``) because the probe's
  forward return must be settled from the same market as its base: a futures base settled on the spot
  ticker scores the basis as prediction (ONE-USDT, 2026-09-20: spot ~0.0050 vs mark ~0.0038 made a
  +25% "5-minute return" out of a +2.5% move). Returns ``(price, "futures_mark" | "spot")`` or
  ``(None, None)``.
  """
  if kucoin_futures:
    futures_symbol = _to_futures_symbol(symbol)
    if futures_symbol:
      try:
        mark = _to_float((kucoin_futures.get_mark_price(futures_symbol) or {}).get("value"))
        if mark > 0:
          return mark, "futures_mark"
      except Exception as exc:
        logger.warning("Futures mark refresh failed for %s entry; falling back to spot: %s", symbol, exc)
  try:
    price = float(kucoin.get_ticker(symbol).price)
    return (price, "spot") if price > 0 else (None, None)
  except Exception as exc:
    logger.warning("Live ticker refresh failed for %s entry: %s", symbol, exc)
    return None, None


def _fmt_pct(value: Any, spec: str) -> str:
  try:
    return format(float(value), spec)
  except (TypeError, ValueError):
    return "n/a"


def repeat_gap_seconds(family_weights: Dict[str, Dict[int, float]] | None, family: str | None) -> float:
  """How long a repeat of the same call (symbol, side, family) adds no new evidence: the family's
  SHORTEST scored horizon, in seconds (the de-overlap keeps one call per symbol per horizon window).
  0 when the family has no holding-time weights yet — then every call is recorded, as before."""
  try:
    weights = (family_weights or {}).get(str(family or "other").strip().lower() or "other") or {}
    horizons = [int(h) for h, w in weights.items() if w and float(w) > 0 and int(h) > 0]
    return float(min(horizons) * 60) if horizons else 0.0
  except Exception:
    return 0.0


def stand_aside_message(status: Dict[str, Any], open_fams: Dict[str, Any] | None = None,
                        repeat_gap_min: float | None = None) -> Dict[str, str]:
  """The refusal the model reads and the STAND ASIDE log line, built from ``edge.family_stake_status``.

  Truthful by construction: the 'NO EDGE … coin-flip minus fees' wording is used ONLY when the judging
  row's net is at or below zero. A positive net that is merely inside its own noise is told as exactly
  that, with its SE and t — on 2026-09-24 nine refusals at net +0.41..+0.54% (t≈0.7-0.9) told the model
  the calls 'don't clear their round-trip cost', and it repeated that in its own decline. The row that
  judged the bet is always named (a side too thin to judge on its own falls back to the pooled family).
  """
  st = status if isinstance(status, dict) else {}
  judged = str(st.get("judgedOn") or st.get("family") or "other")
  n = int(st.get("n") or 0)
  net = st.get("netPct")
  se = st.get("sePct")
  t = st.get("tStat")
  row_desc = describe_stake_row(st)
  if st.get("reason") == "no edge":
    reason = (
      f"Stand aside: '{judged}' playbook measures NO EDGE over {n} signals "
      f"(net_of_cost {_fmt_pct(net, '+.3f')}% — its direction calls don't clear their round-trip cost, "
      f"so this is a coin-flip minus fees). Evidence row: {row_desc}."
    )
  else:
    reason = (
      f"Stand aside: '{judged}' measured net {_fmt_pct(net, '+.3f')}% over {n} signals is inside its own "
      f"noise (SE {_fmt_pct(se, '.3f')}%, t={_fmt_pct(t, '.2f')}<1) — positive, but not yet "
      f"distinguishable from nothing, so the stake stays zero until net clears one SE. "
      f"Evidence row: {row_desc}."
    )

  def _fmt(rows: List[Dict[str, Any]]) -> str:
    out = []
    for r in rows or []:
      name = f"{r.get('family')} {r['side']} side only" if r.get("side") else str(r.get("family"))
      net_r = r.get("netOfCostPct")
      out.append(f"{name} (n={r.get('n')}, {net_r:+.3f}%)" if net_r is not None else f"{name} (n={r.get('n')})")
    return ", ".join(out)

  where: List[str] = []
  fams = open_fams if isinstance(open_fams, dict) else {}
  if fams.get("paying"):
    where.append(f"Currently paying: {_fmt(fams['paying'])}.")
  if fams.get("unproven"):
    where.append(f"Open but unproven (still gathering evidence): {_fmt(fams['unproven'])}.")
  if not where:
    where.append("No playbook currently measures an edge — standing down is a valid answer.")
  # The order path judges the SIDE, so when a side was refused the other side of the same playbook may
  # be listed above as open — "the same playbook will be refused" would then contradict that list.
  _fam = str(st.get("family") or "other")
  _side = st.get("side")
  _again = (f"Re-proposing this side of the playbook ({_fam} {_side}s) will be refused while its "
            f"measurement stands" if _side else "Re-proposing the same playbook will be refused while its "
            "measurement stands")
  # No "stand down until the regime turns" (2026-09-26): the only way the bot can SEE the regime turn
  # for a benched side is new calls on it, and that advice — plus the stake shown before proposing —
  # turned 21 genuine continuation-long setups into silent declines that recorded nothing.
  hint = (
    "This is bet-sizing on measured edge, not a directional veto — it re-opens automatically once "
    "net exceeds its own SE (t≥1), recomputed every run from your calls. This refused call WAS "
    "recorded as evidence, and further genuine calls on this side are how it can re-open. "
    + " ".join(where) +
    f" {_again}, but each genuine, honestly-labelled setup is still worth submitting once — the "
    "refusal is expected and costs nothing, while declining it records nothing (repeats on the same "
    "symbol inside the scoring window add nothing either). Otherwise take one of the above if the "
    "setup is genuinely there. Label honestly: declaring this same setup as a different playbook to get "
    "past the refusal does not change the trade, and it corrupts the scoreboard that sizes every future "
    "trade."
  )
  if repeat_gap_min:
    # 2026-09-26: the model re-submitted the same benched SOL long every run; say that a repeat adds
    # nothing, so it stops spending turns on it (the recorder already declined to store it).
    hint += (
      f" This exact call ({_fam} {_side or 'call'} on this symbol) was already recorded within the last "
      f"{repeat_gap_min:.0f} minutes, so this repeat added no new evidence and was not stored; "
      "resubmitting it before then adds nothing."
    )
  log = (
    f"{row_desc}: verdict={st.get('verdict')}, net_of_cost={_fmt_pct(net, '+.3f')}%, "
    f"SE={_fmt_pct(se, '.3f')}%, t={_fmt_pct(t, '.2f')}; zero stake ({st.get('reason')})"
  )
  return {"reason": reason, "hint": hint, "log": log}


def entry_gate_summary(base_min: Any, daily_bias: Any, daily_exhausted: Any, regime_cfg: Any) -> Dict[str, Any]:
  """What analyze_market_context tells the model about the confidence floor for THIS symbol.

  Honest display, not a new rule: ``minConfidence`` is exactly ``regime.effective_min_confidence`` on
  the same inputs the entry path uses. Never raises — on bad input it reports the base floor only.
  """
  try:
    base = float(base_min)
  except (TypeError, ValueError):
    base = None
  try:
    eff = float(effective_min_confidence(base, str(daily_bias or "neutral"), bool(daily_exhausted), regime_cfg))
  except Exception:
    eff = base
  raised = bool(eff is not None and base is not None and eff > base + 1e-12)
  return {
    "minConfidence": eff,
    "baseMinConfidence": base,
    "raisedByRegime": raised,
    "note": (
      "The confidence floor code enforces for an entry on this symbol now"
      + (" — raised above the base because this symbol's daily regime is hostile. " if raised else ". ")
      + "State the confidence you actually hold: every call's stated confidence is recorded per model "
        "and scored against what price did next, so inflating it to clear a floor corrupts the one "
        "measurement that can ever show whether your confidence means anything."
    ),
  }


def _bias_opposes(bias: Any, side: str) -> bool:
  b = str(bias or "").strip().lower()
  return (b == "bearish" and side == "buy") or (b == "bullish" and side == "sell")


def directional_gates_against(
  gate: Any,
  side: Any,
  *,
  correlation_blocks: bool = False,
  move_24h_extreme: bool = False,
  benched: bool = False,
) -> List[str]:
  """Every directional gate ``place_futures_limit_order`` would refuse a PLAIN call on ``side`` with, now.

  Plain = no hatch: no declared/mechanical/fade playbook and no confidence-dependent allowance (trend
  short, reversal, deadlock break, relative strength) — the gate's own condition, which is what the
  model reads and self-censors on. Same conditions, same order as the order path (anti_fomo,
  daily_opposing, h1_align, tf_conflict, correlation, move_24h, bench); tests pin the first element to
  the ``gate`` the order path actually returns. The symbol-level inputs (BTC correlation veto for an
  alt long, the 24h move cap, the bench) are passed in, computed by the same closures the order path
  calls. Recording only — nothing here gates anything. Unknown side -> []. Never raises.
  """
  try:
    s = normalize_futures_side(side) if side else None
  except Exception:
    s = None
  if s is None or not isinstance(gate, dict):
    return []
  out: List[str] = []
  daily_bias = gate.get("daily_bias", "neutral")
  daily_bias_raw = gate.get("daily_bias_raw", daily_bias)
  exhausted = bool(gate.get("daily_exhausted", False))
  if exhausted and daily_bias_raw in ("bullish", "bearish"):
    if (daily_bias_raw == "bullish" and s == "buy") or (daily_bias_raw == "bearish" and s == "sell"):
      out.append("anti_fomo")
  if daily_bias != "neutral" and not exhausted and _bias_opposes(daily_bias, s):
    out.append("daily_opposing")
  if _bias_opposes(gate.get("intraday_bias_1h", "neutral"), s):
    out.append("h1_align")
  if tf_conflict_opposes(gate.get("timeframe_conflict", False), gate.get("intraday_bias_15m", "neutral"), s):
    out.append("tf_conflict")
  if correlation_blocks and s == "buy":
    out.append("correlation")
  if move_24h_extreme:
    out.append("move_24h")
  if benched:
    out.append("bench")
  return out


def _fade_setup_with_gate(fade: Any, timeframe_conflict: Any, bias_15m: Any) -> Any:
  """``entryMap.fadeSetup`` plus whether the timeframe-conflict gate will refuse it (``tfConflictRefuses``).

  The fade hint used to be pinned only to the gate that ADMITS a fade (daily/1h hatches), so it advertised
  fades the tf_conflict gate — which has no fade route — then refused: TAO x2 and FIL fade longs on Sep 28
  went "FADE-EXTREME ALLOWED" straight into "TF CONFLICT BLOCK". Same predicate as the order path
  (``regime.tf_conflict_opposes``). Adds facts only; the fade's thresholds and signature are unchanged.
  """
  if not isinstance(fade, dict):
    return fade
  refuses = tf_conflict_opposes(timeframe_conflict, bias_15m, fade.get("side"))
  out = dict(fade)
  out["tfConflictRefuses"] = bool(refuses)
  if refuses:
    out["note"] = (
      f"{out.get('note', '')} BUT timeframe_conflict is true and the 15m ({bias_15m}) opposes this side, so the "
      "timeframe-conflict gate refuses this fade in code — that gate has no fade route. A submission now is a "
      "gate refusal, not fade evidence."
    ).strip()
  return out


# Order in which the futures limit entry turns a notional into contracts; each cap can only shrink.
SIZING_CONTRACT_STAGES = ("raw", "lotFloor", "riskCap", "heatCap", "concentrationCap")


def _sizing_breakdown_unsafe(
  *,
  equity_usd: Any,
  eff_risk_frac: Any,
  vol_scale: Any,
  soft: Any,
  quality: Any,
  quality_floor: Any,
  family_measured: Any,
  family_explore: Any,
  family_judged_on: Any,
  atr_scale: Any,
  risk_scale: Any,
  conc_scale: Any,
  contract_stages: Dict[str, Any],
  lot_floored: Any,
  planned_max_loss_usd: Any,
  gross_risk_usd: Any = None,
) -> Dict[str, Any]:
  def _num(name: str, value: Any) -> float:
    out = float(value)          # None / junk raises -> the caller records no breakdown
    if not math.isfinite(out):
      raise ValueError(f"{name} is not finite")
    return out

  equity = _num("equityUsd", equity_usd)
  if equity <= 0:
    raise ValueError("equityUsd must be positive")
  eff = _num("effRiskFrac", eff_risk_frac)
  atr = _num("atrScale", atr_scale)
  soft_vals = [_num("soft", f) for f in (soft or []) if f is not None]
  quality_val = _num("quality", quality)
  # The unfloored worst soft factor, so an audit can see when size_quality_floor lifted it.
  quality_raw = combined_size_factor(soft_vals, floor=0.0)
  stages = {name: round(_num(name, contract_stages[name]), 6) for name in SIZING_CONTRACT_STAGES}
  planned_loss = _num("plannedMaxLossUsd", planned_max_loss_usd)
  out: Dict[str, Any] = {
    # Equity is the snapshot the order was SIZED on, i.e. at placement — not at fill. A limit that
    # fills later is still attributed to the budget that sized it, which is what an audit needs.
    "equityUsd": round(equity, 4),
    "effRiskFrac": round(eff, 8),
    "volScale": round(_num("volScale", vol_scale), 4),
    "soft": [round(v, 4) for v in soft_vals],
    "qualityRaw": round(quality_raw, 4),
    "quality": round(quality_val, 4),
    "qualityFloor": round(_num("qualityFloor", quality_floor), 4),
    "qualityFloorClamped": bool(quality_val > quality_raw + 1e-9),
    # Both family legs, not only their minimum — the min is what sized the trade, but which leg bound
    # (measured shortfall vs explore) is the question every sizing post-mortem has had to reverse-engineer.
    "familyMeasured": round(_num("familyMeasured", family_measured), 4),
    "familyExplore": round(_num("familyExplore", family_explore), 4),
    "familyJudgedOn": (describe_stake_row(family_judged_on) if isinstance(family_judged_on, dict)
                       else str(family_judged_on or "")),
    "atrScale": round(atr, 4),
    "riskScale": round(_num("riskScale", risk_scale), 4),
    "concScale": round(_num("concScale", conc_scale), 4),
    # Contracts after each stage. `contracts` is overwritten in place by every cap, so without this a
    # lot rounded DOWN on a high-priced contract (ETH/BCH ~0.53x of target) is indistinguishable from
    # a heat or concentration cap.
    "contractsByStage": stages,
    "lotFloored": bool(lot_floored),
    # Unitless, so they compare across equity levels and sizing eras: the fraction of equity the size
    # factors aimed to risk, and the fraction the placed bracket actually risks (net of costs, as
    # plannedMaxLossUsd is).
    "riskFracTarget": round(eff * atr, 8),
    "riskFracActual": round(planned_loss / equity, 8),
  }
  if gross_risk_usd is not None:
    out["grossRiskFracActual"] = round(_num("grossRiskUsd", gross_risk_usd) / equity, 8)
  return out


def sizing_breakdown(**kwargs: Any) -> Dict[str, Any] | None:
  """``entryContext['sizing']``: how a futures entry was sized, from the values the code actually used.

  Every close carries the sizing OUTCOME (notionalUsd, plannedMaxLossUsd) but not its inputs, so a
  sizing audit had to back equity out of today's balance minus cumulative PnL and rebuild the factor
  stack from logs that rotate in ~2 days (verified 2026-09-25: only 109 SIZE FACTORS lines survive).
  This keeps them with the trade. Dollar fields live only in the local, git-ignored memory file —
  the dashboard publisher is whitelist-based and never serialises entryContext wholesale.

  ORDER-PATH TELEMETRY, so it is total by construction: any failure (a missing input, a NaN, a bug in
  here) logs a WARNING and returns None — it can never refuse, resize or delay the order. The probe
  starvation of 2026-09-04 (a NameError in entry-path telemetry froze every edge verdict for 2.6 days)
  is why this is a separate wrapper rather than a try inside the order path.
  """
  try:
    return _sizing_breakdown_unsafe(**kwargs)
  except Exception as exc:
    logger.warning("SIZING TELEMETRY LOST: entry sizing breakdown not recorded (%s) — the order is "
                   "unaffected, but this trade's sizing cannot be audited exactly", exc)
    return None


def probe_execution_stamp(
  side: Any,
  market_price: Any,
  entry_price: Any,
  stop_loss: Any,
  take_profit: Any,
  *,
  fee_rate: Any,
  slippage_rate: Any,
  atr_pct: Any,
  lease_min: Any,
) -> Dict[str, Any]:
  """Keyword arguments for ``memory.record_signal_probe`` describing the call's PLANNED execution.

  The 15m ATR (percent), the planned bracket, the order lease, and ``crossed_net_rr`` — the post-cost
  net RR the SAME bracket would have if crossed at the live price, priced exactly as the RR gate prices
  it (same fee and slippage). Recorded only, never acted on: it is what `edge.execution_map` needs to
  score every call at every resting depth, and to show, at zero stake, how calls the 1.5 floor would
  refuse at market actually move (``crossBand``). That evidence previously existed only as a rally-only
  replay (+17R over 40 sub-floor crosses, ~23 independent, 23 of them on one day).

  ORDER-PATH TELEMETRY, total by construction: any failure logs a WARNING and returns {} — the probe is
  still recorded without these fields and the order is untouched.
  """
  try:
    crossed = net_reward_risk_ratio(
      side, float(market_price), float(take_profit), float(stop_loss),
      fee_rate=float(fee_rate or 0.0), slippage_rate=float(slippage_rate or 0.0),
    )
    return {
      "atr15_pct": atr_pct,
      "planned_entry": entry_price,
      "planned_stop": stop_loss,
      "planned_tp": take_profit,
      "crossed_net_rr": crossed,
      "lease_min": lease_min,
    }
  except Exception as exc:
    logger.warning("EXECUTION STAMP LOST: probe recorded without its planned-execution fields (%s)", exc)
    return {}


def execution_bucket_note(
  execution_map: Any,
  side: Any,
  entry_price: Any,
  market_price: Any,
  atr_pct: Any,
  *,
  crossed_net_rr: Any = None,
  rr_floor: Any = None,
) -> str:
  """One or two sentences placing THIS limit in the bot's own execution map, for the placement response.

  e.g. "Execution map: this limit rests 1.31 ATR15 from price (1-2); your last 72 limits there filled 8%
  within the lease (6/72); fills there averaged -0.03R (n=14, SE 0.21)." plus, for a resting limit, what
  the bracket would net if crossed now. It reads the same table the model sees as edgeReport.executionMap
  — a mirror of its own record, never a rule. Total: any failure logs a WARNING and returns ''.
  """
  try:
    parts = []
    d = passive_distance_atr(side, entry_price, market_price, atr_pct)
    label = distance_bucket(d)
    if label is not None:
      row = ((execution_map or {}).get("byDistance") or {}).get(label) or {}
      where = ("crosses the live price (marketable)" if label == "marketable"
               else f"rests {d:.2f} ATR15 from price ({label})")
      text = f"Execution map: this limit {where}; "
      placed, filled = int(row.get("placed") or 0), int(row.get("filled") or 0)
      rate = row.get("fillRate")
      if placed and isinstance(rate, (int, float)):
        text += f"your last {placed} limits there filled {rate:.0%} within the lease ({filled}/{placed})"
      elif placed:
        text += f"your last {placed} limits there filled {filled}/{placed} (too few to call a rate)"
      else:
        text += "no recent limits of yours at this distance"
      fills = row.get("fills") or {}
      mean_r, se_r, n_f = fills.get("meanR"), fills.get("seR"), int(fills.get("n") or 0)
      if isinstance(mean_r, (int, float)):
        text += f"; fills there averaged {mean_r:+.2f}R (n={n_f}, SE {float(se_r or 0.0):.2f})"
      elif n_f:
        text += f"; fills there: n={n_f}, too few to average"
      parts.append(text + ".")
      rr = crossed_net_rr
      if label != "marketable" and isinstance(rr, (int, float)) and isinstance(rr_floor, (int, float)):
        parts.append(f"Crossed at the live price this bracket would net RR {float(rr):.2f} "
                     f"(floor {float(rr_floor):.2f}).")
    return " ".join(parts)
  except Exception as exc:
    logger.warning("EXECUTION MAP NOTE lost for this placement (%s) — the order is unaffected", exc)
    return ""


def build_tools(ctx: SimpleNamespace) -> SimpleNamespace:
  """Instantiate all agent tools bound to the given per-run context. Returns a namespace of tools."""
  cfg = ctx.cfg
  kucoin = ctx.kucoin
  kucoin_futures = ctx.kucoin_futures
  memory = ctx.memory
  snapshot = ctx.snapshot
  allowed_symbols = ctx.allowed_symbols
  balances_by_currency = ctx.balances_by_currency
  fees = ctx.fees
  _daily_gate_state = ctx._daily_gate_state
  _futures_margin_mode = ctx._futures_margin_mode
  _apply_cross_leverage = ctx._apply_cross_leverage
  _btc_daily_bias = ctx._btc_daily_bias
  # Cache-only, non-fetching view of the run's BTC daily bias (agent._btc_daily_bias_peek), for telemetry
  # that must never fill the cache the correlation veto and the RS size factor decide on. None = unknown.
  _btc_bias_peek = getattr(ctx, "_btc_daily_bias_peek", None) or (lambda: None)
  _edge_state = ctx._edge_state
  _fee_adjusted_breakeven = ctx._fee_adjusted_breakeven
  _get_contract_spec = ctx._get_contract_spec
  _repair_allowed_symbol = ctx._repair_allowed_symbol
  _spot_position_info = ctx._spot_position_info
  _spot_position_size = ctx._spot_position_size
  _stop_distance_ok = ctx._stop_distance_ok
  safety_state = getattr(ctx, "safety_state", None)
  entry_token = getattr(ctx, "entry_token", None)
  # Zero-arg callable returning the poll loop's hourly market-state block (main._MarketStateClock.current)
  # or None. Cache only — reading it never makes a network call, so stamping it on the order path is free.
  _market_state_source = getattr(ctx, "market_state", None)
  # Which build is making this run's calls ({'code': commit, 'prompt': hash of the exact trading prompt}),
  # filled by agent.run_trading_agent once the prompt is final — before any tool can run. Report-only.
  _build_stamp_source = getattr(ctx, "build_stamp", None)

  def _build_now() -> Dict[str, Any] | None:
    """This run's build stamp (a copy), or None. Total: recording must never touch a trade."""
    try:
      return dict(_build_stamp_source) if isinstance(_build_stamp_source, dict) and _build_stamp_source else None
    except Exception:
      return None

  def _market_state_now() -> Dict[str, Any] | None:
    """The current market-state block, sanitized, or None. Total: recording must never touch a trade."""
    if not callable(_market_state_source):
      return None
    try:
      return sanitize_market_state(_market_state_source())
    except Exception as exc:
      logger.warning("MARKET STATE: unreadable for this stamp (%s) — row recorded without it", exc)
      return None

  def _tradeable_by_bot(symbol: str) -> bool | None:
    """Can this bot's execution layer add and trade ``symbol``? None = spot list unavailable (fail open).

    The ONE reachability check shared by add_coin and scan_futures_market (agent._bot_can_trade over the
    cached live spot list), so the screener can never offer what add_coin would refuse.
    """
    return _bot_can_trade(symbol, _SPOT_SYMBOLS.get(kucoin))

  def _authority_error() -> str | None:
    if safety_state is None:
      return None
    state = safety_state.check(
      entry_token,
      max_age_sec=max(180.0, float(cfg.trading.poll_interval_sec) * 3.0),
    )
    return None if state.get("allowed") else str(state.get("reason") or "Order authority unavailable")

  def _exchange_write_lock():
    return safety_state.order_lock if safety_state is not None else contextlib.nullcontext()

  # Mutable per-agent-run view of regular futures orders.  The snapshot is otherwise frozen for
  # the whole LLM run, which previously let repeated tool calls place many identical GTC entries
  # before the next poll could see them.  Successful place/cancel calls update this map immediately.
  _runtime_futures_pending: Dict[str, Dict[str, Any]] = {}
  for _o in snapshot.futures_pending_orders or []:
    if not isinstance(_o, dict):
      continue
    _oid = str(_o.get("id") or _o.get("orderId") or _o.get("clientOid") or "")
    if _oid:
      _runtime_futures_pending[_oid] = dict(_o)

  # The latest full analyze_market_context result per symbol this run, for code consumers that must see
  # exactly what the model saw (the Jev dual run decides on these). Read-only copies go out. (A test may seed it
  # through ctx.analysis_cache; a run never passes one.)
  _analysis_cache: Dict[str, Dict[str, Any]] = (
    ctx.analysis_cache if isinstance(getattr(ctx, "analysis_cache", None), dict) else {}
  )

  # The Judge (src/judge.py), built once in main.py: a blind second opinion on each of the LLM's direction
  # calls. None in tests and with JUDGE_MODE=off. Its answer is recorded on the call's probe; only
  # JUDGE_MODE=live can act on it, and only by shrinking a call its own record proves it should.
  _judge = getattr(ctx, "judge", None)
  # Closed candles [open, high, low, close] per symbol and interval from this run's analyses, kept only for the
  # judge's chart images (the model's analysis output is unchanged).
  _chart_bars: Dict[str, Dict[str, list]] = {}
  _judge_board: Dict[str, Any] = {}

  def _judge_cost() -> float:
    edge = _edge_state() or {}
    return float((edge.get("signal_edge") or {}).get("cost_pct") or 0.0) or 2 * float(fees.get("futures_taker", 0.0006))

  def _judge_factor(stamp: Dict[str, Any] | None) -> float:
    """The judge's size factor for this call (1.0 unless its low band is proven to lose). Scored once per run.
    Total: a failure is 1.0."""
    if _judge is None or not stamp:
      return 1.0
    try:
      if "v" not in _judge_board:
        _judge_board["v"] = judge_call_scoreboard(memory.signal_probes(limit=0), cost_pct=_judge_cost())
      return judge_live_size_factor(stamp, _judge_board["v"], explore_factor=cfg.edge.explore_unproven_family_factor)
    except Exception as exc:
      logger.warning("JUDGE: size factor unavailable (%s), using 1.0", exc)
      return 1.0

  async def _judge_stamp(spot_symbol: str, side_lower: str, family: str | None, repeat_gap: float,
                         bench: bool) -> Dict[str, Any] | None:
    """The judge's blind read of this call, or None. Total: a failure costs the stamp, never the order."""
    if _judge is None or not getattr(_judge, "active", False):
      return None
    try:
      if memory.probe_would_repeat(spot_symbol, side_lower, family, repeat_gap):
        return None              # the probe will not be stored, so the answer would have nowhere to go
      entry = _analysis_cache.get(spot_symbol) or {}
      analysis = entry.get("result") if isinstance(entry, dict) else None
      if not isinstance(analysis, dict):
        return None
      stamp = await _judge.judge_call(
        symbol=spot_symbol, side=side_lower, cost_pct=_judge_cost(),
        horizon_min=judge_call_horizon(family, (_edge_state() or {}).get("family_horizon_weights")),
        analysis=analysis, context=jev_build_context(memory, spot_symbol, market_state=_market_state_now()),
        bars=_chart_bars.get(spot_symbol), bench=bench,
      )
      if stamp:
        stamp["factor"] = _judge_factor(stamp)
      return stamp
    except Exception as exc:
      logger.warning("JUDGE: no second opinion on %s %s (%s)", spot_symbol, side_lower, exc)
      return None

  def _order_flag(value: Any) -> bool:
    return value is True or str(value or "").strip().lower() in {"1", "true", "yes"}

  def _pending_entry_for(futures_symbol: str) -> Dict[str, Any] | None:
    for order in _runtime_futures_pending.values():
      if str(order.get("symbol") or "").upper() != futures_symbol.upper():
        continue
      if _order_flag(order.get("reduceOnly")) or _order_flag(order.get("closeOrder")):
        continue
      return order
    return None

  def _gate_for(symbol: str) -> Dict[str, Any]:
    return _daily_gate_state.get(symbol, {})

  def _normalize_futures_side(side: str) -> str | None:
    return normalize_futures_side(side)

  def _declared_setup_error(setup_family: Any, side: str, gate: Dict[str, Any]) -> str | None:
    """Reason a declared playbook's mechanism is absent, or None. See regime.verify_declared_setup."""
    try:
      return verify_declared_setup(
        setup_family, side=side,
        funding_setup=(gate or {}).get("funding_setup"),
        macro_window=macro_event_window(
          memory.macro_events(), time.time(),
          before_min=cfg.regime.macro_event_before_min,
          after_min=cfg.regime.macro_event_after_min,
        ),
      )
    except Exception:  # a verification failure must never block an otherwise valid entry
      logger.debug("declared-setup verification skipped", exc_info=True)
      return None

  def _entry_context_error(symbol: str, confidence: float | None) -> str | None:
    authority_error = _authority_error()
    if authority_error:
      return authority_error
    with memory._lock:
      current_limits = (memory._read().get("limits") or {}).get("total", {})
    if float(current_limits.get("drawdownPct") or 0.0) >= cfg.circuit_breaker.max_daily_drawdown_pct:
      return "Live daily-drawdown circuit breaker is active"
    if memory.consecutive_losses() >= cfg.circuit_breaker.max_consecutive_losses:
      closes = memory.realized_closes(limit=1)
      last_close_ts = int(closes[-1].get("ts") or 0) if closes else 0
      if last_close_ts and time.time() - last_close_ts < cfg.circuit_breaker.cooldown_minutes * 60:
        return "Live consecutive-loss circuit breaker cooldown is active"
    # Scheduled high-impact release imminent: refuse to open NEW exposure. A risk control, not a
    # direction call — open positions and their brackets are untouched, and the window is silent
    # afterwards so the model is free to trade the resolution as setup_family='macro_event'.
    macro_block = macro_event_entry_block(
      macro_event_window(
        memory.macro_events(),
        time.time(),
        before_min=cfg.regime.macro_event_before_min,
        after_min=cfg.regime.macro_event_after_min,
      ),
      enabled=cfg.regime.macro_events_enabled,
    )
    if macro_block:
      return macro_block
    if confidence is None:
      return "Entry confidence is required"
    gate = _gate_for(symbol)
    if not gate:
      return "Fresh analyze_market_context result is required before entry"
    analyzed_at = float(gate.get("analyzed_at") or 0.0)
    if analyzed_at <= 0 or time.time() - analyzed_at > 900:
      return "Market analysis is stale (>15 minutes); refresh analyze_market_context before entry"
    if not gate.get("data_quality_ok", False):
      return "Required daily/intraday market data is incomplete or invalid"
    return None

  def _refresh_live_futures_truth() -> Dict[str, Any]:
    """Refresh complete exchange truth used for entry sizing and return a comparable fingerprint."""
    if not kucoin_futures:
      return {"error": "Futures client unavailable"}
    failures: list[str] = []
    overview: Dict[str, Any] = {}
    positions: list = []
    stops: list = []
    pending: list = []
    try:
      overview = kucoin_futures.get_account_overview() or {}
    except Exception as exc:
      failures.append(f"overview: {exc}")
    try:
      positions = kucoin_futures.list_positions() or []
    except Exception as exc:
      failures.append(f"positions: {exc}")
    try:
      stops = kucoin_futures.list_stop_orders(status="active") or []
    except Exception as exc:
      failures.append(f"stops: {exc}")
    try:
      pending = kucoin_futures.list_orders(status="active") or []
    except Exception as exc:
      failures.append(f"pending orders: {exc}")
    if failures:
      return {"error": "Incomplete live entry snapshot (" + "; ".join(failures) + ")"}

    old_futures_equity = _to_float((snapshot.futures_account or {}).get("accountEquity"))
    if old_futures_equity <= 0:
      old_futures_equity = _to_float((snapshot.futures_account or {}).get("marginBalance"))
    new_futures_equity = _to_float(overview.get("accountEquity"))
    if new_futures_equity <= 0:
      new_futures_equity = _to_float(overview.get("marginBalance"))
    if new_futures_equity <= 0:
      return {"error": "Live futures equity is unavailable or non-positive"}
    adjusted_total = max(0.0, float(snapshot.total_usdt) - max(0.0, old_futures_equity) + new_futures_equity)
    if snapshot.total_usdt > 0:
      snapshot.total_usdt = min(float(snapshot.total_usdt), adjusted_total)
    else:
      snapshot.total_usdt = adjusted_total
    snapshot.futures_account = overview
    snapshot.futures_positions = positions
    snapshot.futures_stop_orders = stops
    snapshot.futures_pending_orders = pending
    _runtime_futures_pending.clear()
    for order in pending:
      if not isinstance(order, dict):
        continue
      oid = str(order.get("id") or order.get("orderId") or order.get("clientOid") or "")
      if oid:
        _runtime_futures_pending[oid] = dict(order)

    def _rows_fingerprint(rows: list, keys: tuple[str, ...]) -> tuple:
      normalized = []
      for row in rows:
        if isinstance(row, dict):
          normalized.append(tuple(str(row.get(key) or "") for key in keys))
      return tuple(sorted(normalized))

    return {
      "overview": overview,
      "positions": positions,
      "stops": stops,
      "pending": pending,
      "futuresEquity": new_futures_equity,
      "fingerprint": (
        _rows_fingerprint(positions, ("symbol", "currentQty", "avgEntryPrice", "openingTimestamp")),
        _rows_fingerprint(stops, ("id", "symbol", "side", "stop", "stopPrice", "reduceOnly", "closeOrder")),
        _rows_fingerprint(pending, ("id", "symbol", "side", "price", "size", "reduceOnly")),
      ),
    }

  def _round_price_to_tick(value: float, tick_size: float) -> float:
    return round_price_to_tick(value, tick_size)

  def _live_entry_price(symbol: str) -> float | None:
    return live_entry_price_sourced(kucoin, kucoin_futures, symbol)[0]

  _flow_cache: Dict[str, Dict[str, Any]] = {}

  def _taker_flow_reading(symbol: str) -> Dict[str, Any] | None:
    """The most recent taker-tape reading for a symbol, as stamped onto a direction call.

    Read from the scheduler state the poll loop just wrote (see main._next_flow_observation) rather
    than fetching here: the tape is sampled once per poll for every watched symbol, and a fetch
    inside the order path would both slow it and, worse, measure a *different* instant than the one
    the model reasoned about. `ageSec` is carried so a stale reading can be discounted later instead
    of silently passing as current. Cached per tool-build because every direction call in a poll
    shares the same snapshot.

    An aged-out reading is dropped rather than returned with a large `ageSec`. The collector already
    prunes, but state loaded from disk after downtime has not been through a prune, and a reading
    stamped onto a direction call is indistinguishable afterwards from a fresh one — it would quietly
    poison the very experiment it exists to feed. Absent beats wrong.

    **Total by construction — this is telemetry sitting in the entry path.** A measurement must never
    be able to refuse a trade or suppress a probe, so every failure degrades to "no reading". Learned
    the hard way: a bare NameError here (2026-09-04 → 09-07) both raised out of the atomic futures
    entry and, at the probe call site, was swallowed as a failed probe — freezing the edge scoreboard
    at its last verdict so every family stayed permanently stood-aside. Guard the whole body, not
    just the state read.
    """
    try:
      if "observations" not in _flow_cache:
        _flow_cache["observations"] = memory.get_agent_scheduler().get("flowObservations") or {}
      observation = _flow_cache["observations"].get(_normalize_symbol(symbol))
      if not isinstance(observation, dict) or observation.get("buyShare") is None:
        return None
      reading = dict(observation)
      updated = _to_float(reading.pop("updated", 0))
      age_sec = max(0.0, time.time() - updated) if updated > 0 else None
      if age_sec is None or age_sec > flow_reading_max_age_sec(cfg.trading.poll_interval_sec):
        return None
      reading["ageSec"] = int(age_sec)
      return reading
    except Exception as exc:
      logger.debug("taker-flow reading unavailable for %s: %s", symbol, exc)
      return None

  def _add_on_state(
    futures_symbol: str,
    side: str,
    proposed_stop: float,
    multiplier: float,
    live_price: float,
  ) -> Dict[str, Any]:
    """Return existing lifecycle risk/exposure or a hard rejection for unsafe pyramiding."""
    try:
      position = kucoin_futures.get_position(futures_symbol)
    except Exception as exc:
      return {"error": f"Unable to verify live position before entry: {exc}"}
    if not isinstance(position, dict):
      return {"error": "Unable to verify live position before entry"}
    qty = _to_float(position.get("currentQty")) or 0.0
    if not qty:
      return {"existingRiskUsd": 0.0, "existingNotionalUsd": 0.0, "position": None}
    avg_entry = _to_float(position.get("avgEntryPrice")) or 0.0
    try:
      active_stops = kucoin_futures.list_stop_orders(status="active", symbol=futures_symbol) or []
    except Exception as exc:
      return {"error": f"Unable to verify live stop before add-on: {exc}"}
    loss_dir = "down" if qty > 0 else "up"
    exit_side = "sell" if qty > 0 else "buy"
    stop_prices = []
    for order in active_stops:
      if str(order.get("stop") or "").lower() != loss_dir:
        continue
      if str(order.get("side") or "").lower() != exit_side:
        continue
      if not (_order_flag(order.get("reduceOnly")) or _order_flag(order.get("closeOrder"))):
        continue
      price = _to_float(order.get("stopPrice"))
      if price and price > 0:
        stop_prices.append(price)
    protective_stop = (max(stop_prices) if qty > 0 else min(stop_prices)) if stop_prices else None
    fee_buffer = float(cfg.profit_protection.breakeven_fee_pct or 0.0)
    guard_reason = add_on_guard_reason(
      current_qty=qty,
      new_side=side,
      avg_entry=avg_entry,
      protective_stop=protective_stop,
      proposed_stop=proposed_stop,
      fee_buffer_fraction=fee_buffer,
    )
    if guard_reason:
      return {"error": guard_reason}
    risk_distance = max(0.0, avg_entry - proposed_stop) if qty > 0 else max(0.0, proposed_stop - avg_entry)
    return {
      "existingRiskUsd": abs(qty) * multiplier * risk_distance,
      "existingNotionalUsd": abs(qty) * multiplier * live_price,
      "position": position,
      "protectiveStop": protective_stop,
    }

  def _relative_strength_exception(symbol: str, side: str, confidence) -> bool:
    gate = _gate_for(symbol)
    return is_relative_strength_alt_long(
      symbol=symbol,
      side=side,
      btc_daily_bias=_btc_daily_bias(),
      local_daily_bias=gate.get("daily_bias_raw", gate.get("daily_bias", "neutral")),
      bias_4h=gate.get("intraday_bias_4h", "neutral"),
      bias_1h=gate.get("intraday_bias_1h", "neutral"),
      bias_15m=gate.get("intraday_bias_15m", "neutral"),
      strength=gate.get("strength", "weak"),
      daily_exhausted=bool(gate.get("daily_exhausted", False)),
      confidence=confidence,
      cfg=cfg.regime,
    )

  def _alt_long_is_blocked(symbol: str, side: str, confidence) -> bool:
    gate = _gate_for(symbol)
    return block_alt_long_in_btc_downtrend(
      symbol=symbol,
      side=side,
      btc_daily_bias=_btc_daily_bias(),
      local_daily_bias=gate.get("daily_bias_raw", gate.get("daily_bias", "neutral")),
      bias_4h=gate.get("intraday_bias_4h", "neutral"),
      bias_1h=gate.get("intraday_bias_1h", "neutral"),
      bias_15m=gate.get("intraday_bias_15m", "neutral"),
      strength=gate.get("strength", "weak"),
      daily_exhausted=bool(gate.get("daily_exhausted", False)),
      confidence=confidence,
      cfg=cfg.regime,
    )

  def _extreme_24h_move(symbol: str) -> float | None:
    value = _gate_for(symbol).get("price_change_24h_pct")
    try:
      move = float(value)
    except (TypeError, ValueError):
      return None
    cap = float(cfg.trading.max_24h_volatility_pct or 0.0)
    return move if cap > 0 and abs(move) > cap else None

  # ── Gate scoreboard telemetry (2026-09-25). Recording only: nothing below can refuse, alter or delay
  # a trading decision, and every failure is a WARNING, never an exception (an entry-path NameError once
  # froze every edge verdict for 2.6 days). Kept out of the trading prompt entirely — see edge.gate_scoreboard.

  def _gates_against_now(symbol: str) -> Dict[str, List[str]]:
    """``{'long': [...], 'short': [...]}``: every directional gate a PLAIN call on each side would hit now,
    through the same closures the order path calls (bench, 24h cap, BTC correlation veto)."""
    gate = _gate_for(symbol)
    try:
      benched = float((_edge_state().get("bench") or {}).get(symbol, 0) or 0) > time.time()
    except Exception as exc:
      logger.warning("GATE STATE: bench unreadable for %s (%s) — recorded as not benched", symbol, exc)
      benched = False
    move = _extreme_24h_move(symbol) is not None
    out: Dict[str, List[str]] = {}
    for side, order_side in (("long", "buy"), ("short", "sell")):
      corr = False
      if order_side == "buy":
        try:
          # PEEK, never `_btc_daily_bias()`: that call caches its first answer for the whole run (and
          # before BTC is analysed it is a raw forming-bar fetch), so calling it from here decided which
          # bias the LIVE correlation veto and RS size factor would use later in the run (2026-09-25
          # review). Unknown this run -> recorded as not blocked by correlation.
          _btc_now = _btc_bias_peek()
          if _btc_now is not None:
            corr = bool(block_alt_long_in_btc_downtrend(
              symbol=symbol,
              side=order_side,
              btc_daily_bias=_btc_now,
              local_daily_bias=gate.get("daily_bias_raw", gate.get("daily_bias", "neutral")),
              bias_4h=gate.get("intraday_bias_4h", "neutral"),
              bias_1h=gate.get("intraday_bias_1h", "neutral"),
              bias_15m=gate.get("intraday_bias_15m", "neutral"),
              strength=gate.get("strength", "weak"),
              daily_exhausted=bool(gate.get("daily_exhausted", False)),
              confidence=None,   # no RS hatch: a plain call
              cfg=cfg.regime,
            ))
        except Exception as exc:
          logger.warning("GATE STATE: correlation veto unreadable for %s (%s)", symbol, exc)
      out[side] = directional_gates_against(
        gate, order_side, correlation_blocks=corr, move_24h_extreme=move, benched=benched,
      )
    return out

  def _record_gate_state(symbol: str, result: Dict[str, Any]) -> None:
    """One gate-state probe per side for this analysis: what the gates would do to a call on each side,
    whether or not the model proposes anything — the self-censored footprint the hard refusals miss.
    Base = this analysis's futures mark (the market that settles it). Deduped per symbol/side in memory."""
    try:
      gate = _gate_for(symbol)
      if not gate or not gate.get("data_quality_ok", False):
        return      # the entry path refuses every call on bad data; its biases are not a gate state
      if not _to_futures_symbol(symbol):
        return      # no perp, no futures entry path — nothing a gate could refuse
      mark = _to_float(((result or {}).get("futures") or {}).get("markPrice"))
      if not mark or mark <= 0:
        logger.warning("GATE STATE PROBE skipped: no futures mark for %s this analysis", symbol)
        return
      memory.record_gate_state_probes(
        symbol, mark, _gates_against_now(symbol), price_source="futures_mark",
        regime=gate, market_state=_market_state_now(),
      )
    except Exception as exc:
      logger.warning("GATE STATE PROBE LOST: %s not recorded (%s)", symbol, exc)

  # ── Dual run (src/jev.py): who is calling the order path ────────────────────────────────────────────
  # The LLM agent's tools never pass a trader (None == the LLM, exactly as before). The Jev pass calls the
  # SAME order body with {"name": "jev", "model": <jev model id>, "sizeScale": <=1}: every gate, the risk
  # budget and the bracket apply unchanged; only the stamps, the evidence it is judged on (its own record,
  # ``signal_edge_jev``) and an optional extra shrink differ.
  def _trader_name(trader: Dict[str, Any] | None) -> str:
    name = str((trader or {}).get("name") or "llm").strip().lower()
    return name if name in ("llm", "jev") else "llm"

  def _edge_key(base: str, trader: Dict[str, Any] | None) -> str:
    """The edge-state key a trader is judged on: ``base`` for the LLM, ``base_<name>`` for another trader."""
    name = _trader_name(trader)
    return base if name == "llm" else f"{base}_{name}"

  def _trader_model(trader: Dict[str, Any] | None) -> str:
    if _trader_name(trader) == "llm":
      return cfg.azure.deployment
    return str((trader or {}).get("model") or _trader_name(trader))[:80]

  def _build_for(trader: Dict[str, Any] | None) -> Dict[str, Any] | None:
    """The build stamp for a call: this run's (code + the LLM's prompt hash) for the LLM, or the stamp a
    dual-run trader brings (code + ITS question-set hash, src/jev.py ``jev_build``). Report-only, total."""
    if _trader_name(trader) == "llm":
      return _build_now()
    try:
      return sanitize_build((trader or {}).get("build"))
    except Exception:
      return None

  def _trader_size_scale(trader: Dict[str, Any] | None) -> float:
    try:
      val = float((trader or {}).get("sizeScale", 1.0))
    except (TypeError, ValueError):
      return 1.0
    return min(1.0, val) if math.isfinite(val) and val > 0 else 1.0

  def _owner_of_futures_symbol(futures_symbol: str | None) -> str | None:
    """Which trader owns the resting entry or live position on this contract ('llm' / 'jev'), None if flat.

    Resting entries first (the runtime map this run keeps current), then the live position (snapshot). An
    order or position with no recorded trader — manual, or placed before the dual run — belongs to the
    LLM, the pre-dual-run default. Never raises (None on any failure: ownership never blocks by accident)."""
    try:
      fsym = str(futures_symbol or "").upper()
      if not fsym:
        return None
      pending = _pending_entry_for(fsym)
      if pending:
        return memory.trader_for_order(pending.get("id") or pending.get("orderId"), pending.get("clientOid")) or "llm"
      for pos in snapshot.futures_positions or []:
        if not isinstance(pos, dict) or str(pos.get("symbol") or "").upper() != fsym:
          continue
        qty = _to_float(pos.get("currentQty")) or 0.0
        if not qty:
          continue
        return memory.trader_for_position(
          _normalize_symbol(fsym), pos.get("openingTimestamp") or pos.get("openTime"),
          "long" if qty > 0 else "short",
        ) or "llm"
    except Exception as exc:
      logger.debug("ownership lookup failed for %s: %s", futures_symbol, exc)
    return None

  def _not_yours(symbol: Any, caller: Dict[str, Any] | None = None) -> Dict[str, Any] | None:
    """Refusal when ``caller`` would touch a position/entry another dual-run trader owns, else None.

    Structural, not directional: two traders cannot share one one-way position lifecycle, and each
    trader's record must hold only its own calls. The owner's exits stay code-managed (bracket + trail)."""
    spot = _resolve_allowed_spot_symbol(str(symbol or ""), allowed_symbols) or _normalize_symbol(str(symbol or ""))
    owner = _owner_of_futures_symbol(_to_futures_symbol(spot) if spot else None)
    me = _trader_name(caller)
    if owner and owner != me:
      return {
        "rejected": True, "gate": "trader_conflict", "owner": owner,
        "reason": (f"{spot} is held by the {owner} trader of the dual run (a resting entry or an open position). "
                   f"Its exits are managed by code (bracket + trailing protection); another trader may not open, "
                   f"add to, close or re-bracket it."),
        "hint": "Leave it alone and trade a different symbol.",
      }
    return None

  def _cancel_not_yours(order_id: Any, symbol: Any = None) -> Dict[str, Any] | None:
    """The LLM may not cancel an order that belongs to another dual-run trader (its entry, or a bracket leg
    on the position it owns). None when allowed or when ownership cannot be told."""
    owner = memory.trader_for_order(order_id, order_id)
    if owner and owner != "llm":
      return {
        "rejected": True, "gate": "trader_conflict", "owner": owner, "orderId": order_id,
        "reason": f"Order {order_id} belongs to the {owner} trader of the dual run; its lifecycle is code-managed.",
        "hint": "Leave it alone and trade a different symbol.",
      }
    sym = symbol
    if not sym:
      for order in (list(_runtime_futures_pending.values()) + list(snapshot.futures_pending_orders or [])
                    + list(getattr(snapshot, "futures_stop_orders", None) or [])):
        if isinstance(order, dict) and str(order_id) in {str(order.get(k) or "") for k in ("id", "orderId", "clientOid")}:
          sym = order.get("symbol")
          break
    return _not_yours(sym) if sym else None

  def _record_gate_refusal(result: Any, symbol: Any, side: Any, setup_family: Any, confidence: Any,
                           trader: Dict[str, Any] | None = None) -> None:
    """Record a HARD refusal by a scored gate as a gate probe (memory.record_gate_probe).

    Reads the refusal, never changes it. Base = the live price now (futures mark, spot only as a labelled
    fallback — the same helper the signal probe uses), so the refused call is scored exactly like an
    admitted one. Only ``SCORED_GATES`` record; a structural refusal says nothing about the call.
    """
    try:
      if not (isinstance(result, dict) and result.get("rejected") is True):
        return
      gate = result.get("gate")
      if gate not in SCORED_GATES:
        return
      spot_symbol = _resolve_allowed_spot_symbol(symbol, allowed_symbols)
      side_lower = _normalize_futures_side(side)
      if not spot_symbol or side_lower is None:
        return
      price, source = live_entry_price_sourced(kucoin, kucoin_futures, spot_symbol)
      if price is None:
        logger.warning("GATE PROBE LOST: %s %s refusal by %s — no live price", spot_symbol, side_lower, gate)
        return
      memory.record_gate_probe(
        spot_symbol, side_lower, price, gate,
        setup_family=setup_family, price_source=source, model=_trader_model(trader),
        confidence=confidence, regime=_gate_for(spot_symbol), market_state=_market_state_now(),
        build=_build_for(trader), trader=_trader_name(trader),
      )
    except Exception as exc:
      logger.warning("GATE PROBE LOST: %s %s refusal not recorded (%s)", symbol, side, exc)

  def _quarantine_symbol(symbol: str, reason: str) -> None:
    """Remove a persistently unsafe candidate from the next run's active universe."""
    normalized = _normalize_symbol(symbol)
    existing = next(
      (item for item in memory.get_quarantined_coins() if item.get("symbol") == normalized),
      None,
    )
    if existing:
      logger.debug(
        "AUTO-QUARANTINE unchanged for %s (%.1fh remaining)",
        normalized, float(existing.get("remainingHours") or 0.0),
      )
      return
    if _authority_error():
      logger.warning("AUTO-QUARANTINE skipped for %s because this run no longer has mutation authority", symbol)
      return
    futures_symbol = _to_futures_symbol(symbol)
    has_live_exposure = any(
      str(position.get("symbol") or "") == futures_symbol
      and abs(_to_float(position.get("currentQty"))) > 0
      for position in (snapshot.futures_positions or [])
      if isinstance(position, dict)
    ) or any(
      str(order.get("symbol") or "") == futures_symbol
      for order in (snapshot.futures_pending_orders or [])
      if isinstance(order, dict)
    )
    if has_live_exposure:
      logger.warning("AUTO-QUARANTINE deferred for %s until its live position/orders are flat — %s", symbol, reason)
      return
    try:
      memory.remove_coin(
        symbol,
        reason=f"Automatic risk quarantine: {reason}",
        exit_plan="No new entries. Reconsider only after fresh analysis shows normal, valid volatility data.",
      )
      logger.warning("AUTO-QUARANTINE: removed %s from active universe — %s", symbol, reason)
    except Exception as exc:
      logger.warning("Unable to quarantine %s: %s", symbol, exc)

  def _risk_capped_contracts(
    contracts: int,
    lot: int,
    multiplier: float,
    entry: float,
    stop_loss: float,
    existing_risk_usd: float = 0.0,
  ) -> int:
    """Final post-rounding risk cap; returns 0 when even one lot exceeds the budget."""
    return risk_capped_contracts(
      contracts, lot, multiplier, entry, stop_loss,
      snapshot.total_usdt, _effective_risk_fraction(),
      existing_risk_usd=existing_risk_usd,
    )


  def _concentration_capped_contracts(
    contracts: int,
    lot: int,
    multiplier: float,
    price: float,
    existing_notional_usd: float,
  ) -> int:
    cap_fraction = float(cfg.trading.max_position_equity_pct or 0.0)
    equity = float(snapshot.total_usdt or 0.0)
    if cap_fraction <= 0 or equity <= 0:
      return contracts
    remaining = max(0.0, equity * cap_fraction - max(0.0, float(existing_notional_usd)))
    per_contract = float(multiplier) * float(price)
    if per_contract <= 0:
      return 0
    max_contracts = int(math.floor((remaining / per_contract) / lot) * lot)
    return min(contracts, max_contracts)

  def _existing_futures_risk_usd() -> float:
    """Stop-defined open risk plus a conservative reservation for each pending entry."""
    per_trade_budget = float(snapshot.total_usdt) * _effective_risk_fraction()
    total = 0.0
    for pos in snapshot.futures_positions or []:
      try:
        qty = float(pos.get("currentQty") or 0.0)
        entry = float(pos.get("avgEntryPrice") or 0.0)
      except (TypeError, ValueError):
        continue
      if not qty or entry <= 0:
        continue
      fsym = str(pos.get("symbol") or "")
      loss_dir = "down" if qty > 0 else "up"
      stops = []
      for order in snapshot.futures_stop_orders or []:
        if str(order.get("symbol") or "") != fsym or str(order.get("stop") or "").lower() != loss_dir:
          continue
        try:
          stops.append(float(order.get("stopPrice")))
        except (TypeError, ValueError):
          pass
      if not stops:
        total += per_trade_budget
        continue
      stop_price = min(stops) if qty > 0 else max(stops)
      contract = _get_contract_spec(fsym) or {}
      multiplier = _to_float(contract.get("multiplier"))
      if multiplier <= 0:
        total += per_trade_budget
        continue
      risk_distance = max(0.0, entry - stop_price) if qty > 0 else max(0.0, stop_price - entry)
      total += abs(qty) * multiplier * risk_distance
    # A resting entry can fill before the next poll.  Its bracket is not consistently returned by
    # KuCoin's active-order list, so reserve one configured risk unit rather than pretending it is 0.
    total += sum(
      per_trade_budget
      for order in _runtime_futures_pending.values()
      if not _order_flag(order.get("reduceOnly")) and not _order_flag(order.get("closeOrder"))
    )
    return total

  def _heat_capped_contracts(contracts: int, lot: int, multiplier: float, entry: float, stop_loss: float) -> int:
    heat_pct = float(cfg.circuit_breaker.max_portfolio_heat_pct or 0.0)
    if heat_pct <= 0 or snapshot.total_usdt <= 0:
      return contracts
    heat_budget = float(snapshot.total_usdt) * heat_pct / 100.0
    remaining = max(0.0, heat_budget - _existing_futures_risk_usd())
    risk_per_contract = float(multiplier) * abs(float(entry) - float(stop_loss))
    if risk_per_contract <= 0:
      return contracts
    max_contracts = int(math.floor((remaining / risk_per_contract) / lot) * lot)
    return min(contracts, max_contracts)

  def _expectancy_entry_factor(symbol: str, side: str) -> float:
    """Use the weakest relevant learned bucket once; never increase configured risk."""
    state = _edge_state()
    direction = "long" if str(side).lower() == "buy" else "short"
    direction_factor = float((state.get("direction_size_factor") or {}).get(direction, 1.0))
    symbol_factor = float((state.get("symbol_size_factor") or {}).get(symbol, 1.0))
    return min(1.0, max(0.0, min(direction_factor, symbol_factor)))

  def _slippage_rate() -> float:
    """Per-side slippage: the bot's own measured fill deviation, or the configured prior."""
    try:
      return float(_edge_state().get("slippage_pct", cfg.trading.estimated_slippage_pct))
    except Exception:
      return float(cfg.trading.estimated_slippage_pct)

  def _effective_risk_fraction() -> float:
    """Risk-per-trade fraction that is coherent with the daily-drawdown circuit breaker."""
    out = coherent_risk_fraction(
      cfg.trading.risk_per_trade_pct,
      cfg.circuit_breaker.max_daily_drawdown_pct,
      cfg.circuit_breaker.max_consecutive_losses,
    )
    return float(out.get("value") or 0.0)

  def _risk_targeted_notional(
    spot_symbol: str, entry: float, stop_loss: Any, soft_factor: float, requested: float, *, context: str,
  ) -> float:
    """Size the entry TO its risk budget instead of merely capping a guessed notional.

    ``bracket_risk_scale`` only shrinks, so the actual bet was whatever notional the model named —
    which on the live account produced an 18.9x spread in real dollar risk, uncorrelated with
    conviction or outcome (winners were the small bets, losers the large ones: the last 9 trades were
    +0.50R but -$0.12). Conviction still moves size, but through ``soft_factor`` — the regime /
    confidence / expectancy multipliers — rather than through an arbitrary number, so "size is the
    conviction lever" still holds while the *unit* of risk becomes constant. Falls back to the
    requested notional whenever a target cannot be computed. Never raises above the risk budget.
    """
    if not cfg.trading.risk_targeted_sizing:
      return requested
    fraction = _effective_risk_fraction()
    if fraction <= 0:
      return requested
    target = risk_targeted_notional(
      entry=entry, stop_loss=stop_loss, equity_usd=snapshot.total_usdt,
      risk_fraction=fraction * max(0.0, float(soft_factor)),
    )
    if target is None or target <= 0:
      return requested
    if requested > 0 and abs(target - requested) / requested > 0.05:
      logger.info(
        "RISK-TARGETED SIZE: %s %s notional %.2f → %.2f (risk %.2f%% x quality %.2f of %.2f equity)",
        context, spot_symbol, requested, target, fraction * 100, soft_factor, snapshot.total_usdt,
      )
    return target

  def _floor_stop_to_noise(
    spot_symbol: str, side: str, entry: float, stop_loss: float, *, context: str,
  ) -> tuple[float, Dict[str, Any]]:
    """Widen a stop that sits inside the instrument's 15m noise band (see regime.noise_floored_stop).

    Uses the 15m ATR already captured by the daily-gate analysis, so no extra market call. Returns
    the (possibly unchanged) stop plus the decision info for the entry context. Never raises.
    """
    try:
      mult = float(_edge_state().get("stop_atr_floor_mult", cfg.trading.stop_atr_floor_mult))
    except Exception:
      mult = float(cfg.trading.stop_atr_floor_mult)
    if mult <= 0:
      return stop_loss, {"applied": False, "reason": "stop floor disabled"}
    atr_abs = _gate_for(spot_symbol).get("intraday_atr_abs")
    new_stop, info = noise_floored_stop(
      side, entry, stop_loss, atr_abs, mult, max_widen_mult=cfg.trading.stop_atr_floor_max_widen,
    )
    if info.get("applied"):
      logger.info(
        "STOP NOISE FLOOR: %s %s %s — stop %.8g → %.8g (%.2f→%.2f x ATR15m); size shrinks to hold "
        "risk constant", context, side, spot_symbol, float(stop_loss), float(new_stop),
        info.get("plannedAtrMult", 0.0), mult,
      )
    return new_stop, info

  def _floor_bracket_to_noise(
    spot_symbol: str, side: str, entry: float, stop_loss: Any, take_profit: Any, *, context: str,
  ) -> tuple[float, Any, Dict[str, Any]]:
    """Apply the noise floor to the WHOLE bracket, so widening risk doesn't destroy reward:risk.

    Widening only the risk leg mechanically lowers RR and the admission gate then rejects the trade —
    measured live on 2026-08-02, the median gross RR of rejected setups fell 1.79→1.23 and the order
    rate dropped 72%. Scaling the target by the same factor keeps the model's intended R-multiple, so
    the floor is RR-neutral and expresses itself purely as smaller size (see
    regime.scale_target_to_widened_stop).
    """
    new_stop, info = _floor_stop_to_noise(spot_symbol, side, entry, stop_loss, context=context)
    new_tp = take_profit
    if info.get("applied") and cfg.trading.stop_floor_scales_target:
      new_tp = scale_target_to_widened_stop(side, entry, take_profit, info.get("widenFactor"))
      if new_tp != take_profit:
        info["scaledTakeProfit"] = new_tp
        logger.info(
          "STOP NOISE FLOOR: %s %s %s — target %.8g → %.8g (x%.2f) to preserve the planned R-multiple",
          context, side, spot_symbol, float(take_profit), float(new_tp), float(info.get("widenFactor") or 1.0),
        )
    return new_stop, new_tp, info


  # ── Spot trading — market/limit orders, stops & position protection ─────────────────────────────
  @function_tool
  async def place_market_order(
    symbol: str,
    side: str,
    funds: float,
    confidence: float | None = None,
    rationale: str | None = None,
    stop_price: float | None = None,
    take_profit_price: float | None = None,
    risk_pct: float | None = None,
    atr_multiple: float | None = None,
    target_rr: float | None = None,
    auto_protect: bool = True,
  ) -> Dict[str, Any]:
    """Close a spot position with a market sell. New spot market buys are disabled."""
    symbol = _normalize_symbol(symbol)
    if symbol not in allowed_symbols:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols)}
    side_lower = str(side or "").lower()
    if side_lower not in {"buy", "sell"}:
      return {"error": "Invalid side", "allowed": ["buy", "sell"]}
    side = side_lower
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if side_lower == "buy":
      return {
        "rejected": True,
        "reason": "New spot entries are disabled because KuCoin cannot atomically attach both exits to a resting spot entry",
        "hint": "Use a bracketed futures limit setup or stand aside; market chasing and temporarily naked spot entries are not allowed.",
      }

    # Circuit breaker: block new entries when trading is restricted
    if (side or "").lower() == "buy" and snapshot.trading_restricted:
      return {"rejected": True, "reason": f"Trading restricted (close-only mode): {snapshot.restriction_reason}", "hint": "Only sell/close operations are allowed during circuit breaker activation."}

    # Post-loss cooldown: prevent revenge trading on same symbol
    if (side or "").lower() == "buy" and cfg.trading.post_loss_cooldown_minutes > 0:
      last_loss_ts = memory.last_loss_time(symbol)
      if last_loss_ts:
        elapsed_min = (int(time.time()) - last_loss_ts) / 60
        if elapsed_min < cfg.trading.post_loss_cooldown_minutes:
          remaining = int(cfg.trading.post_loss_cooldown_minutes - elapsed_min)
          return {"rejected": True, "reason": f"Post-loss cooldown active for {symbol} ({remaining}min remaining)", "hint": "Prevents revenge trading after a stop-loss. Try a different symbol or wait for cooldown to expire."}

    # No-chase after a win: don't re-buy a symbol at a worse price right after taking profit.
    if (side or "").lower() == "buy" and cfg.profit_protection.no_chase_enabled:
      win = memory.recent_win_close(symbol, cfg.profit_protection.post_win_cooldown_minutes)
      ref_ticker = snapshot.tickers.get(symbol)
      ref_px = float(ref_ticker.price) if ref_ticker else 0.0
      if win and win.get("exitPrice") and ref_px > 0 and should_block_chase(
        close_type=win.get("closeType") or "",
        exit_price=float(win["exitPrice"]),
        new_side=side,
        new_price=ref_px,
        buffer_pct=cfg.profit_protection.no_chase_buffer_pct,
      ):
        return {"rejected": True, "reason": f"No-chase: just took profit on {symbol} near {float(win['exitPrice']):.6g}; not re-buying at a worse price ({ref_px:.6g})", "hint": "You recently closed this in profit. Re-enter only on a genuine pullback (better than your exit) or after the post-win cooldown expires."}

    # Post-trade cooldown: minimum interval between trades on same symbol
    if (side or "").lower() == "buy" and cfg.trading.min_trade_interval_minutes > 0:
      last_trade_ts = memory.last_trade_time(symbol)
      if last_trade_ts:
        elapsed_min = (int(time.time()) - last_trade_ts) / 60
        if elapsed_min < cfg.trading.min_trade_interval_minutes:
          remaining = int(cfg.trading.min_trade_interval_minutes - elapsed_min)
          return {"rejected": True, "reason": f"Trade interval cooldown for {symbol} ({remaining}min remaining)", "hint": f"Minimum {cfg.trading.min_trade_interval_minutes:.0f}min between trades on same symbol to prevent overtrading."}

    # Daily gate enforcement: block spot buys opposing the 1D trend (unless exhausted)
    if (side or "").lower() == "buy" and symbol in _daily_gate_state:
      gate = _daily_gate_state[symbol]
      daily_bias = gate.get("daily_bias", "neutral")
      daily_bias_raw = gate.get("daily_bias_raw", daily_bias)
      daily_exhausted = gate.get("daily_exhausted", False)
      if daily_exhausted and daily_bias_raw == "bullish":
        logger.warning("ANTI-FOMO BLOCK: spot buy %s rejected — daily bullish exhausted (RSI extreme)", symbol)
        return {"rejected": True, "reason": "Daily exhaustion: bullish trend overextended — no continuation entry", "hint": "Daily RSI is at an extreme high. Wait for the pullback or trade counter-trend with a clear reversal signal."}
      if daily_bias == "bearish" and not daily_exhausted:
        logger.warning("DAILY GATE BLOCK: spot buy %s rejected — 1D trend is bearish", symbol)
        return {"rejected": True, "reason": f"Daily gate: 1D trend is bearish — spot buy blocked", "daily_bias": daily_bias, "hint": "The 1D timeframe is bearish. Spot buys are blocked until the daily trend turns neutral or bullish."}
      # 1h alignment: block longs when 1h is bearish (catches buying bounces in confirmed corrections)
      intraday_bias_1h = gate.get("intraday_bias_1h", "neutral")
      if intraday_bias_1h == "bearish":
        logger.warning("1H ALIGN BLOCK: spot buy %s rejected — 1h bias is bearish", symbol)
        return {"rejected": True, "reason": "1h trend is bearish — long entry blocked", "hint": "1h timeframe is in a downtrend. The daily uptrend is in correction, not a healthy pullback. Wait for 1h to turn neutral/bullish or pick a different symbol."}
      # Timeframe-conflict gate: catches 15m vs higher-TF disagreement not already blocked by 1h alignment
      tf_conflict = gate.get("timeframe_conflict", False)
      intraday_bias_15m = gate.get("intraday_bias_15m", "neutral")
      if tf_conflict and intraday_bias_15m == "bearish":
        logger.warning("TF CONFLICT BLOCK: spot buy %s rejected — daily/intraday split, 15m bearish opposes buy", symbol)
        return {"rejected": True, "reason": "Timeframe conflict: 15m bearish opposes proposed buy", "hint": "Wait for 15m to align with the higher-TF bias, or pick a different symbol."}

    # Volatility filter: soft-scale position below 1.5× threshold; hard-block above
    _atr_scale_m = 1.0
    if (side or "").lower() == "buy" and symbol in _daily_gate_state:
      gate = _daily_gate_state[symbol]
      daily_atr_pct = gate.get("daily_atr_pct")
      if daily_atr_pct is not None and daily_atr_pct > cfg.trading.max_atr_pct_for_entry:
        hard_limit = cfg.trading.max_atr_pct_for_entry * 1.5
        if daily_atr_pct > hard_limit:
          logger.warning("VOLATILITY BLOCK: spot buy %s rejected — ATR=%.2f%% exceeds hard limit %.2f%%", symbol, daily_atr_pct, hard_limit)
          return {"rejected": True, "reason": f"Extreme volatility: ATR={daily_atr_pct:.2f}% > {hard_limit:.1f}% hard limit", "hint": "Wait for volatility to settle before entering."}
        _atr_scale_m = max(0.30, (cfg.trading.max_atr_pct_for_entry / daily_atr_pct) ** 2)
        logger.info("VOLATILITY SOFT GATE: spot buy %s ATR=%.2f%% — scaling position to %.0f%%", symbol, daily_atr_pct, _atr_scale_m * 100)
    if _relative_strength_exception(symbol, side, confidence):
      _atr_scale_m = max(0.30, _atr_scale_m * cfg.regime.relative_strength_size_factor)

    # Confidence enforcement: reject buys below minimum confidence
    if (side or "").lower() == "buy" and confidence is not None and confidence < cfg.trading.min_confidence:
      return {"rejected": True, "reason": f"Confidence {confidence:.2f} below minimum {cfg.trading.min_confidence}", "hint": "Only enter trades with sufficient conviction. Analyze another coin or wait for a better setup."}

    # Correlation gate: block alt spot BUYS while BTC's daily regime is bearish (high-beta blowup guard).
    if _alt_long_is_blocked(symbol, side, confidence):
      logger.warning("CORRELATION GATE BLOCK: spot buy %s rejected — BTC daily regime is bearish", symbol)
      return {"rejected": True, "reason": f"Correlation gate: BTC daily regime is bearish — spot buy on alt {symbol} blocked", "hint": "Alts are high-beta to BTC; do NOT buy an altcoin while BTC's daily trend is down. Wait for BTC's daily to turn or trade a major."}

    try:
      funds_val = float(funds or 0)
    except (TypeError, ValueError):
      funds_val = 0.0
    funds_val = funds_val * _atr_scale_m
    if funds_val <= 0 or not symbol:
      return {"error": "Invalid funds or symbol"}
    fee_rate = fees.get("spot_taker", 0.001)
    slippage_rate = _slippage_rate()
    funds_with_fee = funds_val * (1 + fee_rate + slippage_rate)
    if funds_val > snapshot.max_position_usd:
      return {"rejected": True, "reason": "Exceeds maxPositionUsd"}
    trades_today = memory.trades_today(symbol)
    if trades_today >= cfg.trading.max_trades_per_symbol_per_day:
      return {
        "rejected": True,
        "reason": "Daily trade cap reached",
        "tradesToday": trades_today,
        "limit": cfg.trading.max_trades_per_symbol_per_day,
      }
    if cfg.trading.sentiment_filter_enabled:
      latest_sent = memory.latest_sentiment(symbol)
      day_key = int(time.time() // 86400)
      if not latest_sent or latest_sent.get("day") != day_key:
        return {"rejected": True, "reason": "Sentiment missing for today", "minScore": cfg.trading.sentiment_min_score}
      if latest_sent.get("score", 0) < cfg.trading.sentiment_min_score:
        return {
          "rejected": True,
          "reason": "Sentiment below threshold",
          "score": latest_sent.get("score"),
          "minScore": cfg.trading.sentiment_min_score,
        }
    # Refresh balances to reduce stale balance failures.
    fresh_balances = kucoin.get_trade_accounts()
    fresh_by_currency: Dict[str, float] = {}
    for bal in fresh_balances:
      fresh_by_currency[bal.currency] = fresh_by_currency.get(bal.currency, 0.0) + float(bal.available or 0)

    spot_usdt = fresh_by_currency.get("USDT", 0.0)
    futures_available = 0.0
    if cfg.kucoin_futures.enabled and kucoin_futures:
      try:
        overview = kucoin_futures.get_account_overview()
        futures_available = float(overview.get("availableBalance") or 0.0)
      except Exception as exc:
        logger.warning("Futures overview unavailable: %s", exc)

    try:
      mark_price = float(snapshot.tickers[symbol].price)
    except Exception:
      mark_price = 0.0

    transfer_used: dict[str, Any] | None = None
    if side != "sell":
      total_available = spot_usdt + futures_available
      reserve_total = total_available * 0.10
      max_spend = max(0.0, total_available - reserve_total)
      if funds_with_fee > max_spend:
        return {
          "rejected": True,
          "reason": "Exceeds spendable USDT after 10% reserve (incl fee)",
          "maxSpend": max_spend,
          "spotAvailable": spot_usdt,
          "futuresAvailable": futures_available,
          "feeRate": fee_rate,
          "hint": f"Retry with funds <= {max_spend:.2f}, or use futures with leverage instead, or sell a spot position to free capital.",
        }

      # If spot alone is insufficient but futures/financial has free balance, auto-transfer the shortfall.
      spot_reserve = spot_usdt * 0.10
      spot_spendable = max(0.0, spot_usdt - spot_reserve)
      
      if funds_with_fee > spot_spendable and not snapshot.paper_trading:
        need = funds_with_fee - spot_spendable
        
        # Try pulling from Financial (Earn) account first
        financial_available = 0.0
        if snapshot.financial_accounts:
          financial_totals = _aggregate_account_totals(snapshot.financial_accounts)
          financial_available = financial_totals.get("USDT", {}).get("available", 0.0)
        
        if financial_available > 0:
          financial_reserve = financial_available * 0.10
          financial_spendable = max(0.0, financial_available - financial_reserve)
          transfer_amt = min(need, financial_spendable)
          if transfer_amt > 0:
            try:
              transfer_used = kucoin.transfer_funds(
                currency="USDT",
                amount=transfer_amt,
                from_account="financial",
                to_account="trade",
              )
              spot_usdt += transfer_amt
              spot_spendable = max(0.0, spot_usdt - spot_usdt * 0.10)
              need = max(0, funds_with_fee - spot_spendable)
            except Exception as exc:
              logger.warning("Financial->spot transfer failed: %s", exc)

        # If still need more, try pulling from Futures account
        if need > 0 and futures_available > 0 and kucoin_futures:
          futures_reserve = futures_available * 0.10
          futures_spendable = max(0.0, futures_available - futures_reserve)
          transfer_amt = min(need, futures_spendable)
          if transfer_amt > 0:
            try:
              transfer_used = kucoin.transfer_funds(
                currency="USDT",
                amount=transfer_amt,
                from_account="contract",
                to_account="trade",
              )
              spot_usdt += transfer_amt
              spot_spendable = max(0.0, spot_usdt - spot_usdt * 0.10)
            except Exception as exc:
              logger.warning("Futures->spot transfer failed: %s", exc)

      # Re-check actual balance after transfers instead of trusting optimistic addition.
      if transfer_used:
        post_balances = kucoin.get_trade_accounts()
        spot_usdt = sum(float(b.available or 0) for b in post_balances if b.currency == "USDT")
        spot_spendable = max(0.0, spot_usdt - spot_usdt * 0.10)
        if funds_with_fee > spot_spendable:
          return {
            "rejected": True,
            "reason": "Insufficient balance after transfer (post-transfer verification)",
            "spotAvailable": spot_usdt,
            "fundsNeeded": funds_with_fee,
            "transferAttempt": transfer_used,
          }
    else:
      # No spend limits/transfers are needed for sells; they're bounded by position size below.
      max_spend = float("inf")

    price = mark_price
    size_est = funds_val / price if price else 0.0

    # Fetch symbol info for size/price increments so orders conform to exchange rules.
    try:
      sym_info = kucoin.get_symbol_info(symbol)
    except Exception as exc:
      logger.warning("Failed to fetch symbol info for %s: %s", symbol, exc)
      sym_info = {}
    base_increment = sym_info.get("baseIncrement", "0.00000001")

    planned_stop = None
    planned_tp = None
    rr_actual = None
    if (side or "").lower() == "buy":
      size_est = funds_val / price if price else None
      stop_val = None
      tp_val = None
      try:
        stop_val = float(stop_price) if stop_price is not None else None
      except Exception:
        stop_val = None
      try:
        tp_val = float(take_profit_price) if take_profit_price is not None else None
      except Exception:
        tp_val = None
      atr_mult = 2.0 if atr_multiple is None else float(atr_multiple)
      target_rr_val = 2.0 if target_rr is None else float(target_rr)
      if stop_val is None or tp_val is None:
        plan = await plan_spot_position(
          symbol=symbol,
          risk_pct=risk_pct,
          atr_multiple=atr_mult,
          target_rr=target_rr_val,
          entry_price=price if price else None,
        )
        if plan.get("error"):
          return {"rejected": True, "reason": "Plan failed", "plan": plan}
        stop_val = stop_val or plan.get("stopPrice")
        tp_val = tp_val or plan.get("targetPrice")
        size_est = size_est or plan.get("size")
      if not stop_val or not tp_val:
        return {"rejected": True, "reason": "Stop/TP required for buy", "stop": stop_val, "tp": tp_val}
      ok, reason = _stop_distance_ok(symbol, "sell", float(stop_val), price, fee_rate)
      if not ok:
        return {"rejected": True, "reason": reason, "minStopPct": max(0.003, 3 * fee_rate)}
      if tp_val <= price:
        return {"rejected": True, "reason": "Take-profit must be above entry"}
      rr_actual = (tp_val - price) / (price - float(stop_val)) if price > float(stop_val) else None
      if rr_actual is not None and rr_actual < 1.0:
        return {"rejected": True, "reason": "RR below minimum", "rr": rr_actual, "minRr": 1.0}
      planned_stop = float(stop_val)
      planned_tp = float(tp_val)
      size_est = float(size_est or 0.0)
      # PnL = (Exit - Entry) - Fees - Slippage
      expected_tp_pnl = (planned_tp * (1 - fee_rate - slippage_rate) - price * (1 + fee_rate + slippage_rate)) * size_est
      entry_cost_est = price * size_est * (1 + fee_rate + slippage_rate)
      expected_roi = expected_tp_pnl / entry_cost_est if entry_cost_est > 0 else 0.0
      min_profit_usd = cfg.trading.min_net_profit_usd
      min_roi = cfg.trading.min_profit_roi_pct
      if expected_tp_pnl < min_profit_usd and expected_roi < min_roi:
        min_tp_for_profit = price * (1 + fee_rate + slippage_rate) + min_profit_usd / size_est if size_est > 0 else None
        return {
          "rejected": True,
          "reason": f"Take-profit too close; requires at least ${min_profit_usd:.2f} net profit or {min_roi*100:.2f}% ROI (after slippage)",
          "expectedTpPnl": expected_tp_pnl,
          "expectedRoi": expected_roi,
          "minProfitUsd": min_profit_usd,
          "minRoiPct": min_roi,
          "size": size_est,
          "price": price,
          "tp": planned_tp,
          "feeRate": fee_rate,
          "slippageRate": slippage_rate,
          "hint": f"Set TP farther from entry (try >= {min_tp_for_profit:.2f} for buy) or increase position size to make the edge worthwhile. Alternatively, try futures with leverage to amplify the same move.",
        }

    # Adjust funds down so fee fits in spend cap.
    if funds_with_fee > max_spend and funds_val > 0:
      scale = max_spend / funds_with_fee
      funds_val = max(0.0, funds_val * scale)
      funds_with_fee = funds_val * (1 + fee_rate + slippage_rate)
      size_est = funds_val / price if price else 0.0

    order_req = KucoinOrderRequest(
      symbol=symbol,
      side="buy" if side == "buy" else "sell",  # enforce allowed values
      type="market",
      size=None,
      funds=f"{funds_val:.2f}" if side == "buy" else None,
      clientOid=str(uuid.uuid4()),
    )

    expected_pnl = None
    if side == "sell":
      roi_pct = None
      pos_info = _spot_position_info(symbol)
      if not pos_info:
        # Fallback: check live balance for externally-held coins
        fallback_size = _spot_position_size(symbol)
        if fallback_size > 0:
          pos_info = {"net": fallback_size, "avg_entry": None}
      net_size = pos_info["net"] if pos_info else 0.0
      if net_size <= 0:
        return {"rejected": True, "reason": "No spot position available to sell"}

      # Cancel active sell-side stop orders to release held balance before selling.
      if not snapshot.paper_trading:
        try:
          active_stops = kucoin.list_stop_orders(status="active", symbol=symbol) or []
          for order in active_stops:
            if not isinstance(order, dict):
              continue
            order_side = str(order.get("side") or "").lower()
            if order_side and order_side != "sell":
              continue
            oid = str(order.get("id") or order.get("orderId") or "").strip()
            coid = str(order.get("clientOid") or "").strip() or None
            if oid or coid:
              try:
                kucoin.cancel_stop_order(order_id=oid or None, client_oid=coid)
              except Exception as cancel_exc:
                logger.warning("Failed to cancel stop %s for %s: %s", oid or coid, symbol, cancel_exc)
        except Exception as exc:
          logger.warning("Failed to list stop orders for %s pre-sell: %s", symbol, exc)

        # Re-fetch balances after cancelling stops so freed holds are reflected.
        fresh_balances = kucoin.get_trade_accounts()
        fresh_by_currency = {}
        for bal in fresh_balances:
          fresh_by_currency[bal.currency] = fresh_by_currency.get(bal.currency, 0.0) + float(bal.available or 0)

      if size_est <= 0:
        size_est = net_size
        funds_val = size_est * price
      if size_est > net_size:
        size_est = net_size
        funds_val = size_est * price

      # Clamp to fresh available balance to avoid 200004 insufficient balance errors.
      base_currency = _base_currency(symbol)
      fresh_available = fresh_by_currency.get(base_currency, 0.0)
      if fresh_available <= 0:
        return {
          "rejected": True,
          "reason": "No available balance to sell (zero after stop cancellation)",
          "symbol": symbol,
          "staleNetSize": net_size,
        }
      if size_est > fresh_available:
        logger.warning("Clamping sell size for %s from %.8f to fresh available %.8f", symbol, size_est, fresh_available)
        size_est = fresh_available
        funds_val = size_est * price

      rationale_norm = (rationale or "").lower() if rationale else ""
      allow_loss_keywords = ("stop loss", "cut loss", "emergency", "liquidate", "portfolio review", "close position", "rebalance", "force sell", "force-sell", "supervisor")
      allow_loss = any(term in rationale_norm for term in allow_loss_keywords)

      if pos_info and pos_info.get("avg_entry"):
        # Known entry: full PnL validation
        breakeven_px = _fee_adjusted_breakeven(pos_info["avg_entry"], fee_rate + slippage_rate)
        expected_proceeds = price * size_est * (1 - fee_rate - slippage_rate)
        entry_cost = pos_info["avg_entry"] * size_est * (1 + fee_rate + slippage_rate)
        expected_pnl = expected_proceeds - entry_cost
        roi_pct = expected_pnl / entry_cost if entry_cost > 0 else 0.0

        if expected_pnl < 0 and not allow_loss:
          return {
            "rejected": True,
            "reason": f"Sell at a loss (expected PnL ${expected_pnl:.4f}); include 'stop loss', 'cut loss', or 'portfolio review' in rationale to allow",
            "breakevenPrice": breakeven_px,
            "expectedPnl": expected_pnl,
            "expectedRoi": roi_pct,
            "positionSize": net_size,
            "requestedSize": size_est,
            "feeRate": fee_rate,
            "hint": "To proceed, include 'cut loss', 'stop loss', or 'portfolio review' in the rationale, then retry.",
          }
        logger.info("Selling %s - Expected PnL: %.4f USD (ROI: %.2f%%)", symbol, expected_pnl, roi_pct * 100)
      else:
        # Unknown entry (externally acquired): allow sell with appropriate rationale
        if not allow_loss:
          return {
            "rejected": True,
            "reason": "Unknown entry price; include 'portfolio review', 'close position', or 'cut loss' in rationale to sell",
            "positionSize": net_size,
            "currentPrice": price,
            "hint": "Retry with rationale containing 'close position' or 'portfolio review'.",
          }
        logger.info("Selling %s (unknown entry) - Size: %.8f at price: %.6f", symbol, size_est, price)

      order_req.size = _truncate_to_increment(size_est, base_increment)
      order_req.funds = None
      truncated_size = float(order_req.size)
      base_min_size = _to_float(sym_info.get("baseMinSize"))
      quote_min_size = _to_float(sym_info.get("quoteMinSize"))
      if base_min_size > 0 and truncated_size < base_min_size:
        return {
          "rejected": True,
          "reason": "Sell size below exchange minimum after truncation",
          "truncatedSize": truncated_size,
          "baseMinSize": base_min_size,
          "positionSize": net_size,
        }
      if quote_min_size > 0 and truncated_size * price < quote_min_size:
        return {
          "rejected": True,
          "reason": "Sell notional below exchange minimum",
          "notional": truncated_size * price,
          "quoteMinSize": quote_min_size,
        }
    else:
      if size_est <= 0:
        return {"error": "Computed size is zero", "price": price}
    if snapshot.paper_trading:
      record = memory.record_trade(symbol, side, funds_val, paper=True, price=price, size=size_est)
      decision = None
      if confidence is not None:
        decision = memory.log_decision(
          symbol,
          f"spot_{side}",
          float(confidence),
          rationale or "paper trade",
          pnl=expected_pnl,
          paper=True,
        )
      bracket = {}
      if (side or "").lower() == "buy" and auto_protect and planned_stop and planned_tp:
        bracket = {
          "stop": {"paper": True, "stopPrice": planned_stop},
          "takeProfit": {"paper": True, "stopPrice": planned_tp},
        }
      return {
        "paper": True,
        "orderRequest": order_req.__dict__,
        "tradeRecord": record,
        "decisionLog": decision,
        "bracket": bracket,
        "rr": rr_actual,
      }
    # Limit order preference: use limit at best ask price instead of market for potential fee savings
    if cfg.trading.prefer_limit_orders and side == "buy" and price > 0:
      try:
        ticker = kucoin.get_ticker(symbol)
        best_ask = float(getattr(ticker, 'bestAsk', 0) or 0)
        if best_ask > 0:
          limit_price_str = str(best_ask)
          limit_size = _truncate_to_increment(funds_val / best_ask, base_increment)
          if float(limit_size) > 0:
            order_req = KucoinOrderRequest(
              symbol=symbol, side="buy", type="limit",
              size=limit_size, price=limit_price_str,
              clientOid=str(uuid.uuid4()),
            )
            price = best_ask
            size_est = float(limit_size)
      except Exception:
        pass

    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        res = kucoin.place_order(order_req).__dict__
      record = memory.record_trade(symbol, side, funds_val, paper=False, price=price, size=size_est)
      res["tradeRecord"] = record
      if side == "sell" and expected_pnl is not None:
        res["expectedPnl"] = expected_pnl
        res["expectedRoi"] = roi_pct
      if confidence is not None:
        res["decisionLog"] = memory.log_decision(
          symbol,
          f"spot_{side}",
          float(confidence),
          rationale or "live trade",
          pnl=expected_pnl,
          paper=False,
        )
      if (side or "").lower() == "buy" and auto_protect and planned_stop and planned_tp:
        # Cancel existing sell-side stops for this symbol to avoid stacking duplicates.
        try:
          existing_stops = kucoin.list_stop_orders(status="active", symbol=symbol) or []
          for old_order in existing_stops:
            if not isinstance(old_order, dict):
              continue
            if str(old_order.get("side") or "").lower() != "sell":
              continue
            oid = str(old_order.get("id") or old_order.get("orderId") or "").strip()
            coid = str(old_order.get("clientOid") or "").strip() or None
            if oid or coid:
              try:
                kucoin.cancel_stop_order(order_id=oid or None, client_oid=coid)
              except Exception:
                pass
        except Exception as exc:
          logger.warning("Failed to clean up old stops for %s before bracket: %s", symbol, exc)

        # Cover the full position (prior holdings + this buy) since we cancelled all old stops.
        prior_position = _spot_position_size(symbol)
        this_buy_size = size_est or (funds_val / price if price else 0)
        size_for_exit = prior_position + this_buy_size if prior_position > 0 else this_buy_size
        bracket: Dict[str, Any] = {}
        stop_res = await _place_spot_stop_order_impl(
          symbol=symbol,
          side="sell",
          stop_price=planned_stop,
          stop_price_type="MP",
          order_type="market",
          size=size_for_exit,
        )
        bracket["stop"] = stop_res
        tp_res = await _place_spot_stop_order_impl(
          symbol=symbol,
          side="sell",
          stop_price=planned_tp,
          stop_price_type="TP",
          order_type="limit",
          size=size_for_exit,
          limit_price=planned_tp,
        )
        bracket["takeProfit"] = tp_res
        res["bracket"] = bracket
        res["rr"] = rr_actual
      return res
    except Exception as exc:
      return {"error": str(exc), "orderRequest": order_req.__dict__, "transfer": transfer_used}

  @function_tool
  async def place_limit_order(
    symbol: str,
    side: str,
    funds: float,
    entry_price: float,
    confidence: float | None = None,
    rationale: str | None = None,
    stop_price: float | None = None,
    take_profit_price: float | None = None,
    risk_pct: float | None = None,
  ) -> Dict[str, Any]:
    """Place a spot limit sell/close order at a technically derived target price.
    Use for new entries where you want to wait for price to reach a key level
    (EMA, Bollinger Band, swing high/low, VWAP) rather than entering at the
    current market price. New spot buys are disabled because their protection cannot be attached
    atomically on this exchange path."""
    symbol = _normalize_symbol(symbol)
    if symbol not in allowed_symbols:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols)}
    try:
      entry_price_val = float(entry_price)
    except (TypeError, ValueError):
      return {"error": "entry_price must be a valid number"}
    if entry_price_val <= 0:
      return {"error": "entry_price must be positive"}

    side_lower = (side or "").lower()
    if side_lower not in {"buy", "sell"}:
      return {"error": "Invalid side", "allowed": ["buy", "sell"]}
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if side_lower == "buy":
      return {
        "rejected": True,
        "reason": "New spot limit entries are disabled until atomic entry protection is available",
        "hint": "Use a futures limit with exchange-attached TP/SL or stand aside.",
      }

    if side_lower == "buy" and snapshot.trading_restricted:
      return {"rejected": True, "reason": f"Trading restricted (close-only mode): {snapshot.restriction_reason}", "hint": "Only sell/close operations are allowed during circuit breaker activation."}

    if side_lower == "buy" and cfg.trading.post_loss_cooldown_minutes > 0:
      last_loss_ts = memory.last_loss_time(symbol)
      if last_loss_ts:
        elapsed_min = (int(time.time()) - last_loss_ts) / 60
        if elapsed_min < cfg.trading.post_loss_cooldown_minutes:
          remaining = int(cfg.trading.post_loss_cooldown_minutes - elapsed_min)
          return {"rejected": True, "reason": f"Post-loss cooldown active for {symbol} ({remaining}min remaining)", "hint": "Try a different symbol or wait for cooldown to expire."}

    if side_lower == "buy" and cfg.trading.min_trade_interval_minutes > 0:
      last_trade_ts = memory.last_trade_time(symbol)
      if last_trade_ts:
        elapsed_min = (int(time.time()) - last_trade_ts) / 60
        if elapsed_min < cfg.trading.min_trade_interval_minutes:
          remaining = int(cfg.trading.min_trade_interval_minutes - elapsed_min)
          return {"rejected": True, "reason": f"Trade interval cooldown for {symbol} ({remaining}min remaining)", "hint": f"Minimum {cfg.trading.min_trade_interval_minutes:.0f}min between trades."}

    if side_lower == "buy" and symbol in _daily_gate_state:
      gate = _daily_gate_state[symbol]
      daily_exhausted_l = gate.get("daily_exhausted", False)
      daily_bias_raw_l = gate.get("daily_bias_raw", gate.get("daily_bias", "neutral"))
      if daily_exhausted_l and daily_bias_raw_l == "bullish":
        logger.warning("ANTI-FOMO BLOCK: spot limit buy %s rejected — daily bullish exhausted", symbol)
        return {"rejected": True, "reason": "Daily exhaustion: bullish trend overextended — no continuation entry", "hint": "Daily RSI is at an extreme high. Wait for the pullback or trade counter-trend."}
      if gate.get("daily_bias") == "bearish" and not daily_exhausted_l:
        return {"rejected": True, "reason": "Daily gate: 1D trend is bearish — spot buy blocked", "hint": "Trade with the daily trend or switch symbol."}
      intraday_bias_1h_l = gate.get("intraday_bias_1h", "neutral")
      if intraday_bias_1h_l == "bearish":
        logger.warning("1H ALIGN BLOCK: spot limit buy %s rejected — 1h bias is bearish", symbol)
        return {"rejected": True, "reason": "1h trend is bearish — long entry blocked", "hint": "1h timeframe is in a downtrend. The daily uptrend is in correction. Wait for 1h to turn neutral/bullish."}
      tf_conflict_l = gate.get("timeframe_conflict", False)
      intraday_bias_15m_l = gate.get("intraday_bias_15m", "neutral")
      if tf_conflict_l and intraday_bias_15m_l == "bearish":
        logger.warning("TF CONFLICT BLOCK: spot limit buy %s rejected — daily/intraday split, 15m bearish opposes buy", symbol)
        return {"rejected": True, "reason": "Timeframe conflict: 15m bearish opposes proposed buy", "hint": "Wait for 15m to align with the higher-TF bias, or pick a different symbol."}

    _atr_scale_l = 1.0
    if side_lower == "buy" and symbol in _daily_gate_state:
      gate = _daily_gate_state[symbol]
      daily_atr_pct = gate.get("daily_atr_pct")
      if daily_atr_pct is not None and daily_atr_pct > cfg.trading.max_atr_pct_for_entry:
        hard_limit = cfg.trading.max_atr_pct_for_entry * 1.5
        if daily_atr_pct > hard_limit:
          return {"rejected": True, "reason": f"Extreme volatility: ATR={daily_atr_pct:.2f}% > {hard_limit:.1f}% hard limit"}
        _atr_scale_l = max(0.30, (cfg.trading.max_atr_pct_for_entry / daily_atr_pct) ** 2)
        logger.info("VOLATILITY SOFT GATE: spot limit %s ATR=%.2f%% — scaling position to %.0f%%", symbol, daily_atr_pct, _atr_scale_l * 100)
    if _relative_strength_exception(symbol, side_lower, confidence):
      _atr_scale_l = max(0.30, _atr_scale_l * cfg.regime.relative_strength_size_factor)

    if side_lower == "buy" and confidence is not None and confidence < cfg.trading.min_confidence:
      return {"rejected": True, "reason": f"Confidence {confidence:.2f} below minimum {cfg.trading.min_confidence}"}

    # Correlation gate: block alt spot BUYS while BTC's daily regime is bearish (high-beta blowup guard).
    if _alt_long_is_blocked(symbol, side_lower, confidence):
      logger.warning("CORRELATION GATE BLOCK: spot limit buy %s rejected — BTC daily regime is bearish", symbol)
      return {"rejected": True, "reason": f"Correlation gate: BTC daily regime is bearish — spot buy on alt {symbol} blocked", "hint": "Alts are high-beta to BTC; do NOT buy an altcoin while BTC's daily trend is down. Wait for BTC's daily to turn or trade a major."}

    try:
      funds_val = float(funds or 0)
    except (TypeError, ValueError):
      funds_val = 0.0
    funds_val = funds_val * _atr_scale_l
    if funds_val <= 0 or not symbol:
      return {"error": "Invalid funds or symbol"}
    if funds_val > snapshot.max_position_usd:
      return {"rejected": True, "reason": "Exceeds maxPositionUsd"}
    trades_today = memory.trades_today(symbol)
    if trades_today >= cfg.trading.max_trades_per_symbol_per_day:
      return {"rejected": True, "reason": "Daily trade cap reached"}

    if cfg.trading.sentiment_filter_enabled and side_lower == "buy":
      latest_sent = memory.latest_sentiment(symbol)
      day_key = int(time.time() // 86400)
      if not latest_sent or latest_sent.get("day") != day_key:
        return {"rejected": True, "reason": "Sentiment missing for today"}
      if latest_sent.get("score", 0) < cfg.trading.sentiment_min_score:
        return {"rejected": True, "reason": "Sentiment below threshold", "score": latest_sent.get("score")}

    try:
      current_price = float(snapshot.tickers[symbol].price)
    except Exception:
      return {"error": "Unable to fetch current price for deviation check"}
    if current_price <= 0:
      return {"error": "Invalid current price"}

    deviation = abs(entry_price_val - current_price) / current_price
    if deviation < cfg.trading.min_entry_deviation_pct:
      return {
        "rejected": True,
        "reason": f"entry_price {entry_price_val} is within {deviation*100:.3f}% of current price {current_price:.4f} (minimum deviation: {cfg.trading.min_entry_deviation_pct*100:.2f}%)",
        "hint": "Do not switch to a market entry; wait for a valid limit level or decline the setup.",
        "currentPrice": current_price,
        "entryPrice": entry_price_val,
      }

    try:
      sym_info = kucoin.get_symbol_info(symbol)
    except Exception:
      sym_info = {}
    base_increment = sym_info.get("baseIncrement", "0.00000001")
    size_str = _truncate_to_increment(funds_val / entry_price_val, base_increment)
    size_val = float(size_str)
    if size_val <= 0:
      return {"error": "Computed size is zero; increase funds or adjust entry_price"}
    base_min_size = _to_float(sym_info.get("baseMinSize"))
    if base_min_size > 0 and size_val < base_min_size:
      return {"rejected": True, "reason": "Size below exchange minimum", "size": size_val, "minSize": base_min_size, "hint": "Increase funds or choose a symbol with smaller minimum lot size."}

    order_req = KucoinOrderRequest(
      symbol=symbol,
      side=side_lower,
      type="limit",
      size=size_str,
      price=str(entry_price_val),
      clientOid=str(uuid.uuid4()),
    )
    expiry_ts = int(time.time()) + int(cfg.trading.entry_limit_expiry_minutes * 60)
    pending_protection = {"stopPrice": stop_price, "takeProfitPrice": take_profit_price}
    note = (
      f"Limit {side_lower} placed at {entry_price_val} (current {current_price:.4f}, {deviation*100:.2f}% away). "
      f"Order expires in {cfg.trading.entry_limit_expiry_minutes:.0f}min if unfilled. "
      "On next run: check open positions — if filled, place bracket TP/SL with place_spot_stop_order."
    )

    if snapshot.paper_trading:
      record = memory.record_trade(symbol, side, funds_val, paper=True, price=entry_price_val, size=size_val)
      decision = None
      if confidence is not None:
        decision = memory.log_decision(symbol, f"spot_{side_lower}_limit", float(confidence), rationale or "paper limit entry", paper=True)
      return {
        "paper": True,
        "pendingLimitEntry": True,
        "orderRequest": order_req.__dict__,
        "entryPrice": entry_price_val,
        "currentPrice": current_price,
        "deviationPct": round(deviation * 100, 3),
        "expiresAt": expiry_ts,
        "pendingProtection": pending_protection,
        "tradeRecord": record,
        "decisionLog": decision,
        "note": note,
      }

    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        res = kucoin.place_order(order_req).__dict__
      if confidence is not None:
        res["decisionLog"] = memory.log_decision(symbol, f"spot_{side_lower}_limit", float(confidence), rationale or "live limit entry", paper=False)
      res["pendingLimitEntry"] = True
      res["entryPrice"] = entry_price_val
      res["currentPrice"] = current_price
      res["deviationPct"] = round(deviation * 100, 3)
      res["expiresAt"] = expiry_ts
      res["pendingProtection"] = pending_protection
      res["note"] = note
      return res
    except Exception as exc:
      return {"error": str(exc), "orderRequest": order_req.__dict__}

  async def _place_spot_stop_order_impl(
    symbol: str,
    side: str,
    stop_price: float,
    stop_price_type: str = "MP",
    order_type: str = "limit",
    size: float | None = None,
    funds: float | None = None,
    limit_price: float | None = None,
    client_oid: str | None = None,
  ) -> Dict[str, Any]:
    """Place a spot stop order (stop-loss or take-profit). stop_price_type: TP(trigger when price rises) or MP(falls)."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    symbol = _normalize_symbol(symbol)
    if symbol not in allowed_symbols:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols)}
    try:
      stop_price_f = float(stop_price or 0)
    except Exception:
      return {"error": "Invalid stop price"}
    if stop_price_f <= 0:
      return {"error": "Stop price must be positive"}
    ref_px = _to_float(snapshot.tickers[symbol].price if symbol in snapshot.tickers else None)
    validation_side = side
    if (side or "").lower() == "sell" and stop_price_type.upper() == "TP":
      validation_side = "buy"  # TP on a long should be above price
    ok, reason = _stop_distance_ok(symbol, validation_side, stop_price_f, ref_px, fees.get("spot_taker", 0.001))
    if not ok:
      return {"rejected": True, "reason": reason, "price": ref_px, "stop": stop_price_f}
    # Fetch symbol info to respect baseIncrement for size.
    try:
      sym_info = kucoin.get_symbol_info(symbol)
    except Exception:
      sym_info = {}
    base_inc = sym_info.get("baseIncrement", "0.00000001")

    order_req = KucoinOrderRequest(
      symbol=symbol,
      side="buy" if side == "buy" else "sell",
      type="limit" if order_type == "limit" else "market",
      size=_truncate_to_increment(float(size), base_inc) if size is not None else None,
      funds=f"{funds:.2f}" if funds is not None else None,
      price=f"{limit_price:.6f}" if limit_price is not None else None,
      clientOid=client_oid or str(uuid.uuid4()),
      stopPrice=f"{stop_price_f}",
      stopPriceType="TP" if stop_price_type.upper() == "TP" else "MP",
    )
    if snapshot.paper_trading:
      return {"paper": True, "orderRequest": order_req.__dict__}
    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        res = kucoin.place_stop_order(order_req).__dict__
      res["orderRequest"] = order_req.__dict__
      return res
    except Exception as exc:
      return {"error": str(exc), "orderRequest": order_req.__dict__}

  @function_tool
  async def place_spot_stop_order(
    symbol: str,
    side: str,
    stop_price: float,
    stop_price_type: str = "MP",
    order_type: str = "limit",
    size: float | None = None,
    funds: float | None = None,
    limit_price: float | None = None,
    client_oid: str | None = None,
  ) -> Dict[str, Any]:
    """Place a spot stop order (stop-loss or take-profit). stop_price_type: TP(trigger when price rises) or MP(falls)."""
    return await _place_spot_stop_order_impl(
      symbol=symbol,
      side=side,
      stop_price=stop_price,
      stop_price_type=stop_price_type,
      order_type=order_type,
      size=size,
      funds=funds,
      limit_price=limit_price,
      client_oid=client_oid,
    )

  @function_tool
  async def cancel_spot_stop_order(order_id: str | None = None, client_oid: str | None = None) -> Dict[str, Any]:
    """Cancel a spot stop order by orderId or clientOid."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if snapshot.paper_trading:
      return {"paper": True, "cancelled": {"orderId": order_id, "clientOid": client_oid}}
    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        res = kucoin.cancel_stop_order(order_id=order_id, client_oid=client_oid)
      return {"cancelled": res, "orderId": order_id, "clientOid": client_oid}
    except Exception as exc:
      return {"error": str(exc), "orderId": order_id, "clientOid": client_oid}

  @function_tool
  async def cancel_spot_limit_order(order_id: str) -> Dict[str, Any]:
    """Cancel a pending spot limit order (non-stop) by orderId."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if snapshot.paper_trading:
      return {"paper": True, "cancelled": {"orderId": order_id}}
    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        res = kucoin.cancel_order(order_id)
      return {"cancelled": res, "orderId": order_id}
    except Exception as exc:
      return {"error": str(exc), "orderId": order_id}

  @function_tool
  async def list_spot_stop_orders(status: str = "active", symbol: str | None = None) -> Dict[str, Any]:
    """List spot stop orders; status usually 'active' or 'done'."""
    try:
      orders = kucoin.list_stop_orders(status=status, symbol=symbol)
      return {"orders": orders, "status": status, "symbol": symbol}
    except Exception as exc:
      return {"error": str(exc), "status": status, "symbol": symbol}

  @function_tool
  async def set_spot_position_protection(
    symbol: str,
    take_profit_price: float | None = None,
    stop_loss_price: float | None = None,
    cancel_existing: bool = True,
  ) -> Dict[str, Any]:
    """Add or replace TP/SL for an existing open spot position using sell stop orders."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    symbol = _normalize_symbol(symbol)
    if symbol not in allowed_symbols:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols)}

    try:
      tp_val = float(take_profit_price) if take_profit_price is not None else None
    except Exception:
      tp_val = None
    try:
      sl_val = float(stop_loss_price) if stop_loss_price is not None else None
    except Exception:
      sl_val = None
    if not tp_val and not sl_val:
      return {"error": "At least one of take_profit_price or stop_loss_price is required"}

    position_size = _spot_position_size(symbol)
    if position_size <= 0:
      return {"error": "No open spot position", "symbol": symbol}

    cancelled: list[Dict[str, Any]] = []
    cancel_errors: list[Dict[str, Any]] = []
    try:
      active_orders: list[Dict[str, Any]] = kucoin.list_stop_orders(status="active", symbol=symbol) or []
    except Exception as exc:
      return {"error": f"Unable to verify existing spot protection: {exc}", "symbol": symbol}
    stop_adjustment = None
    existing_loss_prices = [
      _to_float(order.get("stopPrice"))
      for order in active_orders
      if isinstance(order, dict)
      and str(order.get("side") or "").lower() == "sell"
      and str(order.get("stopPriceType") or "").upper() == "MP"
      and _to_float(order.get("stopPrice")) > 0
    ]
    if sl_val and existing_loss_prices:
      strongest = max(existing_loss_prices)
      if sl_val < strongest:
        stop_adjustment = {
          "requested": sl_val,
          "keptAtLeast": strongest,
          "reason": "spot stop protection is monotonic",
        }
        sl_val = strongest

    bracket: Dict[str, Any] = {}
    if sl_val:
      bracket["stopLoss"] = await _place_spot_stop_order_impl(
        symbol=symbol,
        side="sell",
        stop_price=sl_val,
        stop_price_type="MP",
        order_type="market",
        size=position_size,
      )
    if tp_val:
      if cfg.trading.partial_tp_enabled and position_size > 0:
        try:
          sym_info = kucoin.get_symbol_info(symbol)
        except Exception:
          sym_info = {}
        base_increment = sym_info.get("baseIncrement", "0.00000001")
        base_min_size = _to_float(sym_info.get("baseMinSize"))
        cur_price = float(snapshot.tickers.get(symbol, snapshot.tickers.get(list(snapshot.tickers.keys())[0])).price) if snapshot.tickers else 0.0
        spot_info = _spot_position_info(symbol) or {}
        reference_entry = _to_float(spot_info.get("avgEntry")) or cur_price
        tp_distance = tp_val - reference_entry if reference_entry > 0 else 0
        tp1_price = reference_entry + tp_distance * 0.6 if tp_distance > 0 else tp_val
        tp2_price = tp_val
        size_tranche1 = float(_truncate_to_increment(position_size * 0.6, base_increment))
        size_tranche2 = float(_truncate_to_increment(position_size - size_tranche1, base_increment))
        tranches_placed = []
        if size_tranche1 >= base_min_size and tp1_price > cur_price:
          res1 = await _place_spot_stop_order_impl(
            symbol=symbol, side="sell", stop_price=tp1_price,
            stop_price_type="TP", order_type="limit", size=size_tranche1, limit_price=tp1_price,
          )
          tranches_placed.append({"tranche": 1, "size": size_tranche1, "price": tp1_price, "result": res1})
        if size_tranche2 >= base_min_size and tp2_price > cur_price:
          res2 = await _place_spot_stop_order_impl(
            symbol=symbol, side="sell", stop_price=tp2_price,
            stop_price_type="TP", order_type="limit", size=size_tranche2, limit_price=tp2_price,
          )
          tranches_placed.append({"tranche": 2, "size": size_tranche2, "price": tp2_price, "result": res2})
        if tranches_placed:
          bracket["takeProfit"] = {"staged": True, "tranches": tranches_placed}
        else:
          bracket["takeProfit"] = await _place_spot_stop_order_impl(
            symbol=symbol, side="sell", stop_price=tp_val,
            stop_price_type="TP", order_type="limit", size=position_size, limit_price=tp_val,
          )
      else:
        bracket["takeProfit"] = await _place_spot_stop_order_impl(
          symbol=symbol,
          side="sell",
          stop_price=tp_val,
          stop_price_type="TP",
          order_type="limit",
          size=position_size,
          limit_price=tp_val,
        )

    def _spot_placement_ok(result: Any) -> bool:
      if not isinstance(result, dict) or result.get("error") or result.get("rejected"):
        return False
      if result.get("staged"):
        tranches = result.get("tranches") or []
        return bool(tranches) and all(_spot_placement_ok(item.get("result")) for item in tranches)
      return bool(result.get("paper") or result.get("orderId") or result.get("clientOid"))

    replace_types: set[str] = set()
    if sl_val and _spot_placement_ok(bracket.get("stopLoss")):
      replace_types.add("MP")
    if tp_val and _spot_placement_ok(bracket.get("takeProfit")):
      replace_types.add("TP")
    if cancel_existing:
      for order in active_orders:
        if not isinstance(order, dict) or str(order.get("side") or "").lower() != "sell":
          continue
        order_symbol = _normalize_symbol(str(order.get("symbol") or symbol))
        if order_symbol and order_symbol != symbol:
          continue
        order_type = str(order.get("stopPriceType") or "").upper()
        if order_type not in replace_types:
          continue
        order_id = str(order.get("id") or order.get("orderId") or "").strip()
        client_oid = str(order.get("clientOid") or "").strip() or None
        if not order_id and not client_oid:
          continue
        if snapshot.paper_trading:
          cancelled.append({"paper": True, "orderId": order_id or None, "clientOid": client_oid, "symbol": symbol})
          continue
        try:
          with _exchange_write_lock():
            authority_error = _authority_error()
            if authority_error:
              cancel_errors.append({"orderId": order_id or None, "error": authority_error})
              continue
            res = kucoin.cancel_stop_order(order_id=order_id or None, client_oid=client_oid)
          cancelled.append({"orderId": order_id or None, "clientOid": client_oid, "response": res})
        except Exception as exc:
          cancel_errors.append({"orderId": order_id or None, "clientOid": client_oid, "error": str(exc)})

    return {
      "symbol": symbol,
      "positionSize": position_size,
      "cancelledOrders": cancelled,
      "cancelErrors": cancel_errors,
      "bracket": bracket,
      "stopAdjustment": stop_adjustment,
    }


  # ── Decision ────────────────────────────────────────────────────────────────────────────────────
  @function_tool
  async def decline_trade(reason: str, confidence: float) -> Dict[str, Any]:
    """Decline trading due to low confidence or risk."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    memory.log_decision("ALL", "decline", confidence, reason, paper=True)
    return {"skipped": True, "reason": reason, "confidence": confidence}


  # ── Market data & multi-timeframe analysis ──────────────────────────────────────────────────────
  @function_tool
  async def fetch_recent_candles(
    symbol: str,
    interval: str = "1min",
    lookback_minutes: int = 120,
  ) -> Dict[str, Any]:
    """Fetch recent candles for symbol. Interval options: 1min, 5min, 15min, 1hour. Caps to 500 rows."""
    symbol = _normalize_symbol(symbol)

    interval_seconds = {"1min": 60, "5min": 300, "15min": 900, "1hour": 3600}
    if interval not in interval_seconds:
      return {"error": "Invalid interval", "allowed": list(interval_seconds.keys())}

    lookback_min = max(1, min(int(lookback_minutes or 0), 720))
    end_at = int(time.time())
    # bound number of points to avoid oversized responses
    max_points = 500
    interval_sec = interval_seconds[interval]
    points = min(max_points, max(1, int(lookback_min * 60 / interval_sec)))
    start_at = end_at - points * interval_sec

    candles = kucoin.get_candles(
      symbol,
      interval=interval,
      start_at=start_at,
      end_at=end_at,
    )

    return {
      "symbol": symbol,
      "interval": interval,
      "startAt": start_at,
      "endAt": end_at,
      "points": candles[:max_points],
      "rows": len(candles),
    }

  @function_tool
  async def fetch_orderbook(symbol: str, depth: int = 20) -> Dict[str, Any]:
    """Fetch level2 orderbook snapshot (depth 20 or 100)."""
    symbol = _normalize_symbol(symbol)
    depth_safe = 20 if depth <= 20 else 100
    try:
      ob = kucoin.get_orderbook_levels(symbol, depth=depth_safe)
    except Exception as exc:
      return {"error": str(exc), "symbol": symbol}
    return normalize_orderbook(ob, depth_safe, symbol)

  def _retry_fields(failures: Dict[str, tuple[str, float]]) -> Dict[str, Any]:
    """{retryAfter, retryInHours} for the latest-clearing failure, or {} when there is none."""
    if not failures:
      return {}
    retry = max(float(r) for _, r in failures.values())
    return {"retryAfter": int(retry), "retryInHours": round(max(0.0, retry - time.time()) / 3600.0, 1)}

  def _record_analysis_failure(symbol: str, failures: Dict[str, tuple[str, float]]) -> None:
    """Persist a data-quality refusal with its evidence-derived retry time. Total: never raises."""
    try:
      reason = "; ".join(f"{iv}: {why}" for iv, (why, _) in failures.items())
      retry = max(float(r) for _, r in failures.values())
      memory.record_analysis_failure(symbol, reason=reason, retry_after=retry)
    except Exception as exc:
      logger.warning("ANALYSIS FAILURE not recorded for %s (%s) — the scan will not flag it", symbol, exc)

  def _clear_analysis_failure(symbol: str) -> None:
    try:
      memory.clear_analysis_failure(symbol)
    except Exception as exc:
      logger.warning("ANALYSIS FAILURE not cleared for %s (%s) — the scan may flag it until expiry", symbol, exc)

  async def _analyze_market_context_impl(
    symbol: str,
    fast_interval: str = "15min",
    slow_interval: str = "1hour",
    lookback_minutes: int = 360,
  ) -> Dict[str, Any]:
    """Body of the analyze_market_context tool (whose docstring is the model-facing one). Code callers (the
    Jev dual run) analyse through here, so their entries face the same fresh-analysis gate state."""
    symbol = _normalize_symbol(symbol)

    interval_order: list[str] = []
    for iv in [fast_interval, slow_interval]:
      if iv not in INTERVAL_SECONDS:
        return {"error": "Invalid interval", "allowed": list(INTERVAL_SECONDS.keys())}
      if iv not in interval_order:
        interval_order.append(iv)
    for extra in ("4hour", "1day"):
      if extra not in interval_order:
        interval_order.append(extra)

    snapshots: list[Dict[str, Any]] = []
    analysis_errors: Dict[str, str] = {}
    # Data-quality failures with the time each one's evidence can first age out (interval -> (reason,
    # retryAfter)), persisted so scan_futures_market can flag the row before the model re-analyses it.
    quality_failures: Dict[str, tuple[str, float]] = {}
    end_at = int(time.time())
    futures_granularity = {"1min": 1, "5min": 5, "15min": 15, "1hour": 60, "4hour": 240, "1day": 1440}
    context_futures_symbol = _to_futures_symbol(symbol) if cfg.kucoin_futures.enabled and kucoin_futures else None
    for iv in interval_order:
      interval_sec = INTERVAL_SECONDS[iv]
      if iv == "1day":
        # 30 days of minutes, but `points` below floors every frame at 50 bars, so the 1D really fetches
        # ~50 COMPLETED daily bars (closed_only at the dataframe step). Do not "fix" it to 30: EMA26 and the
        # Wilder ADX seed weigh far more on 29 bars (~11%) than on 49 (~2%). The label cannot react intraday
        # by design (no repaint); the reversal hatch is the designed escape at a turn.
        lookback_min = 43200
      elif iv == "4hour":
        lookback_min = 2880
      else:
        lookback_min = max(120, min(int(lookback_minutes or 0), 720))
      points = min(500, max(50, int(lookback_min * 60 / interval_sec)))
      start_at = end_at - points * interval_sec
      candles = None
      market_source = "spot"
      # Trade futures from futures price action.  Spot and perp histories can diverge around listings,
      # migrations and squeezes; using spot-only candles also made valid perp-only scan results look
      # "unsupported".  Fall back to spot if the futures endpoint is unavailable.
      if context_futures_symbol and iv in futures_granularity:
        try:
          raw_futures = kucoin_futures.get_candles(
            context_futures_symbol,
            granularity=futures_granularity[iv],
            start_at=start_at * 1000,
            end_at=end_at * 1000,
          )
          if raw_futures:
            candles = []
            for row in raw_futures:
              if not isinstance(row, (list, tuple)) or len(row) < 6:
                continue
              ts = float(row[0])
              if ts > 1e12:
                ts /= 1000.0
              # Futures: [time, open, high, low, close, volume, turnover]
              candles.append([ts, row[1], row[4], row[2], row[3], row[5], row[6] if len(row) > 6 else 0])
            if candles:
              market_source = "futures"
        except Exception as exc:
          logger.debug("Futures candles unavailable for %s %s; falling back to spot: %s", symbol, iv, exc)
      if not candles:
        candles = kucoin.get_candles(symbol, interval=iv, start_at=start_at, end_at=end_at)
      if not candles:
        quality_failures[iv] = ("no candles returned", candle_quality_retry_after(
          {}, iv, window_sec=points * interval_sec, now=end_at))
        if iv in ("4hour", "1day"):
          analysis_errors[iv] = "no candles returned"
          continue
        _record_analysis_failure(symbol, quality_failures)
        return {"error": "No candles returned", "interval": iv,
                **_retry_fields(quality_failures)}
      try:
        raw_df = candles_to_dataframe(candles)
        quality = validate_candle_data(raw_df, iv, as_of=end_at)
        if not quality.get("valid"):
          analysis_errors[iv] = "; ".join(quality.get("errors") or ["invalid candle data"])
          quality_failures[iv] = (analysis_errors[iv], candle_quality_retry_after(
            quality, iv, window_sec=points * interval_sec, now=end_at))
          if iv in ("15min", "1hour"):
            _record_analysis_failure(symbol, quality_failures)
            return {"error": analysis_errors[iv], "interval": iv, "dataQuality": quality,
                    **_retry_fields(quality_failures)}
          continue
        df = candles_to_dataframe(candles, interval=iv, as_of=end_at, closed_only=True)
        if _judge is not None and iv in JUDGE_CHART_INTERVALS:
          try:
            _chart_bars.setdefault(symbol, {})[iv] = df[["open", "high", "low", "close"]].tail(120).values.tolist()
          except Exception:
            _chart_bars.get(symbol, {}).pop(iv, None)
        snapshot = summarize_interval(df, iv)
        snapshot["rows"] = len(df)
        snapshot["source"] = market_source
        snapshot["lastClosedAt"] = quality.get("latest_close_time")
        snapshots.append(snapshot)
      except Exception as exc:
        if iv in ("4hour", "1day"):
          analysis_errors[iv] = str(exc)
          continue
        return {"error": str(exc), "interval": iv}

    summary = summarize_multi_timeframe(snapshots)
    # Extract daily ATR% and 15m ATR% for volatility filtering
    daily_atr_pct = None
    intraday_atr_pct = None
    intraday_vwap = None
    intraday_atr_abs = None
    intraday_rsi_15m = None
    intraday_close = None
    intraday_bb_mid = None
    for snap in snapshots:
      iv = snap.get("interval")
      atr_pct = snap.get("atr_pct")
      if iv == "1day" and atr_pct is not None:
        daily_atr_pct = atr_pct
      elif iv == "15min" and atr_pct is not None:
        intraday_atr_pct = atr_pct
      if iv == "15min":
        # Anchors + scale for the entry-planning map surfaced to the agent (decision-support, not a gate).
        intraday_vwap = snap.get("vwap")
        intraday_atr_abs = snap.get("atr")
        intraday_rsi_15m = snap.get("rsi")
        intraday_close = snap.get("close")
        intraday_bb_mid = snap.get("bb_mid")
    required_intervals = {"15min", "1hour", "4hour", "1day"}
    present_intervals = {str(snap.get("interval")) for snap in snapshots}
    data_quality_ok = (
      required_intervals.issubset(present_intervals)
      and daily_atr_pct is not None
      and intraday_atr_pct is not None
      and math.isfinite(float(daily_atr_pct))
      and math.isfinite(float(intraday_atr_pct))
      and float(daily_atr_pct) > 0
      and float(intraday_atr_pct) > 0
    )
    atr_hard_limit = float(cfg.trading.max_atr_pct_for_entry) * 1.5
    if daily_atr_pct is not None and float(daily_atr_pct) > atr_hard_limit:
      data_quality_ok = False
      analysis_errors["volatility"] = (
        f"daily ATR {float(daily_atr_pct):.2f}% exceeds {atr_hard_limit:.2f}% hard limit; "
        "possible price-scale discontinuity or untradeable volatility"
      )
      _quarantine_symbol(symbol, analysis_errors["volatility"])
    _daily_gate_state[symbol] = {
      "daily_bias": summary.get("daily_bias", "neutral"),
      "daily_bias_raw": summary.get("daily_bias_raw", summary.get("daily_bias", "neutral")),
      "daily_gate_applied": summary.get("daily_gate_applied", False),
      "daily_exhausted": summary.get("daily_exhausted", False),
      "daily_trend_weak": summary.get("daily_trend_weak", False),
      "overall_bias": summary.get("overall_bias", "neutral"),
      "daily_atr_pct": daily_atr_pct,
      "intraday_atr_pct": intraday_atr_pct,
      "intraday_vwap": intraday_vwap,
      "intraday_atr_abs": intraday_atr_abs,
      "intraday_rsi_15m": intraday_rsi_15m,
      "squeeze_breakout": summary.get("squeeze_breakout"),
      "timeframe_conflict": summary.get("timeframe_conflict", False),
      "intraday_bias_15m": summary.get("intraday_bias_15m", "neutral"),
      "intraday_bias_1h": summary.get("intraday_bias_1h", "neutral"),
      "intraday_bias_4h": summary.get("intraday_bias_4h", "neutral"),
      "strength": summary.get("strength", "weak"),
      "market_regime": summary.get("market_regime", "unknown"),
      "analyzed_at": time.time(),
      "data_quality_ok": data_quality_ok,
      "analysis_errors": analysis_errors,
    }
    # The confidence floor the order path will ENFORCE for this symbol right now — computed from the
    # same gate fields place_futures_limit_order reads. The prompt and snapshot only ever showed the
    # base 0.65 while code enforced 0.75 in a hostile daily regime, so the model learned the real floor
    # from a rejection (14 such on 09-23/24, 5 of them simply restated +0.03..+0.06 and accepted).
    summary["entryGate"] = entry_gate_summary(
      cfg.trading.min_confidence,
      _daily_gate_state[symbol]["daily_bias"], _daily_gate_state[symbol]["daily_exhausted"],
      cfg.regime,
    )

    # Entry-planning map (decision-support, NOT a gate): how far current price sits beyond the 15m VWAP
    # anchor in each direction (in ATR units) plus the nearest pullback/retest anchors, so the agent can
    # reason about the highest-EV entry — target the pullback toward VWAP / band-mid / a structural
    # retest rather than chasing a stretched peak, or wait for a better arrival price. The DECISION stays
    # the model's (and improves as the model does); code only supplies the measurements.
    _ext_long = overextension_atr("buy", intraday_close, intraday_vwap, intraday_atr_abs)
    _ext_short = overextension_atr("sell", intraday_close, intraday_vwap, intraday_atr_abs)
    summary["entryMap"] = {
      "price": intraday_close,
      "vwap15m": intraday_vwap,
      "bbMid15m": intraday_bb_mid,
      "atr15m": intraday_atr_abs,
      "rsi15m": intraday_rsi_15m,
      "extensionAtrLong": round(_ext_long, 2) if _ext_long is not None else None,
      "extensionAtrShort": round(_ext_short, 2) if _ext_short is not None else None,
      # A live fade-extreme opportunity, when one exists. Unblocking the gates was not enough: of the
      # first 39 measured signals, 38 were continuation — the model had nothing at the point of
      # decision telling it a fade was on the table (see regime.fade_setup_available).
      "fadeSetup": _fade_setup_with_gate(
        fade_setup_available(intraday_rsi_15m, cfg.regime),
        summary.get("timeframe_conflict", False), summary.get("intraday_bias_15m", "neutral"),
      ),
      "note": (
        "extensionAtr* = how many 15m ATRs price sits beyond the 15m VWAP in that direction. A large "
        "positive value means price is LATE/stretched in that direction — the highest-EV entry is usually "
        "a limit resting back at a pullback/retest anchor (vwap15m, bbMid15m, a prior breakout shelf, or a "
        "38-62% fib of the last impulse), NOT a chase at the current peak. Near zero / negative means you "
        "are entering at or before value — a fill now is reasonable. Use this to PLAN the arrival price; it "
        "is guidance, not a limit."
      ),
    }
    result: Dict[str, Any] = {
      "symbol": symbol,
      "snapshots": snapshots,
      "summary": summary,
      "dataQuality": {"ok": data_quality_ok, "errors": analysis_errors, **_retry_fields(quality_failures)},
    }
    # Remember a 4h/1D data-quality failure (the entry gate refuses on it) or clear an old one now that
    # the data is clean. The ATR breach is not recorded here: _quarantine_symbol already owns it.
    if quality_failures:
      _record_analysis_failure(symbol, quality_failures)
    elif data_quality_ok:
      _clear_analysis_failure(symbol)

    if cfg.kucoin_futures.enabled and kucoin_futures:
      fsym = _to_futures_symbol(symbol)
      if fsym:
        futures_data: Dict[str, Any] = {"symbol": fsym}
        current_funding_rate = None
        try:
          fr = kucoin_futures.get_funding_rate(fsym)
          current_funding_rate = fr.get("value")
          futures_data["fundingRate"] = current_funding_rate
          futures_data["predictedRate"] = fr.get("predictedValue")
          # The contract's OWN settlement clock. fundingRate is per settlement, and KuCoin settles each
          # contract on its own interval (1h/4h/8h, shortened when funding is extreme), so a rate
          # without its interval is unreadable: until 2026-09-25 it was labelled '%/8h' everywhere
          # and ONE's hourly rate read ~8x smaller than it was.
          _funding_clock = funding_clock_from_rate(fr)
          futures_data["fundingIntervalHours"] = (
            round(_funding_clock[1] / 3600.0, 4) if _funding_clock else None
          )
          # A live FUNDING-CARRY opportunity, when the rate is extreme enough to matter against the
          # bot's own measured round-trip cost. Every other playbook needs the direction call to be
          # right; this one is paid mechanically at every settlement whichever way price moves, and is
          # the best-documented edge in perpetuals. Threshold is derived from measured cost, not tuned.
          _rt_cost = 2.0 * (
            (_to_float(fees.get("futures_taker")) or 0.0006) + _slippage_rate()
          )
          futures_data["fundingSetup"] = funding_carry_setup(
            current_funding_rate, _rt_cost, interval_hours=futures_data["fundingIntervalHours"],
          )
          # Keep it on the gate too: a declared 'funding_carry' entry is verified against this, so the
          # label cannot admit a trade whose mechanism is absent (see regime.verify_declared_setup).
          # The clock rides along so the entry can stamp it (analysis and order placement are separate
          # tool calls) and the carry hold / replays know which settlement the trade was opened for.
          if symbol in _daily_gate_state:
            _daily_gate_state[symbol]["funding_setup"] = futures_data["fundingSetup"]
            _daily_gate_state[symbol]["funding_rate"] = current_funding_rate
            _daily_gate_state[symbol]["funding_interval_sec"] = _funding_clock[1] if _funding_clock else None
            _daily_gate_state[symbol]["funding_next_ts"] = _funding_clock[0] if _funding_clock else None
        except Exception:
          pass
        current_oi = None
        try:
          contract = kucoin_futures.get_contract_detail(fsym)
          current_oi = contract.get("openInterest")
          futures_data["openInterest"] = current_oi
          futures_data["volumeOf24h"] = contract.get("volumeOf24h")
          futures_data["turnoverOf24h"] = contract.get("turnoverOf24h")
          _chg = _to_float(contract.get("priceChgPct"))
          futures_data["priceChgPct24h"] = round(_chg * 100, 3) if _chg is not None else None
          _daily_gate_state[symbol]["price_change_24h_pct"] = futures_data["priceChgPct24h"]
        except Exception:
          pass
        try:
          mp = kucoin_futures.get_mark_price(fsym)
          mark = float(mp.get("value") or 0)
          index = float(mp.get("indexPrice") or 0)
          futures_data["markPrice"] = mark
          futures_data["indexPrice"] = index
          if mark and index:
            basis = mark - index
            futures_data["basis"] = round(basis, 6)
            futures_data["basisPct"] = round(basis / index * 100, 4)
        except Exception:
          pass

        # OI-price divergence must compare timestamped OI observations. The old implementation
        # called OI "up" whenever 24h volume was positive, fabricating continuation confirmation.
        price_dir = None
        for snap in snapshots:
          if snap.get("interval") in ("4hour", "1hour"):
            ema_f = snap.get("ema_fast")
            ema_s = snap.get("ema_slow")
            if ema_f is not None and ema_s is not None:
              price_dir = "up" if ema_f > ema_s else "down"
              break
        if current_oi is not None:
          try:
            oi_val = float(current_oi)
            observed_price = _to_float(futures_data.get("markPrice"))
            if observed_price <= 0 and symbol in snapshot.tickers:
              observed_price = _to_float(snapshot.tickers[symbol].price)
            observation = memory.observe_open_interest(
              symbol, oi_val, price=observed_price if observed_price > 0 else None,
            )
            oi_trend = observation.get("trend")
            observed_price_trend = observation.get("priceTrend")
            signal, hint = oi_price_signal(observed_price_trend, oi_trend)
            futures_data["oiTrend"] = oi_trend or "unknown"
            futures_data["oiChangePct"] = observation.get("changePct")
            futures_data["oiPriceTrend"] = observed_price_trend or "unknown"
            futures_data["oiObservedPriceChangePct"] = observation.get("priceChangePct")
            futures_data["oiObservationAgeSec"] = observation.get("ageSec")
            futures_data["oiPriceSignal"] = signal
            futures_data["oiPriceHint"] = hint
          except (TypeError, ValueError):
            pass

        # Funding rate divergence
        if current_funding_rate is not None and price_dir:
          try:
            fr_val = float(current_funding_rate)
            if price_dir == "up" and fr_val < 0:
              futures_data["fundingDivergence"] = "hidden_strength"
              futures_data["fundingDivergenceHint"] = "Price rising but funding negative = hidden bullish strength (shorts paying longs)."
            elif price_dir == "down" and fr_val > 0:
              futures_data["fundingDivergence"] = "hidden_weakness"
              futures_data["fundingDivergenceHint"] = "Price falling but funding positive = hidden bearish weakness (longs paying shorts)."
            elif (price_dir == "up" and fr_val > 0) or (price_dir == "down" and fr_val < 0):
              futures_data["fundingDivergence"] = "aligned"
              futures_data["fundingDivergenceHint"] = "Funding rate aligned with price direction."
            else:
              futures_data["fundingDivergence"] = "neutral"
          except (TypeError, ValueError):
            pass

        if futures_data.keys() - {"symbol"}:
          result["futures"] = futures_data

    # Gate scoreboard: record which directional gates a call on each side would face right now (report-
    # only; never read by any gate or shown to the model). After the futures block, which supplies the
    # mark it is based on and the 24h move the move cap reads. Total.
    if cfg.kucoin_futures.enabled and kucoin_futures:
      _record_gate_state(symbol, result)
    _analysis_cache[symbol] = {"ts": time.time(), "result": result}
    return result

  @function_tool
  async def analyze_market_context(
    symbol: str,
    fast_interval: str = "15min",
    slow_interval: str = "1hour",
    lookback_minutes: int = 360,
  ) -> Dict[str, Any]:
    """Compute EMA/RSI/MACD/ATR/Bollinger/VWAP/VolumeProfile across up to four intervals (15m, 1h, 4h, 1d) and summarize bias. The 1D acts as a regime gate — it can veto counter-trend trades. When futures are enabled, also returns funding rate, open interest, basis, OI-price signal, and funding divergence."""
    return await _analyze_market_context_impl(symbol, fast_interval, slow_interval, lookback_minutes)

  @function_tool
  async def plan_spot_position(
    symbol: str,
    risk_pct: float | None = None,
    atr_multiple: float = 2.0,
    target_rr: float = 2.0,
    entry_price: float | None = None,
  ) -> Dict[str, Any]:
    """Size a spot trade using risk-per-trade % with ATR-based stop/target. Uses Kelly criterion when enabled and sufficient trade history exists."""
    symbol = _normalize_symbol(symbol)
    if symbol not in allowed_symbols:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols)}

    balance_usdt = balances_by_currency.get("USDT", 0.0)
    if balance_usdt <= 0:
      return {"error": "No USDT balance available"}
    risk_fraction = risk_pct if risk_pct is not None else cfg.trading.risk_per_trade_pct

    # Kelly criterion: dynamically adjust risk fraction based on historical edge
    kelly_used = False
    if risk_pct is None and cfg.trading.kelly_sizing_enabled:
      perf = memory.performance_summary()
      total_closed = perf.get("closedWithPnl", 0)
      if total_closed >= cfg.trading.kelly_min_trades:
        kelly_frac = memory.kelly_fraction(venue="spot")
        risk_fraction = kelly_frac
        kelly_used = True

    risk_fraction = max(0.0, float(risk_fraction))
    risk_dollars = balance_usdt * risk_fraction
    if risk_dollars <= 0:
      return {"error": "Risk dollars computed to zero", "riskPct": risk_fraction}

    fee_rate = fees.get("spot_taker", 0.001)
    spendable = max(0.0, balance_usdt * 0.90)
    price = float(entry_price) if entry_price else float(snapshot.tickers[symbol].price)

    lookback_min = 180
    end_at = int(time.time())
    interval = "15min"
    interval_sec = INTERVAL_SECONDS[interval]
    points = min(500, max(50, int(lookback_min * 60 / interval_sec)))
    start_at = end_at - points * interval_sec
    candles = kucoin.get_candles(symbol, interval=interval, start_at=start_at, end_at=end_at)
    if not candles:
      return {"error": "No candles returned for ATR sizing", "interval": interval}
    df = candles_to_dataframe(candles)
    enriched = compute_indicators(df)
    atr_raw = enriched["atr"].iloc[-1]
    try:
      atr_val = float(atr_raw)
    except Exception:
      atr_val = None
    if atr_val != atr_val:  # NaN check
      atr_val = None
    stop_distance = atr_val * atr_multiple if atr_val else price * 0.015  # fallback 1.5%
    if stop_distance <= 0:
      return {"error": "Stop distance invalid", "atr": atr_val}

    raw_size = risk_dollars / stop_distance
    notional_unclipped = raw_size * price
    cap_notional = min(snapshot.max_position_usd, spendable)
    notional = min(notional_unclipped, cap_notional)
    notional_with_fee = notional * (1 + fee_rate)
    size = notional / price if price else 0
    stop_price = max(0.0, price - stop_distance)

    daily_atr_pct = _daily_gate_state.get(symbol, {}).get("daily_atr_pct")
    if daily_atr_pct is not None and daily_atr_pct >= 4.0:
      vol_rr_multiplier = min(2.0, 1.0 + (daily_atr_pct - 4.0) / 6.0)
    else:
      vol_rr_multiplier = 1.0
    effective_rr = target_rr * vol_rr_multiplier
    target_price = price + stop_distance * effective_rr

    trades_today = memory.trades_today(symbol)

    warnings: list[str] = []
    if atr_val and atr_val / price * 100 >= 5:
      warnings.append("Volatility elevated (ATR% >=5); consider smaller size or skip.")
    if notional_unclipped > cap_notional:
      warnings.append("Size clipped by maxPositionUsd or 10% reserve.")
    if trades_today >= cfg.trading.max_trades_per_symbol_per_day:
      warnings.append("Trade cap reached; do not enter without manual override.")

    return {
      "symbol": symbol,
      "price": price,
      "riskPct": risk_fraction,
      "riskDollars": risk_dollars,
      "spendableAfterReserve": spendable,
      "atr": atr_val,
      "atrMultiple": atr_multiple,
      "stopDistance": stop_distance,
      "stopPrice": stop_price,
      "targetPrice": target_price,
      "rr": effective_rr,
      "rrBase": target_rr,
      "volRrMultiplier": vol_rr_multiplier,
      "dailyAtrPct": daily_atr_pct,
      "size": size,
      "notionalUsd": notional,
      "notionalUsdWithFee": notional_with_fee,
      "rawNotionalUsd": notional_unclipped,
      "tradesToday": trades_today,
      "maxTradesPerDay": cfg.trading.max_trades_per_symbol_per_day,
      "warnings": warnings,
      "feeRate": fee_rate,
    }


  # ── Futures trading — orders, stops & positions ─────────────────────────────────────────────────
  def _code_hold_refusal(fsym: str, pos: Dict[str, Any]) -> Dict[str, Any] | None:
    """A hand close of a position the CODE is holding (carry: to the funding settlement it was opened for; a
    time-held playbook: regime.PLAYBOOK_HOLD_MIN) is refused until the hold ends — the same hold, from the same
    lookup (position_context.trade_context), that already keeps the code's own trail and breakeven off it.

    2026-10-14: the model hand-closed carry trades INSIDE the carry hold 5 times (Sep 23-30) — 5 of 5 worse than
    holding, +0.77R taken vs +6.20R left to the system (-5.4R) — while its other early closes were mixed. Survival
    is untouched: the stop the model set is live on the exchange, and with NO live stop on the book the close always
    goes through. Any lookup failure lets the close through too (never trap a position)."""
    try:
      now = time.time()
      tc = _trade_context(memory, fsym, pos, now, funding_clock=getattr(ctx, "funding_clock", None)) or {}
      until = _to_float(tc.get("holdUntilTs"))
      if not until or until <= now:
        return None
      if not any(isinstance(o, dict) and str(o.get("symbol") or "").upper() == fsym.upper()
                 for o in (snapshot.futures_stop_orders or [])):
        return None
      kind = str(tc.get("holdKind") or "funding_carry")
      until_txt = time.strftime("%H:%M UTC", time.gmtime(until))
      why = ("the funding settlement this carry trade was opened for — closing before it forfeits the payment"
             if kind == "funding_carry" else
             "the end of the horizon this playbook's calls are measured over — its edge shows up there, not before")
      logger.info("CODE HOLD: refused a hand close of %s (%s hold, %.0fmin left, stop live)", fsym, kind, (until - now) / 60)
      return {
        "rejected": True,
        "reason": f"{fsym} is in a {kind} hold until {until_txt} ({(until - now) / 60:.0f}min): {why}. "
                  "Your stop is live on the exchange, so the loss stays capped; the code's own exits wait for the hold too.",
        "holdUntil": until_txt,
      }
    except Exception as exc:
      logger.debug("code-hold check failed for %s: %s", fsym, exc)
      return None

  async def _place_futures_market_order_impl(
    symbol: str,
    side: str,
    notional_usd: float,
    leverage: float = 1.0,
    size_override: float | None = None,
    confidence: float | None = None,
    rationale: str | None = None,
    stop: str | None = None,
    stop_price_type: str | None = None,
    stop_price: float | None = None,
    take_profit_price: float | None = None,
    stop_loss_price: float | None = None,
    reduce_only: bool | None = None,
    auto_protect: bool = True,
    *,
    trader: Dict[str, Any] | None = None,
  ) -> Dict[str, Any]:
    """Body of the place_futures_market_order tool (whose docstring is the model-facing one). ``trader`` is set
    only by code callers (a dual-run trader closing its OWN position, src/jev.py); it is checked for ownership
    and stamped on the close marker and the decision row, never a looser path."""
    _foreign_mk = _not_yours(symbol, trader)
    if _foreign_mk:
      return _foreign_mk
    spot_symbol = _resolve_allowed_spot_symbol(symbol, allowed_symbols)
    if not spot_symbol:
      spot_symbol = _repair_allowed_symbol(symbol)
    if not spot_symbol:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols), "requested": symbol}

    normalized_side = _normalize_futures_side(side)
    if normalized_side is None:
      return {"error": "Invalid futures side", "allowed": ["buy", "sell", "long", "short"]}
    side = normalized_side

    _pre_futures_symbol = _to_futures_symbol(spot_symbol)
    _pre_existing = next(
      (p for p in (snapshot.futures_positions or []) if p.get("symbol") == _pre_futures_symbol),
      None,
    )
    _pre_qty = _to_float((_pre_existing or {}).get("currentQty")) or 0.0
    if (_pre_qty > 0 and side == "sell") or (_pre_qty < 0 and side == "buy"):
      reduce_only = True
    reduce_only = bool(reduce_only)
    is_entry = not reduce_only
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if reduce_only and _pre_existing and _pre_qty:
      _held = _code_hold_refusal(_pre_futures_symbol, _pre_existing)
      if _held:
        return _held
    if is_entry:
      return {
        "rejected": True,
        "reason": "Futures market entries are disabled; new exposure must use an atomic bracketed limit order",
        "hint": "Wait for a non-marketable pullback/rally limit with TP and SL attached. Market orders are close/emergency-only.",
      }
    if is_entry and _pre_futures_symbol:
      existing_pending = _pending_entry_for(_pre_futures_symbol)
      if existing_pending:
        return {
          "rejected": True,
          "reason": f"Pending entry already exists for {spot_symbol}; cancel or let it fill/expire before another entry",
          "existingOrderId": existing_pending.get("id") or existing_pending.get("orderId"),
          "hint": "Never stack a market entry on top of a resting entry; the old order could fill later and double exposure.",
        }
    if is_entry and (take_profit_price is None or (stop_loss_price is None and stop_price is None)):
      return {
        "rejected": True,
        "reason": "Futures entries require both take-profit and stop-loss prices",
        "hint": "Define the complete bracket up front so risk and reward can be measured before exposure is opened.",
      }
    if is_entry:
      context_error = _entry_context_error(spot_symbol, confidence)
      if context_error:
        return {"rejected": True, "reason": context_error, "hint": "Analyze this symbol immediately before submitting an entry."}
    # Circuit breaker: block new entries when trading is restricted
    if is_entry and snapshot.trading_restricted:
      return {"rejected": True, "reason": f"Trading restricted (close-only mode): {snapshot.restriction_reason}", "hint": "Only reduce_only/close operations are allowed during circuit breaker activation."}

    # Post-loss cooldown: prevent revenge trading on same symbol
    if is_entry and cfg.trading.post_loss_cooldown_minutes > 0:
      last_loss_ts = memory.last_loss_time(spot_symbol)
      if last_loss_ts:
        elapsed_min = (int(time.time()) - last_loss_ts) / 60
        if elapsed_min < cfg.trading.post_loss_cooldown_minutes:
          remaining = int(cfg.trading.post_loss_cooldown_minutes - elapsed_min)
          return {"rejected": True, "reason": f"Post-loss cooldown active for {spot_symbol} ({remaining}min remaining)", "hint": "Prevents revenge trading after a stop-loss. Try a different symbol or wait for cooldown to expire."}

    # No-chase after a win: don't re-enter the same direction at a worse price than a recent profit-take.
    if is_entry and cfg.profit_protection.no_chase_enabled:
      win = memory.recent_win_close(spot_symbol, cfg.profit_protection.post_win_cooldown_minutes)
      ref_ticker = snapshot.tickers.get(spot_symbol)
      ref_px = float(ref_ticker.price) if ref_ticker else 0.0
      if win and win.get("exitPrice") and ref_px > 0 and should_block_chase(
        close_type=win.get("closeType") or "",
        exit_price=float(win["exitPrice"]),
        new_side=side,
        new_price=ref_px,
        buffer_pct=cfg.profit_protection.no_chase_buffer_pct,
      ):
        return {"rejected": True, "reason": f"No-chase: just took profit on {spot_symbol} near {float(win['exitPrice']):.6g}; not re-entering {side} at a worse price ({ref_px:.6g})", "hint": "You recently closed this in profit. Re-enter only on a genuine pullback (better than your exit) or after the post-win cooldown expires."}

    # Post-trade cooldown: minimum interval between trades on same symbol
    if is_entry and cfg.trading.min_trade_interval_minutes > 0:
      last_trade_ts = memory.last_trade_time(spot_symbol)
      if last_trade_ts:
        elapsed_min = (int(time.time()) - last_trade_ts) / 60
        if elapsed_min < cfg.trading.min_trade_interval_minutes:
          remaining = int(cfg.trading.min_trade_interval_minutes - elapsed_min)
          return {"rejected": True, "reason": f"Trade interval cooldown for {spot_symbol} ({remaining}min remaining)", "hint": f"Minimum {cfg.trading.min_trade_interval_minutes:.0f}min between trades on same symbol to prevent overtrading."}

    # Daily gate enforcement: block entries opposing the 1D trend (unless exhausted)
    if is_entry and spot_symbol in _daily_gate_state:
      gate = _daily_gate_state[spot_symbol]
      daily_bias = gate.get("daily_bias", "neutral")
      daily_bias_raw = gate.get("daily_bias_raw", daily_bias)
      daily_exhausted = gate.get("daily_exhausted", False)
      side_lower = (side or "").lower()
      if daily_exhausted and daily_bias_raw in ("bullish", "bearish"):
        is_continuation = (
          (daily_bias_raw == "bullish" and side_lower == "buy") or
          (daily_bias_raw == "bearish" and side_lower == "sell")
        )
        if is_continuation:
          if allow_trend_aligned_short(
            daily_exhausted=daily_exhausted, daily_bias_raw=daily_bias_raw, side=side_lower,
            bias_1h=gate.get("intraday_bias_1h", "neutral"), bias_15m=gate.get("intraday_bias_15m", "neutral"),
            confidence=confidence, cfg=cfg.regime,
          ):
            logger.info("TREND-SHORT ALLOWED: %s %s — exhausted-bearish daily but 1h/15m confirm downtrend resumption (conf=%.2f)", side_lower, spot_symbol, confidence or 0.0)
          else:
            logger.warning("ANTI-FOMO BLOCK: %s %s rejected — daily %s exhausted (RSI extreme)", side, spot_symbol, daily_bias_raw)
            return {"rejected": True, "reason": f"Daily exhaustion: {daily_bias_raw} trend overextended — no continuation entry", "hint": "Daily RSI is at an extreme. Wait for the pullback or trade counter-trend with a clear reversal signal."}
      if daily_bias != "neutral" and not daily_exhausted:
        opposing = (daily_bias == "bearish" and side_lower == "buy") or (daily_bias == "bullish" and side_lower == "sell")
        if opposing:
          if allow_reversal_long(
            daily_bias=daily_bias, side=side_lower,
            bias_1h=gate.get("intraday_bias_1h", "neutral"), bias_15m=gate.get("intraday_bias_15m", "neutral"),
            confidence=confidence, cfg=cfg.regime,
          ):
            logger.info("REVERSAL LONG ALLOWED: %s %s — bearish daily but 1h/15m confirm a turn (conf=%.2f)", side, spot_symbol, confidence or 0.0)
          elif allow_reversal_short(
            daily_bias=daily_bias, side=side_lower,
            bias_1h=gate.get("intraday_bias_1h", "neutral"), bias_15m=gate.get("intraday_bias_15m", "neutral"),
            confidence=confidence, cfg=cfg.regime,
          ):
            logger.info("REVERSAL SHORT ALLOWED: %s %s — bullish daily but 1h/15m confirm a roll-over (conf=%.2f)", side, spot_symbol, confidence or 0.0)
          else:
            logger.warning("DAILY GATE BLOCK: %s %s rejected — 1D trend is %s", side, spot_symbol, daily_bias)
            return {"rejected": True, "reason": f"Daily gate: 1D trend is {daily_bias} — {side} entry blocked", "daily_bias": daily_bias, "hint": "The 1D timeframe opposes this trade direction. Only trade WITH the daily trend, take a confirmed reversal (1h+15m turned against the daily, high confidence), or wait for it to turn neutral."}
      # 1h alignment: block entries when 1h bias opposes the proposed side (catches bounces in confirmed corrections)
      intraday_bias_1h = gate.get("intraday_bias_1h", "neutral")
      intraday_1h_opposes = (
        (intraday_bias_1h == "bearish" and side_lower == "buy") or
        (intraday_bias_1h == "bullish" and side_lower == "sell")
      )
      if intraday_1h_opposes:
        if resolve_gate_deadlock(
          daily_bias=daily_bias, daily_exhausted=daily_exhausted, side=side_lower,
          bias_1h=intraday_bias_1h, bias_15m=gate.get("intraday_bias_15m", "neutral"),
          confidence=confidence, cfg=cfg.regime,
        ):
          logger.info("DEADLOCK BREAK: %s %s — daily-aligned entry allowed past stalling 1h counter-bounce (daily=%s, 1h=%s, conf=%.2f)", side, spot_symbol, daily_bias, intraday_bias_1h, confidence or 0.0)
        else:
          logger.warning("1H ALIGN BLOCK: %s %s rejected — 1h bias %s opposes %s", side, spot_symbol, intraday_bias_1h, side_lower)
          return {"rejected": True, "reason": f"1h trend is {intraday_bias_1h} — {side_lower} entry blocked", "hint": "1h timeframe opposes this direction. The daily trend is in correction, not a healthy pullback. Do NOT enter against the 1h trajectory even when daily aligns."}
      # Timeframe-conflict gate: catches 15m vs higher-TF disagreement not already blocked by 1h alignment
      tf_conflict = gate.get("timeframe_conflict", False)
      intraday_bias_15m = gate.get("intraday_bias_15m", "neutral")
      if tf_conflict and intraday_bias_15m != "neutral":
        intraday_opposes = (
          (intraday_bias_15m == "bearish" and side_lower == "buy") or
          (intraday_bias_15m == "bullish" and side_lower == "sell")
        )
        if intraday_opposes:
          logger.warning("TF CONFLICT BLOCK: %s %s rejected — daily/intraday split, 15m %s opposes %s", side, spot_symbol, intraday_bias_15m, side_lower)
          return {"rejected": True, "reason": f"Timeframe conflict: 15m {intraday_bias_15m} opposes proposed {side_lower}", "hint": "Wait for 15m to align with the higher-TF bias, or pick a different symbol."}

    # Correlation gate: block alt LONGs while BTC's daily regime is bearish (alts are high-beta to
    # BTC; longing them into a BTC downtrend is the RE-USDT failure mode).
    if is_entry and _alt_long_is_blocked(spot_symbol, side, confidence):
      logger.warning("CORRELATION GATE BLOCK: long %s rejected — BTC daily regime is bearish", spot_symbol)
      return {"rejected": True, "reason": f"Correlation gate: BTC daily regime is bearish — long on alt {spot_symbol} blocked", "hint": "Alts are high-beta to BTC; do NOT long an altcoin while BTC's daily trend is down. Trade a trend-aligned short, wait for BTC's daily to turn, or trade a major instead."}

    _move_24h_fm = _extreme_24h_move(spot_symbol) if is_entry else None
    if _move_24h_fm is not None:
      return {
        "rejected": True,
        "reason": f"24h move {_move_24h_fm:+.2f}% exceeds {cfg.trading.max_24h_volatility_pct:.1f}% safety cap",
        "hint": "The move is already extreme. Rotate to the next screened liquid contract instead of chasing it.",
      }

    # Symbol bench: a symbol that keeps losing is quarantined until its cooldown lifts —
    # stops the re-take-the-same-losing-trade loop (4 straight ETH short stop-outs, Jul 1-2).
    if is_entry:
      _bench_until = _edge_state()["bench"].get(spot_symbol, 0)
      if _bench_until > int(time.time()):
        _bench_hours = (_bench_until - int(time.time())) / 3600.0
        logger.warning("SYMBOL BENCH BLOCK: %s %s rejected — repeated recent losses, benched %.1fh more", side, spot_symbol, _bench_hours)
        return {"rejected": True, "reason": f"Symbol benched: {spot_symbol} lost repeatedly in its recent closes — no entries for {_bench_hours:.1f}h more", "symbol": spot_symbol, "hint": "This symbol keeps stopping out; the setup that looks compliant is not working in the current tape. Trade a different symbol or stand aside — the bench lifts automatically."}

    # Volatility scale (hard risk adjustment, linear): a high-ATR name gets a wider stop that the
    # risk budget already sizes down, so squaring the penalty double-counted it and made the market's
    # strongest movers untradeable at meaningful size exactly when trending. Keep a gentle linear
    # taper past the soft cap plus a data-quality hard ceiling (price-scale discontinuity).
    _vol_scale_fm = 1.0
    if is_entry and spot_symbol in _daily_gate_state:
      gate = _daily_gate_state[spot_symbol]
      daily_atr_pct = gate.get("daily_atr_pct")
      if daily_atr_pct is not None and daily_atr_pct > cfg.trading.max_atr_pct_for_entry:
        hard_limit = cfg.trading.max_atr_pct_for_entry * 1.5
        if daily_atr_pct > hard_limit:
          logger.warning("VOLATILITY BLOCK: %s rejected — ATR=%.2f%% exceeds hard limit %.2f%%", spot_symbol, daily_atr_pct, hard_limit)
          _quarantine_symbol(spot_symbol, f"daily ATR {daily_atr_pct:.2f}% exceeds {hard_limit:.2f}% hard limit")
          return {"rejected": True, "reason": f"Extreme volatility: ATR={daily_atr_pct:.2f}% > {hard_limit:.1f}% hard limit", "hint": "Wait for volatility to settle before entering."}
        _vol_scale_fm = max(0.50, cfg.trading.max_atr_pct_for_entry / daily_atr_pct)
        logger.info("VOLATILITY SOFT GATE: futures %s ATR=%.2f%% — scaling position to %.0f%%", spot_symbol, daily_atr_pct, _vol_scale_fm * 100)

    _g_fm = _daily_gate_state.get(spot_symbol, {})
    _atr_scale_fm = _vol_scale_fm
    # Confidence enforcement: reject entries below the (regime-adjusted) minimum confidence
    _eff_min_fm = effective_min_confidence(cfg.trading.min_confidence, _g_fm.get("daily_bias", "neutral"), _g_fm.get("daily_exhausted", False), cfg.regime)
    if is_entry and confidence is not None and confidence < _eff_min_fm:
      return {"rejected": True, "reason": f"Confidence {confidence:.2f} below regime-adjusted minimum {_eff_min_fm:.2f}", "hint": "Only enter with sufficient conviction; the bar is raised in a bearish/exhausted regime. Analyze another coin or wait for a better setup."}

    # Soft size factors combine by their WORST single signal (regime.combined_size_factor), not by a
    # product — independent caution reads no longer compound a 1% risk budget into fee-dust.
    if is_entry:
      _soft_fm = [regime_size_factor(_g_fm.get("daily_bias", "neutral"), _g_fm.get("daily_exhausted", False), cfg.regime)]
      if _relative_strength_exception(spot_symbol, side, confidence):
        _soft_fm.append(cfg.regime.relative_strength_size_factor)
        logger.info("RELATIVE-STRENGTH LONG: %s allowed against bearish BTC", spot_symbol)
      if confidence is not None:
        _soft_fm.append(conviction_size_factor(confidence, _eff_min_fm, cfg.regime))
      _soft_fm.append(_edge_state()["size_factor"])                     # loss-streak
      _soft_fm.append(_expectancy_entry_factor(spot_symbol, side))       # direction/symbol expectancy
      _quality_fm = combined_size_factor(_soft_fm, floor=cfg.trading.size_quality_floor)
      _atr_scale_fm = _vol_scale_fm * _quality_fm
      logger.info("SIZE FACTORS: futures %s vol=%.2f quality=%.2f (soft=%s floor=%.2f) → %.0f%%",
                  spot_symbol, _vol_scale_fm, _quality_fm, [round(f, 2) for f in _soft_fm], cfg.trading.size_quality_floor, _atr_scale_fm * 100)

    # Anti-stacking: block add-on entries when existing position is losing
    if is_entry and snapshot.futures_positions:
      futures_symbol_check = _to_futures_symbol(spot_symbol)
      if futures_symbol_check:
        existing = next((p for p in snapshot.futures_positions if p.get("symbol") == futures_symbol_check), None)
        if existing:
          unrealized = _to_float(existing.get("unrealisedPnl")) or _to_float(existing.get("unrealizedPnl")) or 0
          pos_qty = _to_float(existing.get("currentQty")) or 0
          same_direction = (pos_qty > 0 and (side or "").lower() == "buy") or (pos_qty < 0 and (side or "").lower() == "sell")
          if same_direction and unrealized < 0:
            logger.warning("ANTI-STACKING: %s %s add-on rejected — existing position unrealizedPnl=%.4f", side, spot_symbol, unrealized)
            return {"rejected": True, "reason": f"Cannot add to losing {spot_symbol} position (unrealizedPnl={unrealized:.4f})", "hint": "Do NOT add to losing positions. Wait for the position to recover or close it first, then trade a different symbol."}
          # Anti-FOMO stacking: block adds when daily is exhausted in same direction (any PnL)
          if same_direction and spot_symbol in _daily_gate_state:
            stack_gate = _daily_gate_state[spot_symbol]
            if stack_gate.get("daily_exhausted", False):
              stack_bias_raw = stack_gate.get("daily_bias_raw", "neutral")
              chasing_top = (stack_bias_raw == "bullish" and pos_qty > 0) or (stack_bias_raw == "bearish" and pos_qty < 0)
              if chasing_top:
                logger.warning("ANTI-FOMO STACKING: %s %s add-on rejected — daily %s exhausted", side, spot_symbol, stack_bias_raw)
                return {"rejected": True, "reason": f"No adds when daily {stack_bias_raw} is exhausted (RSI extreme)", "hint": "Protect the existing position with TP/SL; do not chase the top/bottom."}

    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"paper": True, "reason": "Futures disabled in config"}
    try:
      notional_input = float(notional_usd or 0) * _atr_scale_fm
      lev_requested = float(leverage or 0)
    except (TypeError, ValueError):
      return {"error": "Invalid notional or leverage"}
    if notional_input <= 0 or lev_requested <= 0:
      return {"error": "Invalid notional or leverage"}
    rationale_norm = (rationale or "").lower() if rationale else ""
    trades_today = memory.trades_today(spot_symbol)
    if is_entry and trades_today >= cfg.trading.max_trades_per_symbol_per_day:
      return {
        "rejected": True,
        "reason": "Daily trade cap reached",
        "tradesToday": trades_today,
        "limit": cfg.trading.max_trades_per_symbol_per_day,
      }
    if is_entry and cfg.trading.sentiment_filter_enabled:
      latest_sent = memory.latest_sentiment(symbol)
      day_key = int(time.time() // 86400)
      if not latest_sent or latest_sent.get("day") != day_key:
        return {"rejected": True, "reason": "Sentiment missing for today", "minScore": cfg.trading.sentiment_min_score}
      if latest_sent.get("score", 0) < cfg.trading.sentiment_min_score:
        return {
          "rejected": True,
          "reason": "Sentiment below threshold",
          "score": latest_sent.get("score"),
          "minScore": cfg.trading.sentiment_min_score,
        }

    futures_symbol = _to_futures_symbol(spot_symbol)
    if not futures_symbol:
      return {"error": "Invalid symbol for futures", "symbol": spot_symbol}

    contract = _get_contract_spec(futures_symbol)
    if not contract:
      return {"error": "Futures contract spec unavailable", "futuresSymbol": futures_symbol}

    # New-listing guard: skip freshly-listed, thin, ultra-volatile contracts (the RE-USDT trap).
    if is_entry and cfg.trading.min_futures_listing_age_days > 0:
      _first_open = _to_float(contract.get("firstOpenDate"))
      _first_open_s = _first_open / 1000.0 if _first_open > 1e12 else _first_open
      if _first_open_s > 0:
        _age_days = (time.time() - _first_open_s) / 86400.0
        if _age_days < cfg.trading.min_futures_listing_age_days:
          logger.warning("NEW-LISTING BLOCK: %s rejected — contract age %.1fd < %.1fd minimum", futures_symbol, _age_days, cfg.trading.min_futures_listing_age_days)
          return {"rejected": True, "reason": f"New-listing guard: {futures_symbol} is {_age_days:.1f}d old (< {cfg.trading.min_futures_listing_age_days:.0f}d minimum)", "hint": "Freshly-listed perps are thin and ultra-volatile (this is how RE-USDT blew up). Wait for a real price history, or trade an established contract."}

    multiplier = _to_float(contract.get("multiplier"))
    if multiplier <= 0:
      return {"error": "Invalid contract multiplier", "contract": contract}
    live_close_position = None
    if reduce_only:
      try:
        live_close_position = kucoin_futures.get_position(futures_symbol)
      except Exception as exc:
        return {"rejected": True, "reason": f"Unable to verify live position before close: {exc}"}
      live_qty = _to_float((live_close_position or {}).get("currentQty")) or 0.0
      correct_exit_side = (live_qty > 0 and side == "sell") or (live_qty < 0 and side == "buy")
      if not live_qty or not correct_exit_side:
        return {"rejected": True, "reason": "No live position exists in the direction this reduce-only order would close"}
    if is_entry:
      price = _live_entry_price(spot_symbol)
    else:
      price = _to_float((live_close_position or {}).get("markPrice"))
      if price <= 0:
        try:
          price = _to_float((kucoin_futures.get_mark_price(futures_symbol) or {}).get("value"))
        except Exception:
          price = 0.0
      if price <= 0 and spot_symbol in snapshot.tickers:
        price = _to_float(snapshot.tickers[spot_symbol].price)
    if price is None or price <= 0:
      return {"error": "Invalid or missing live price"}

    # Noise floor on the bracket — applied before the add-on/risk/RR chain so every downstream
    # calculation prices the stop the trade will actually rest on. The target travels with the stop so
    # widening risk cannot turn into an RR rejection (see regime.scale_target_to_widened_stop).
    _stop_floor_fm: Dict[str, Any] = {"applied": False, "reason": "not an entry"}
    if is_entry:
      _floor_src = _to_float(stop_loss_price)
      if _floor_src is None:
        _floor_src = _to_float(stop_price)
      if _floor_src is not None and _floor_src > 0:
        _floored, _scaled_tp, _stop_floor_fm = _floor_bracket_to_noise(
          spot_symbol, side, price, _floor_src, take_profit_price, context="futures market",
        )
        if _stop_floor_fm.get("applied"):
          if _to_float(stop_loss_price) is not None:
            stop_loss_price = _floored
          else:
            stop_price = _floored
          if take_profit_price is not None:
            take_profit_price = _scaled_tp

    existing_risk_usd = 0.0
    existing_notional_usd = 0.0
    if is_entry:
      proposed_stop = _to_float(stop_loss_price) or _to_float(stop_price)
      add_on = _add_on_state(futures_symbol, side, proposed_stop, multiplier, price)
      if add_on.get("error"):
        return {"rejected": True, "reason": add_on["error"]}
      existing_risk_usd = float(add_on.get("existingRiskUsd") or 0.0)
      existing_notional_usd = float(add_on.get("existingNotionalUsd") or 0.0)
      _conc_scale = concentration_scale(
        notional_input, snapshot.total_usdt, cfg.trading.max_position_equity_pct,
        existing_notional_usd=existing_notional_usd,
      )
      if _conc_scale < 1.0:
        logger.info("PROJECTED CONCENTRATION CAP: futures %s new notional %.2f → %.2f (existing %.2f)",
                    spot_symbol, notional_input, notional_input * _conc_scale, existing_notional_usd)
        notional_input *= _conc_scale
      if notional_input <= 0:
        return {"rejected": True, "reason": "Projected same-symbol concentration cap leaves no room for another entry"}

    # Risk is defined by the bracket, not notional or leverage. Size TO the risk budget (constant
    # dollar risk per trade), then still apply the cap below as a belt-and-braces guard.
    _risk_stop_fm = _to_float(stop_loss_price) or _to_float(stop_price)
    if is_entry:
      _target_fm = _risk_targeted_notional(
        spot_symbol, price, _risk_stop_fm, _atr_scale_fm, notional_input, context="futures",
      )
      # The risk target sets the bet size, but it must never re-inflate a position the blast-radius
      # cap already shrank, so keep the smaller of the two when that cap bound.
      notional_input = min(_target_fm, notional_input) if _conc_scale < 1.0 else _target_fm
    _risk_scale_fm = bracket_risk_scale(
      entry=price,
      stop_loss=_risk_stop_fm,
      notional_usd=notional_input,
      equity_usd=max(0.0, snapshot.total_usdt - existing_risk_usd / max(cfg.trading.risk_per_trade_pct, 1e-9)),
      risk_fraction=_effective_risk_fraction(),
    ) if is_entry else 1.0
    if _risk_scale_fm < 1.0:
      logger.info("RISK-BUDGET CAP: futures %s notional %.2f → %.2f (risk <= %.2f%% equity)",
                  spot_symbol, notional_input, notional_input * _risk_scale_fm, _effective_risk_fraction() * 100)
      notional_input *= _risk_scale_fm

    lot_size = int(contract.get("lotSize") or 1)
    max_order_qty = contract.get("maxOrderQty")
    contract_max_leverage = _to_float(contract.get("maxLeverage")) or None
    fee_rate = _to_float(contract.get("takerFeeRate")) or fees.get("futures_taker", 0.0006)
    slippage_rate = _slippage_rate()
    leverage_caps = [
      c for c in (
        snapshot.max_leverage,
        cfg.trading.max_leverage,
        contract_max_leverage,
      )
      if c and c > 0
    ]
    if is_entry and cfg.trading.max_entry_leverage > 0:
      leverage_caps.append(cfg.trading.max_entry_leverage)
    max_leverage_cap = min(leverage_caps) if leverage_caps else 3.0
    lev = min(max(1.0, lev_requested), max_leverage_cap)
    leverage_clamped = lev < lev_requested - 1e-9
    if leverage_clamped and is_entry:
      logger.info("Entry leverage capped: requested %.1fx → applied %.1fx (max_entry_leverage=%.1f)", lev_requested, lev, cfg.trading.max_entry_leverage)

    try:
      safe_size = notional_input / price
      base_size = min(float(size_override), safe_size) if size_override is not None else safe_size
    except (TypeError, ValueError):
      return {"error": "Invalid size_override"}
    if base_size <= 0:
      return {"error": "Computed size is zero"}
    
    # Check if this is a closing/reducing trade and validate profit
    closing_pnl = None
    closing_roi = None
    is_closing_trade = False
    existing_pos = live_close_position or next((p for p in snapshot.futures_positions if p.get("symbol") == futures_symbol), None)
    if existing_pos:
      try:
        pos_qty = float(existing_pos.get("currentQty") or 0)
        pos_entry = float(existing_pos.get("avgEntryPrice") or 0)
        
        # Determine if we are closing (opposite side or reduceOnly)
        is_long = pos_qty > 0
        is_short = pos_qty < 0
        is_closing = False
        
        if reduce_only:
          is_closing = True
        elif is_long and side == "sell":
          is_closing = True
        elif is_short and side == "buy":
          is_closing = True
          
        is_closing_trade = is_closing
        if is_closing and pos_entry > 0:
          # Calculate estimated PnL on the portion being closed
          # Note: base_size is the amount we are TENTATIVELY sending
          # We should clip it to position size to be accurate about what's being closed
          close_size = min(abs(pos_qty), base_size)
          
          if close_size > 0:
            # Entry value = size * entry
            # Exit value = size * price
            # Long PnL = (Exit - Entry)
            # Short PnL = (Entry - Exit)
            
            if is_long:
              raw_pnl = (price - pos_entry) * close_size
            else:
              raw_pnl = (pos_entry - price) * close_size
              
            # Deduct fees on both entry and exit for accurate net PnL.
            entry_fee = pos_entry * close_size * (fee_rate + slippage_rate)
            exit_fee = price * close_size * (fee_rate + slippage_rate)
            net_pnl = raw_pnl - entry_fee - exit_fee
            
            entry_value = pos_entry * close_size
            roi_pct = 0.0
            if entry_value > 0:
              roi_pct = net_pnl / entry_value
            
            closing_pnl = net_pnl
            closing_roi = roi_pct
              
            # Re-check allow_loss rationale
            rationale_norm = (rationale or "").lower() if rationale else ""
            allow_loss_keyword = any(term in rationale_norm for term in ("stop loss", "cut loss", "emergency", "liquidate", "portfolio review", "close position", "rebalance", "force sell", "force-sell", "supervisor"))
            
            min_profit_usd = cfg.trading.min_net_profit_usd
            min_roi = cfg.trading.min_profit_roi_pct
            
            # For closing trades: allow any non-negative PnL. Only block actual losses without explicit keyword.
            if net_pnl < 0 and not reduce_only and not allow_loss_keyword:
               return {
                "rejected": True,
                "reason": f"Closing at a loss (expected PnL ${net_pnl:.4f}); include 'stop loss' or 'cut loss' in rationale to allow",
                "expectedPnl": net_pnl,
                "expectedRoi": roi_pct,
                "minProfitUsd": min_profit_usd,
                "minRoiPct": min_roi,
                "entryPrice": pos_entry,
                "currentPrice": price,
                "closeSize": close_size,
                "hint": "Retry with 'cut loss' or 'stop loss' in rationale to allow closing at a loss.",
               }
            logger.info("Closing Futures %s - Expected PnL: %.4f USD (ROI: %.2f%%)", futures_symbol, net_pnl, roi_pct * 100)

      except Exception as exc:
        logger.warning("Failed to calc closing PnL for %s: %s", futures_symbol, exc)

    contracts_raw = base_size / multiplier
    lot = max(1, lot_size)
    if is_entry:
      _min_notional_fm = lot * multiplier * price
      contracts, _min_lot_floored = entry_contracts_at_least_one_lot(contracts_raw, lot)
      if _min_lot_floored:
        logger.info(
          "MIN LOT FLOOR: futures market %s sized budget %.2f buys less than one lot (%.2f) — "
          "testing one lot against the hard risk budget",
          futures_symbol, notional_input, _min_notional_fm,
        )
      contracts = _risk_capped_contracts(
        contracts, lot, multiplier, price, _risk_stop_fm, existing_risk_usd=existing_risk_usd,
      )
      if contracts < lot:
        return {
          "rejected": True,
          "reason": "Contract minimum exceeds the configured per-trade risk budget",
          "riskBudgetUsd": snapshot.total_usdt * _effective_risk_fraction(),
          "minNotionalUsd": _min_notional_fm,
        }
      contracts = _heat_capped_contracts(contracts, lot, multiplier, price, _risk_stop_fm)
      if contracts < lot:
        return {
          "rejected": True,
          "reason": "Portfolio heat limit reached; no risk budget remains for another entry",
          "maxPortfolioHeatPct": cfg.circuit_breaker.max_portfolio_heat_pct,
          "currentRiskUsd": _existing_futures_risk_usd(),
        }
      contracts = _concentration_capped_contracts(
        contracts, lot, multiplier, price, existing_notional_usd,
      )
      if contracts < lot:
        return {"rejected": True, "reason": "Contract minimum exceeds remaining same-symbol concentration budget"}
    else:
      # A close rounds UP, so a residual smaller than a lot still gets flattened rather than stranded.
      contracts = int(math.ceil(contracts_raw / lot) * lot)
      live_contracts = abs(int(_to_float((live_close_position or {}).get("currentQty")) or 0.0))
      max_close_contracts = int(math.floor(live_contracts / lot) * lot)
      contracts = min(contracts, max_close_contracts)
      if contracts < lot:
        return {"rejected": True, "reason": "No reducible live contracts remain"}
    actual_notional = contracts * multiplier * price
    min_notional = lot * multiplier * price
    if actual_notional < min_notional:
      return {
        "rejected": True,
        "reason": "Below contract minimum notional",
        "minNotionalUsd": min_notional,
        "requestedNotionalUsd": notional_input,
      }
    if max_order_qty and isinstance(max_order_qty, (int, float)) and contracts > max_order_qty:
      return {"rejected": True, "reason": "Exceeds max order size", "maxContracts": max_order_qty, "contracts": contracts}
    notional = actual_notional
    if is_entry and notional > snapshot.max_position_usd:
      return {
        "rejected": True,
        "reason": "Exceeds max notional cap",
        "cap": snapshot.max_position_usd,
        "notional": notional,
        "maxLeverage": max_leverage_cap,
      }
    # Prefer live contract fee if available.
    notional_with_fee = notional * (1 + fee_rate + slippage_rate)
    def _as_price(val: Any) -> float | None:
      try:
        p = float(val)
        return p if p > 0 else None
      except Exception:
        return None

    tp_val = _as_price(take_profit_price)
    sl_val = _as_price(stop_loss_price)
    trigger_stop_val = _as_price(stop_price)
    min_edge_pct = max(0.003, 5 * (fee_rate + slippage_rate))  # at least 0.3% or 5x friction cost
    if not reduce_only:
      edge_candidates = [
        abs(tp_val - price) / price if tp_val else None,
        abs(sl_val - price) / price if sl_val else None,
        abs(trigger_stop_val - price) / price if trigger_stop_val else None,
      ]
      edge_candidates = [c for c in edge_candidates if c is not None]
      if edge_candidates:
        min_edge_found = min(edge_candidates)
        if min_edge_found < min_edge_pct:
          min_tp = price * (1 + min_edge_pct) if side == "buy" else price * (1 - min_edge_pct)
          min_sl = price * (1 - min_edge_pct) if side == "buy" else price * (1 + min_edge_pct)
          return {
            "rejected": True,
            "reason": "TP/SL distance too tight relative to fees",
            "minEdgePct": min_edge_pct,
            "edgePct": min_edge_found,
            "price": price,
            "takeProfit": tp_val,
            "stopLoss": sl_val or trigger_stop_val,
            "feeRate": fee_rate,
            "hint": f"Widen TP to at least {min_tp:.2f} and SL to at least {min_sl:.2f} (>{min_edge_pct*100:.2f}% from entry), then retry.",
          }
      # Reward:risk floor — don't take entries that risk more than they aim to make. Futures had no
      # RR check (only spot did), which is why losses ran ~4x the wins. Enforced when TP+SL are both set.
      _rr_stop_fm = sl_val or trigger_stop_val
      if cfg.trading.min_futures_rr > 0 and tp_val and _rr_stop_fm:
        # Keep the admission target structural.  Weak realized performance is handled by
        # reducing capital at risk, not by pushing the take-profit farther away and making
        # it less reachable.
        _req_rr_fm = cfg.trading.min_futures_rr
        _rr_fm = reward_risk_ratio(side, price, tp_val, _rr_stop_fm)
        if _rr_fm is None:
          logger.warning("RR BLOCK: futures %s %s rejected — TP/SL on the wrong side of entry", side, spot_symbol)
          return {"rejected": True, "reason": "TP/SL on the wrong side of entry — cannot form a valid bracket", "price": price, "takeProfit": tp_val, "stopLoss": _rr_stop_fm, "hint": "For a long, TP must be above and SL below entry; reverse for a short."}
        _net_rr_fm = net_reward_risk_ratio(
          side, price, tp_val, _rr_stop_fm,
          fee_rate=fee_rate, slippage_rate=slippage_rate,
        )
        if _net_rr_fm is None or _net_rr_fm < _req_rr_fm:
          logger.warning(
            "NET RR BLOCK: futures %s %s rejected — net reward:risk %.2f (gross %.2f) < %.2f",
            side, spot_symbol, _net_rr_fm or 0.0, _rr_fm, _req_rr_fm,
          )
          return {
            "rejected": True,
            "reason": f"Net reward:risk {(_net_rr_fm or 0.0):.2f} after costs below minimum {_req_rr_fm:.2f}",
            "rr": _rr_fm, "netRr": _net_rr_fm, "minRr": _req_rr_fm,
            "price": price, "takeProfit": tp_val, "stopLoss": _rr_stop_fm,
            "hint": "Use the true structural target and invalidation, then skip the setup if their post-cost payoff is insufficient; do not distort the stop to pass the gate.",
          }
    base_size = contracts * multiplier
    expected_tp_pnl = None
    if tp_val and base_size > 0:
      if side == "buy":
        expected_tp_pnl = (tp_val * (1 - fee_rate - slippage_rate) - price * (1 + fee_rate + slippage_rate)) * base_size
      else:
        expected_tp_pnl = (price * (1 - fee_rate - slippage_rate) - tp_val * (1 + fee_rate + slippage_rate)) * base_size
    
    rationale_norm = (rationale or "").lower() if rationale else ""
    allow_loss = reduce_only or any(term in rationale_norm for term in ("stop loss", "cut loss", "emergency", "liquidate", "portfolio review", "close position", "rebalance", "force sell", "force-sell", "supervisor"))
    
    min_profit_usd = cfg.trading.min_net_profit_usd
    min_roi = cfg.trading.min_profit_roi_pct
    futures_entry_cost = price * base_size * (1 + fee_rate + slippage_rate)
    expected_tp_roi = expected_tp_pnl / futures_entry_cost if expected_tp_pnl is not None and futures_entry_cost > 0 else None

    if expected_tp_pnl is not None and expected_tp_pnl < min_profit_usd and (expected_tp_roi is None or expected_tp_roi < min_roi) and not allow_loss:
      return {
        "rejected": True,
        "reason": f"Take-profit too close; requires at least ${min_profit_usd:.2f} net profit or {min_roi*100:.2f}% ROI (after slippage)",
        "expectedTpPnl": expected_tp_pnl,
        "expectedTpRoi": expected_tp_roi,
        "minProfitUsd": min_profit_usd,
        "minRoiPct": min_roi,
        "size": base_size,
        "price": price,
        "tp": tp_val,
        "feeRate": fee_rate,
        "slippageRate": slippage_rate,
        "hint": f"Rebuild TP/SL from valid structural levels that clear {min_edge_pct*100:.2f}% after costs, or skip the setup. Never increase risk merely to pass this gate.",
      }

    protection_stop_val = sl_val or trigger_stop_val
    protection_tp_val = tp_val
    protection_price_type = (stop_price_type or "MP").upper() if (stop_price_type or "").upper() in {"TP", "MP", "IP"} else "MP"
    # Ensure required margin is funded; auto-transfer from spot if futures are empty.
    spot_accounts = [] if reduce_only else kucoin.get_accounts()
    spot_balance_map: Dict[str, float] = {}
    for bal in spot_accounts:
      spot_balance_map[bal.currency] = spot_balance_map.get(bal.currency, 0.0) + float(bal.available or 0)

    futures_overview: Dict[str, Any] | None = None
    futures_available = 0.0
    margin_mode: str | None = None
    try:
      position_info = kucoin_futures.get_position(futures_symbol)
      if isinstance(position_info, dict) and "crossMode" in position_info:
        margin_mode = "cross" if position_info.get("crossMode") else "isolated"
    except Exception as exc:
      logger.warning("Futures position lookup failed; margin mode unknown: %s", exc)
    # Honor the configured margin mode (default cross); "auto" preserves the existing position's mode.
    if _futures_margin_mode in ("cross", "isolated"):
      margin_mode = _futures_margin_mode
    elif margin_mode is None:
      margin_mode = "cross"
    if kucoin_futures:
      try:
        futures_overview = kucoin_futures.get_account_overview()
        futures_available = _to_float(futures_overview.get("availableBalance"))
      except Exception as exc:
        logger.warning("Futures overview unavailable: %s", exc)

    margin_needed = 0.0 if reduce_only else notional / lev
    fee_allowance = 0.0 if reduce_only else notional * (fee_rate + slippage_rate)
    buffer = 0.0 if reduce_only else max(1.0, margin_needed * 0.01)
    required_futures_balance = margin_needed + fee_allowance + buffer

    transfer_used: dict[str, Any] | None = None
    if not snapshot.paper_trading and futures_available < required_futures_balance:
      need = required_futures_balance - futures_available
      
      # Try pulling from Financial (Earn) account first
      financial_available = 0.0
      if snapshot.financial_accounts:
        financial_totals = _aggregate_account_totals(snapshot.financial_accounts)
        financial_available = financial_totals.get("USDT", {}).get("available", 0.0)
      
      if financial_available > 0:
        financial_reserve = financial_available * 0.10
        financial_spendable = max(0.0, financial_available - financial_reserve)
        transfer_amt = min(need, financial_spendable)
        if transfer_amt > 0:
          try:
            transfer_used = kucoin.transfer_funds(
              currency="USDT",
              amount=transfer_amt,
              from_account="financial",
              to_account="contract",
            )
            futures_available += transfer_amt
            need = max(0, required_futures_balance - futures_available)
          except Exception as exc:
            logger.warning("Financial->futures transfer failed: %s", exc)

      # If still need more, try pulling from Spot (Trade) account
      if need > 0:
        spot_usdt = spot_balance_map.get("USDT", 0.0)
        spot_reserve = spot_usdt * 0.10
        spot_spendable = max(0.0, spot_usdt - spot_reserve)
        transfer_amt = min(spot_spendable, need)
        if transfer_amt > 0:
          try:
            transfer_used = kucoin.transfer_funds(
              currency="USDT",
              amount=transfer_amt,
              from_account="trade",
              to_account="contract",
            )
            futures_available += transfer_amt
          except Exception as exc:
            logger.warning("Spot->futures transfer failed: %s", exc)

      # Re-check actual futures balance after transfers.
      if transfer_used and kucoin_futures:
        try:
          post_overview = kucoin_futures.get_account_overview()
          futures_available = _to_float(post_overview.get("availableBalance"))
        except Exception as exc:
          logger.warning("Post-transfer futures balance check failed: %s", exc)
    if required_futures_balance > futures_available and not snapshot.paper_trading:
      spot_usdt_available = spot_balance_map.get("USDT", 0.0)
      shortfall = required_futures_balance - futures_available
      return {
        "rejected": True,
        "reason": "Insufficient futures margin after transfer attempt",
        "requiredBalance": required_futures_balance,
        "available": futures_available,
        "spotAvailable": spot_usdt_available,
        "transferAttempt": transfer_used,
        "hint": f"Need {shortfall:.2f} more USDT in futures. Reduce requested notional or skip; do not increase leverage merely to pass a margin check.",
      }

    def _build_order(mode: str | None) -> KucoinFuturesOrderRequest:
      # KuCoin docs show uppercase margin modes; include autoDeposit for isolated.
      mode_norm = None
      auto_deposit = None
      if mode:
        mode_norm = mode.upper()
        if mode_norm == "ISOLATED":
          auto_deposit = False
      return KucoinFuturesOrderRequest(
        symbol=futures_symbol,
        side="buy" if side == "buy" else "sell",
        type="market",
        leverage=str(int(lev)),
        size=str(contracts),  # Kucoin futures expects integer contract size (contracts)
        clientOid=str(uuid.uuid4()),
        marginMode=mode_norm,
        autoDeposit=auto_deposit,
        reduceOnly=reduce_only,
      )

    async def _create_futures_bracket() -> Dict[str, Any]:
      if reduce_only or is_closing_trade or not auto_protect:
        return {}
      bracket: Dict[str, Any] = {}
      exit_side = "sell" if side == "buy" else "buy"
      size_for_exit = contracts * multiplier
      if protection_stop_val:
        bracket["stopLoss"] = await _place_futures_stop_order_impl(
          symbol=spot_symbol,
          side=exit_side,
          leverage=lev,
          size=size_for_exit,
          stop_price=protection_stop_val,
          stop="down" if side == "buy" else "up",
          stop_price_type=protection_price_type,
          reduce_only=True,
          close_order=True,
          order_type="market",
          client_oid=f"{futures_symbol.lower()}-sl-{uuid.uuid4().hex[:12]}",
        )
      if protection_tp_val:
        bracket["takeProfit"] = await _place_futures_stop_order_impl(
          symbol=spot_symbol,
          side=exit_side,
          leverage=lev,
          size=size_for_exit,
          stop_price=protection_tp_val,
          stop="up" if side == "buy" else "down",
          stop_price_type=protection_price_type,
          reduce_only=True,
          close_order=True,
          order_type="market",
          client_oid=f"{futures_symbol.lower()}-tp-{uuid.uuid4().hex[:12]}",
        )
      return bracket

    if snapshot.paper_trading:
      order_req = _build_order(margin_mode)
      record = memory.record_trade(symbol, side, notional, paper=True, price=price, size=contracts * multiplier, venue="futures")
      decision = None
      if confidence is not None:
        decision = memory.log_decision(
          symbol,
        f"futures_{side}",
        float(confidence),
        rationale or "paper trade",
        pnl=None,
        paper=True,
        trader=_trader_name(trader),
      )
      return_val = {
        "paper": True,
        "orderRequest": order_req.__dict__,
        "tradeRecord": record,
        "decisionLog": decision,
        "rationale": rationale,
        "feeRate": fee_rate,
        "notionalWithFee": notional_with_fee,
        "futuresSymbol": futures_symbol,
        "contracts": contracts,
        "contractSpec": {"multiplier": multiplier, "lotSize": lot_size},
        "appliedLeverage": lev,
        "leverageClampedFrom": lev_requested if leverage_clamped else None,
        "maxLeverageCap": max_leverage_cap,
      }
      bracket = await _create_futures_bracket()
      if bracket:
        return_val["bracket"] = bracket
      if closing_pnl is not None:
        return_val["closingPnl"] = closing_pnl
        return_val["closingRoi"] = closing_roi
      return return_val

    attempts: list[Dict[str, Any]] = []
    order_req = _build_order(margin_mode)
    if not reduce_only:
      try:
        kucoin_futures.set_margin_mode(futures_symbol, (margin_mode or "cross"))
      except Exception as exc:
        logger.warning("set_margin_mode failed (continuing): %s", exc)
      _apply_cross_leverage(futures_symbol, lev, margin_mode)
    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        res = kucoin_futures.place_order(order_req).__dict__
      if reduce_only:
        # This is the MODEL closing a position. ProtectionManager places its own closes directly and
        # never passes through here, so this is the only reliable place to tell the two apart.
        memory.note_agent_close(spot_symbol, trader=_trader_name(trader))
      record = memory.record_trade(spot_symbol, side, notional, paper=False, price=price, size=contracts * multiplier, venue="futures")
      res["tradeRecord"] = record
      if confidence is not None:
        res["decisionLog"] = memory.log_decision(
          spot_symbol,
          f"futures_{side}",
          float(confidence),
          rationale or "live trade",
          pnl=None,
          paper=False,
          trader=_trader_name(trader),
        )
      res["rationale"] = rationale
      res["feeRate"] = fee_rate
      res["notionalWithFee"] = notional_with_fee
      res["futuresSymbol"] = futures_symbol
      res["contracts"] = contracts
      res["contractSpec"] = {"multiplier": multiplier, "lotSize": lot_size}
      res["transferUsed"] = transfer_used
      res["marginModeUsed"] = margin_mode
      res["appliedLeverage"] = lev
      res["previousAttempts"] = attempts
      res["maxLeverageCap"] = max_leverage_cap
      bracket = await _create_futures_bracket()
      if bracket:
        res["bracket"] = bracket
      if leverage_clamped:
        res["leverageClampedFrom"] = lev_requested
      if closing_pnl is not None:
        res["closingPnl"] = closing_pnl
        res["closingRoi"] = closing_roi
      return res
    except Exception as exc:
      attempts.append({"marginMode": margin_mode, "error": str(exc)})

    if reduce_only:
      return {
        "error": f"Reduce-only futures close failed: {attempts[-1]['error']}",
        "futuresSymbol": futures_symbol,
        "attempts": attempts,
      }

    # If we reach here, try the opposite mode as a fallback.
    opposite_mode = "isolated" if margin_mode == "cross" else "cross"
    order_req = _build_order(opposite_mode)
    try:
      kucoin_futures.set_margin_mode(futures_symbol, opposite_mode)
    except Exception as exc:
      logger.warning("set_margin_mode fallback failed (continuing): %s", exc)
    _apply_cross_leverage(futures_symbol, lev, opposite_mode, context="fallback")
    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        res = kucoin_futures.place_order(order_req).__dict__
      if reduce_only:
        # This is the MODEL closing a position. ProtectionManager places its own closes directly and
        # never passes through here, so this is the only reliable place to tell the two apart.
        memory.note_agent_close(spot_symbol, trader=_trader_name(trader))
      record = memory.record_trade(spot_symbol, side, notional, paper=False, price=price, size=contracts * multiplier, venue="futures")
      res["tradeRecord"] = record
      if confidence is not None:
        res["decisionLog"] = memory.log_decision(
          spot_symbol,
          f"futures_{side}",
          float(confidence),
          rationale or "live trade",
          pnl=None,
          paper=False,
          trader=_trader_name(trader),
        )
      res["rationale"] = rationale
      res["feeRate"] = fee_rate
      res["notionalWithFee"] = notional_with_fee
      res["futuresSymbol"] = futures_symbol
      res["contracts"] = contracts
      res["contractSpec"] = {"multiplier": multiplier, "lotSize": lot_size}
      res["transferUsed"] = transfer_used
      res["marginModeUsed"] = opposite_mode
      res["appliedLeverage"] = lev
      res["previousAttempts"] = attempts
      res["maxLeverageCap"] = max_leverage_cap
      bracket = await _create_futures_bracket()
      if bracket:
        res["bracket"] = bracket
      if leverage_clamped:
        res["leverageClampedFrom"] = lev_requested
      if closing_pnl is not None:
        res["closingPnl"] = closing_pnl
        res["closingRoi"] = closing_roi
      return res
    except Exception as exc:
      attempts.append({"marginMode": opposite_mode, "error": str(exc)})

    return {
      "error": "Futures order failed",
      "attempts": attempts,
      "futuresSymbol": futures_symbol,
      "contracts": contracts,
      "marginModeDetected": margin_mode,
      "transferUsed": transfer_used,
    }

  @function_tool
  async def place_futures_market_order(
    symbol: str,
    side: str,
    notional_usd: float,
    leverage: float = 1.0,
    size_override: float | None = None,
    confidence: float | None = None,
    rationale: str | None = None,
    stop: str | None = None,
    stop_price_type: str | None = None,
    stop_price: float | None = None,
    take_profit_price: float | None = None,
    stop_loss_price: float | None = None,
    reduce_only: bool | None = None,
    auto_protect: bool = True,
  ) -> Dict[str, Any]:
    """Place a linear futures market order using notional and leverage (supports optional attached TP/SL). Falls back to paper if futures disabled."""
    return await _place_futures_market_order_impl(
      symbol, side, notional_usd, leverage, size_override, confidence, rationale, stop, stop_price_type,
      stop_price, take_profit_price, stop_loss_price, reduce_only, auto_protect,
    )

  async def _place_futures_limit_order_impl(
    symbol: str,
    side: str,
    notional_usd: float,
    entry_price: float,
    leverage: float = 1.0,
    size_override: float | None = None,
    confidence: float | None = None,
    rationale: str | None = None,
    take_profit_price: float | None = None,
    stop_loss_price: float | None = None,
    setup_family: str | None = None,
    *,
    trader: Dict[str, Any] | None = None,
    dry_run: bool = False,
  ) -> Dict[str, Any]:
    """Body of the place_futures_limit_order tool (whose docstring is the model-facing one).

    ``trader`` is set only by code callers (the Jev dual run, src/jev.py); the LLM-facing tool never passes
    it. It changes the stamps and the record the call is judged on, never a gate (see _trader_name).
    ``dry_run`` (dual-run shadow) runs the SAME gates and records the SAME signal probe, then returns
    ``{"shadow": True, ...}`` right after the stand-aside — before any sizing, bracket rounding or exchange
    write. It skips only the two ownership checks (resting entry, other trader's lifecycle): no order is
    placed, so there is nothing to collide with, and the call is still evidence.

    Every refusal returned BEFORE the signal probe carries a ``gate`` code: one of memory.SCORED_GATES
    (a rule that judged THIS call — the tool wrapper records it as a gate probe) or of
    memory.STRUCTURAL_REFUSALS (records nothing). A source test enforces it for every such return,
    so a new gate cannot be added without saying which kind it is.
    """
    spot_symbol = _resolve_allowed_spot_symbol(symbol, allowed_symbols)
    if not spot_symbol:
      spot_symbol = _repair_allowed_symbol(symbol)
    if not spot_symbol:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols), "requested": symbol}
    side_lower = _normalize_futures_side(side)
    if side_lower is None:
      return {"error": "Invalid futures side", "allowed": ["buy", "sell", "long", "short"]}
    _pre_futures_symbol_fl = _to_futures_symbol(spot_symbol)
    # Ownership FIRST: when the other dual-run trader holds this coin's resting entry, the caller gets the
    # trader_conflict refusal — which the LLM tool turns into a recorded (shadow) call, exactly as Jev's calls
    # on an LLM coin are — instead of a structural 'pending_entry' that recorded nothing (2026-10-01 review).
    _conflict_fl = None if dry_run else _not_yours(spot_symbol, trader)
    if _conflict_fl:
      return _conflict_fl
    if _pre_futures_symbol_fl and not dry_run:
      existing_pending = _pending_entry_for(_pre_futures_symbol_fl)
      if existing_pending:
        return {
          "rejected": True,
          "gate": "pending_entry",
          "reason": f"Pending entry already exists for {spot_symbol}; cancel or let it fill/expire before another entry",
          "existingOrderId": existing_pending.get("id") or existing_pending.get("orderId"),
          "hint": "Only one resting entry per symbol is allowed; stacking GTC orders can multiply exposure when they fill together.",
        }
    if take_profit_price is None or stop_loss_price is None:
      return {
        "rejected": True,
        "gate": "bracket_missing",
        "reason": "Futures limit entries require both take-profit and stop-loss prices",
        "hint": "Define the atomic bracket before placing the entry so risk is bounded from the instant it fills.",
      }
    try:
      take_profit_price = float(take_profit_price)
      stop_loss_price = float(stop_loss_price)
    except (TypeError, ValueError):
      return {"rejected": True, "gate": "bracket_invalid", "reason": "Take-profit and stop-loss must be valid positive prices"}
    if take_profit_price <= 0 or stop_loss_price <= 0:
      return {"rejected": True, "gate": "bracket_invalid", "reason": "Take-profit and stop-loss must be positive"}
    if not cfg.trading.atomic_bracket_enabled and not snapshot.paper_trading:
      return {
        "rejected": True,
        "gate": "atomic_bracket_disabled",
        "reason": "Live futures entries require ATOMIC_BRACKET_ENABLED=true",
        "hint": "The bot will not submit an entry that can fill without exchange-attached TP and SL.",
      }

    try:
      entry_price_val = float(entry_price)
    except (TypeError, ValueError):
      return {"error": "entry_price must be a valid number"}
    if entry_price_val <= 0:
      return {"error": "entry_price must be positive"}

    lev_requested = max(1.0, float(leverage or 1.0))

    context_error = _entry_context_error(spot_symbol, confidence)
    if context_error:
      return {"rejected": True, "gate": "entry_context", "reason": context_error, "hint": "Analyze this symbol immediately before submitting an entry."}
    live_entry_book = _refresh_live_futures_truth()
    if live_entry_book.get("error"):
      return {"rejected": True, "gate": "live_book", "reason": live_entry_book["error"]}
    initial_entry_fingerprint = live_entry_book.get("fingerprint")
    initial_entry_equity = float(live_entry_book.get("futuresEquity") or 0.0)
    if _pre_futures_symbol_fl and not dry_run:
      existing_pending = _pending_entry_for(_pre_futures_symbol_fl)
      if existing_pending:
        return {
          "rejected": True,
          "gate": "pending_entry",
          "reason": f"Live pending entry already exists for {spot_symbol}",
          "existingOrderId": existing_pending.get("id") or existing_pending.get("orderId"),
        }

    if cfg.profit_protection.no_chase_enabled:
      win = memory.recent_win_close(spot_symbol, cfg.profit_protection.post_win_cooldown_minutes)
      if win and win.get("exitPrice") and should_block_chase(
        close_type=win.get("closeType") or "",
        exit_price=float(win["exitPrice"]),
        new_side=side_lower,
        new_price=entry_price_val,
        buffer_pct=cfg.profit_protection.no_chase_buffer_pct,
      ):
        return {
          "rejected": True,
          "gate": "no_chase",
          "reason": f"No-chase: proposed {side_lower} entry {entry_price_val:.8g} is worse than recent profitable exit {float(win['exitPrice']):.8g}",
        }

    if snapshot.trading_restricted:
      return {"rejected": True, "gate": "restricted", "reason": f"Trading restricted (close-only mode): {snapshot.restriction_reason}", "hint": "Only reduce_only/close operations are allowed during circuit breaker activation."}

    if cfg.trading.post_loss_cooldown_minutes > 0:
      last_loss_ts = memory.last_loss_time(spot_symbol)
      if last_loss_ts:
        elapsed_min = (int(time.time()) - last_loss_ts) / 60
        if elapsed_min < cfg.trading.post_loss_cooldown_minutes:
          remaining = int(cfg.trading.post_loss_cooldown_minutes - elapsed_min)
          return {"rejected": True, "gate": "post_loss_cooldown", "reason": f"Post-loss cooldown active for {spot_symbol} ({remaining}min remaining)", "hint": "Try a different symbol or wait."}

    if cfg.trading.min_trade_interval_minutes > 0:
      last_trade_ts = memory.last_trade_time(spot_symbol)
      if last_trade_ts:
        elapsed_min = (int(time.time()) - last_trade_ts) / 60
        if elapsed_min < cfg.trading.min_trade_interval_minutes:
          remaining = int(cfg.trading.min_trade_interval_minutes - elapsed_min)
          return {"rejected": True, "gate": "trade_interval", "reason": f"Trade interval cooldown for {spot_symbol} ({remaining}min remaining)"}

    # Which gates this call FACED and which hatch let it through (gate scoreboard, report-only). Stamped
    # on the signal probe below; inert for every family verdict. 09-22..24: 28 hatch admissions were
    # probed but untagged, so neither the gates nor their hatches could be scored.
    _gates_passed_fl: List[Dict[str, str]] = []
    if spot_symbol in _daily_gate_state:
      gate = _daily_gate_state[spot_symbol]
      daily_bias = gate.get("daily_bias", "neutral")
      daily_bias_raw = gate.get("daily_bias_raw", daily_bias)
      daily_exhausted = gate.get("daily_exhausted", False)
      if daily_exhausted and daily_bias_raw in ("bullish", "bearish"):
        is_continuation = (
          (daily_bias_raw == "bullish" and side_lower == "buy") or
          (daily_bias_raw == "bearish" and side_lower == "sell")
        )
        if is_continuation:
          if allow_trend_aligned_short(
            daily_exhausted=daily_exhausted, daily_bias_raw=daily_bias_raw, side=side_lower,
            bias_1h=gate.get("intraday_bias_1h", "neutral"), bias_15m=gate.get("intraday_bias_15m", "neutral"),
            confidence=confidence, cfg=cfg.regime,
          ):
            logger.info("TREND-SHORT ALLOWED: futures limit %s %s — exhausted-bearish daily but 1h/15m confirm downtrend resumption (conf=%.2f)", side_lower, spot_symbol, confidence or 0.0)
            _gates_passed_fl.append({"gate": "anti_fomo", "hatch": "trend_short"})
          elif allow_mechanical_setup(setup_family=setup_family, cfg=cfg.regime):
            # Anti-FOMO refuses a bet that the trend runs further. A carry or a post-release trade is
            # not that bet, so the mechanism — not the RSI — decides. Verification is mandatory here.
            _mech_bad = _declared_setup_error(setup_family, side_lower, gate)
            if _mech_bad:
              logger.warning("MECHANICAL SETUP REJECTED: futures limit %s %s — %s", side_lower, spot_symbol, _mech_bad)
              # The exhaustion gate refused this call: its hatch was declared but the mechanism is absent.
              return {"rejected": True, "gate": "anti_fomo", "reason": f"Declared setup does not match reality: {_mech_bad}",
                      "hint": "Only a playbook whose payoff is mechanical rather than directional may pass the daily-exhaustion gate, and it must actually have its mechanism present."}
            logger.info("MECHANICAL SETUP ALLOWED: futures limit %s %s past the daily-exhaustion gate — declared %r earns its payoff from a verified mechanism, not from the %s trend continuing (explore-sized until it earns a verdict)",
                        side_lower, spot_symbol, str(setup_family or "").strip().lower(), daily_bias_raw)
            _gates_passed_fl.append({"gate": "anti_fomo", "hatch": "mechanical"})
          else:
            logger.warning("ANTI-FOMO BLOCK: futures limit %s %s rejected — daily %s exhausted", side_lower, spot_symbol, daily_bias_raw)
            return {"rejected": True, "gate": "anti_fomo", "reason": f"Daily exhaustion: {daily_bias_raw} trend overextended — no continuation entry", "hint": "Daily RSI is at an extreme. Wait for the pullback, trade counter-trend, or — if this trade's payoff does not depend on the trend continuing — declare the mechanical playbook it really is ('funding_carry' with funding that clears the threshold, 'macro_event' just after a scheduled release)."}
      if daily_bias != "neutral" and not daily_exhausted:
        opposing = (daily_bias == "bearish" and side_lower == "buy") or (daily_bias == "bullish" and side_lower == "sell")
        if opposing:
          if allow_reversal_long(
            daily_bias=daily_bias, side=side_lower,
            bias_1h=gate.get("intraday_bias_1h", "neutral"), bias_15m=gate.get("intraday_bias_15m", "neutral"),
            confidence=confidence, cfg=cfg.regime,
          ):
            logger.info("REVERSAL LONG ALLOWED: futures limit %s %s — bearish daily but 1h/15m confirm a turn (conf=%.2f)", side_lower, spot_symbol, confidence or 0.0)
            _gates_passed_fl.append({"gate": "daily_opposing", "hatch": "reversal_long"})
          elif allow_reversal_short(
            daily_bias=daily_bias, side=side_lower,
            bias_1h=gate.get("intraday_bias_1h", "neutral"), bias_15m=gate.get("intraday_bias_15m", "neutral"),
            confidence=confidence, cfg=cfg.regime,
          ):
            logger.info("REVERSAL SHORT ALLOWED: futures limit %s %s — bullish daily but 1h/15m confirm a roll-over (conf=%.2f)", side_lower, spot_symbol, confidence or 0.0)
            _gates_passed_fl.append({"gate": "daily_opposing", "hatch": "reversal_short"})
          elif allow_fade_extreme(
            side=side_lower, setup_family=setup_family,
            rsi=gate.get("intraday_rsi_15m"), cfg=cfg.regime,
          ):
            logger.info("FADE-EXTREME ALLOWED: futures limit %s %s past the daily gate — 15m RSI %.1f is at an extreme against the entry (family scoring decides its risk)",
                        side_lower, spot_symbol, float(gate.get("intraday_rsi_15m") or 0.0))
            _gates_passed_fl.append({"gate": "daily_opposing", "hatch": "fade"})
          elif allow_declared_setup(setup_family=setup_family, cfg=cfg.regime):
            _decl_bad = _declared_setup_error(setup_family, side_lower, gate)
            if _decl_bad:
              logger.warning("DECLARED SETUP REJECTED: futures limit %s %s — %s", side_lower, spot_symbol, _decl_bad)
              return {"rejected": True, "gate": "daily_opposing", "reason": f"Declared setup does not match reality: {_decl_bad}",
                      "hint": "A mechanical playbook must actually have its mechanism present. Re-declare the setup_family this trade really is and it will face that family's normal gates."}
            logger.info("DECLARED SETUP ALLOWED: futures limit %s %s past the daily gate — declared playbook %r (family scoring decides its risk — see SIZE FACTORS)",
                        side_lower, spot_symbol, str(setup_family or "").strip().lower())
            _gates_passed_fl.append({"gate": "daily_opposing", "hatch": "declared"})
          else:
            # Logged since 2026-09-25: this was the one directional refusal with neither a log line nor a
            # probe, so the 09-22..24 count of 8 hard refusals was a lower bound.
            logger.warning("DAILY GATE BLOCK: futures limit %s %s rejected — 1D trend is %s", side_lower, spot_symbol, daily_bias)
            return {"rejected": True, "gate": "daily_opposing", "reason": f"Daily gate: 1D trend is {daily_bias} — {side_lower} entry blocked", "hint": "Trade with the daily trend, take a confirmed reversal (1h+15m turned against the daily, high confidence), declare setup_family='fade_extreme' at a genuine RSI extreme, declare a deliberate 'breakout'/'range_edge' playbook, or switch symbol."}
      intraday_bias_1h_fl = gate.get("intraday_bias_1h", "neutral")
      intraday_1h_opposes_fl = (
        (intraday_bias_1h_fl == "bearish" and side_lower == "buy") or
        (intraday_bias_1h_fl == "bullish" and side_lower == "sell")
      )
      if intraday_1h_opposes_fl:
        if resolve_gate_deadlock(
          daily_bias=daily_bias, daily_exhausted=daily_exhausted, side=side_lower,
          bias_1h=intraday_bias_1h_fl, bias_15m=gate.get("intraday_bias_15m", "neutral"),
          confidence=confidence, cfg=cfg.regime,
        ):
          logger.info("DEADLOCK BREAK: futures limit %s %s — daily-aligned entry allowed past stalling 1h counter-bounce (daily=%s, 1h=%s, conf=%.2f)", side_lower, spot_symbol, daily_bias, intraday_bias_1h_fl, confidence or 0.0)
          _gates_passed_fl.append({"gate": "h1_align", "hatch": "deadlock"})
        elif allow_fade_extreme(
          side=side_lower, setup_family=setup_family,
          rsi=gate.get("intraday_rsi_15m"), cfg=cfg.regime,
        ):
          # A fade has the 1h against it BY DEFINITION — that is what makes it a fade. Requiring
          # alignment here is what made the playbook unreachable.
          logger.info("FADE-EXTREME ALLOWED: futures limit %s %s past the 1h gate — 15m RSI %.1f at an extreme",
                      side_lower, spot_symbol, float(gate.get("intraday_rsi_15m") or 0.0))
          _gates_passed_fl.append({"gate": "h1_align", "hatch": "fade"})
        elif allow_declared_setup(setup_family=setup_family, cfg=cfg.regime):
          # A breakout/range_edge often has the 1h against it too (a range fade at the top, a breakout
          # of a level the 1h hasn't caught up to). Admit the declared playbook; risk is governed
          # downstream (explore-sizing, family scoring, stand-aside). A playbook with an OBJECTIVE
          # trigger must still show it — this is the gate the XMR "funding carry" short walked through
          # on a label while its funding sat below the threshold.
          _decl_bad = _declared_setup_error(setup_family, side_lower, gate)
          if _decl_bad:
            logger.warning("DECLARED SETUP REJECTED: futures limit %s %s — %s", side_lower, spot_symbol, _decl_bad)
            return {"rejected": True, "gate": "h1_align", "reason": f"Declared setup does not match reality: {_decl_bad}",
                    "hint": "A mechanical playbook must actually have its mechanism present. Re-declare the setup_family this trade really is and it will face that family's normal gates."}
          logger.info("DECLARED SETUP ALLOWED: futures limit %s %s past the 1h gate — declared playbook %r (family scoring decides its risk — see SIZE FACTORS)",
                      side_lower, spot_symbol, str(setup_family or "").strip().lower())
          _gates_passed_fl.append({"gate": "h1_align", "hatch": "declared"})
        else:
          logger.warning("1H ALIGN BLOCK: futures limit %s %s rejected — 1h bias %s opposes %s", side_lower, spot_symbol, intraday_bias_1h_fl, side_lower)
          return {"rejected": True, "gate": "h1_align", "reason": f"1h trend is {intraday_bias_1h_fl} — {side_lower} entry blocked", "hint": "1h timeframe opposes this direction. Wait for 1h alignment, declare setup_family='fade_extreme' at a genuine RSI extreme, or declare a deliberate 'breakout'/'range_edge' playbook."}
      tf_conflict_fl = gate.get("timeframe_conflict", False)
      intraday_bias_15m_fl = gate.get("intraday_bias_15m", "neutral")
      if tf_conflict_fl and intraday_bias_15m_fl != "neutral":
        # One statement of the condition (regime.tf_conflict_opposes), shared with the gate-state reading
        # and entryMap.fadeSetup so the analysis never advertises a fade this gate refuses.
        intraday_opposes_fl = tf_conflict_opposes(tf_conflict_fl, intraday_bias_15m_fl, side_lower)
        if intraday_opposes_fl and allow_mechanical_setup(setup_family=setup_family, cfg=cfg.regime):
          # The 15m bias is a DIRECTIONAL test, and a mechanical playbook does not claim to pass it:
          # the funding transfer happens whichever way price moves. Refusing a verified carry because
          # a 15-minute candle disagrees applies a standard the setup never claimed. Measured
          # 2026-09-14: CVC (-0.32%/8h) and CAP (-0.19%/8h) were the ONLY two qualifying carry setups
          # on the watchlist, and this gate — the one branch here with no hatch, while the 1h gate
          # above has four — refused them 11 times each, for 31 runs and ZERO orders. Verification is
          # mandatory: the mechanism must be real and must pay the side being entered.
          _mech_bad = _declared_setup_error(setup_family, side_lower, gate)
          if _mech_bad:
            logger.warning("MECHANICAL SETUP REJECTED: futures limit %s %s — %s", side_lower, spot_symbol, _mech_bad)
            return {"rejected": True, "gate": "tf_conflict", "reason": f"Declared setup does not match reality: {_mech_bad}",
                    "hint": "Only a playbook whose payoff is mechanical rather than directional may pass the timeframe-conflict gate, and it must actually have its mechanism present."}
          logger.info("MECHANICAL SETUP ALLOWED: futures limit %s %s past the timeframe-conflict gate — declared %r is paid by a verified mechanism, not by the 15m bias agreeing (explore-sized until it earns a verdict)",
                      side_lower, spot_symbol, str(setup_family or "").strip().lower())
          _gates_passed_fl.append({"gate": "tf_conflict", "hatch": "mechanical"})
        elif intraday_opposes_fl:
          logger.warning("TF CONFLICT BLOCK: futures limit %s %s rejected — daily/intraday split, 15m %s opposes %s", side_lower, spot_symbol, intraday_bias_15m_fl, side_lower)
          return {"rejected": True, "gate": "tf_conflict", "reason": f"Timeframe conflict: 15m {intraday_bias_15m_fl} opposes proposed {side_lower}", "hint": "Wait for 15m to align with the higher-TF bias, pick a different symbol, or — if this trade's payoff does not depend on the 15m direction — declare the mechanical playbook it really is ('funding_carry' with funding that clears the threshold and pays your side, 'macro_event' just after a scheduled release)."}

    # Correlation gate: block alt LONGs while BTC's daily regime is bearish (the RE-USDT failure mode).
    if _alt_long_is_blocked(spot_symbol, side_lower, confidence):
      logger.warning("CORRELATION GATE BLOCK: futures limit long %s rejected — BTC daily regime is bearish", spot_symbol)
      return {"rejected": True, "gate": "correlation", "reason": f"Correlation gate: BTC daily regime is bearish — long on alt {spot_symbol} blocked", "hint": "Alts are high-beta to BTC; do NOT long an altcoin while BTC's daily trend is down. Trade a trend-aligned short, wait for BTC's daily to turn, or trade a major instead."}

    _move_24h_fl = _extreme_24h_move(spot_symbol)
    if _move_24h_fl is not None:
      # Logged since 2026-09-25 (it refused silently before, like the opposing-daily branch).
      logger.warning("24H MOVE BLOCK: futures limit %s %s rejected — 24h move %+.2f%% beyond the %.1f%% cap",
                     side_lower, spot_symbol, _move_24h_fl, cfg.trading.max_24h_volatility_pct)
      return {
        "rejected": True,
        "gate": "move_24h",
        "reason": f"24h move {_move_24h_fl:+.2f}% exceeds {cfg.trading.max_24h_volatility_pct:.1f}% safety cap",
        "hint": "The move is already extreme. Rotate to the next screened liquid contract instead of chasing it.",
      }

    # Symbol bench: quarantine a repeatedly-losing symbol until its cooldown lifts.
    _bench_until_fl = _edge_state()["bench"].get(spot_symbol, 0)
    if _bench_until_fl > int(time.time()):
      _bench_hours_fl = (_bench_until_fl - int(time.time())) / 3600.0
      logger.warning("SYMBOL BENCH BLOCK: futures limit %s %s rejected — repeated recent losses, benched %.1fh more", side_lower, spot_symbol, _bench_hours_fl)
      return {"rejected": True, "gate": "bench", "reason": f"Symbol benched: {spot_symbol} lost repeatedly in its recent closes — no entries for {_bench_hours_fl:.1f}h more", "symbol": spot_symbol, "hint": "This symbol keeps stopping out; the setup that looks compliant is not working in the current tape. Trade a different symbol or stand aside — the bench lifts automatically."}

    # Volatility scale (hard risk adjustment, linear — not squared; see the market path for why).
    _vol_scale_fl = 1.0
    if spot_symbol in _daily_gate_state:
      gate = _daily_gate_state[spot_symbol]
      daily_atr_pct = gate.get("daily_atr_pct")
      if daily_atr_pct is not None and daily_atr_pct > cfg.trading.max_atr_pct_for_entry:
        hard_limit = cfg.trading.max_atr_pct_for_entry * 1.5
        if daily_atr_pct > hard_limit:
          _quarantine_symbol(spot_symbol, f"daily ATR {daily_atr_pct:.2f}% exceeds {hard_limit:.2f}% hard limit")
          return {"rejected": True, "gate": "vol_limit", "reason": f"Extreme volatility: ATR={daily_atr_pct:.2f}% > {hard_limit:.1f}% hard limit"}
        _vol_scale_fl = max(0.50, cfg.trading.max_atr_pct_for_entry / daily_atr_pct)
        logger.info("VOLATILITY SOFT GATE: futures limit %s ATR=%.2f%% — scaling position to %.0f%%", spot_symbol, daily_atr_pct, _vol_scale_fl * 100)

    _g_fl = _daily_gate_state.get(spot_symbol, {})
    # Confidence floor (a hard gate, not a size factor).
    _eff_min_fl = effective_min_confidence(cfg.trading.min_confidence, _g_fl.get("daily_bias", "neutral"), _g_fl.get("daily_exhausted", False), cfg.regime)
    if confidence is not None and confidence < _eff_min_fl:
      # The regime-raised floor refused 14 calls on 09-23/24 — more than every directional gate combined.
      return {"rejected": True, "gate": "confidence_floor", "reason": f"Confidence {confidence:.2f} below regime-adjusted minimum {_eff_min_fl:.2f}"}

    # Soft size factors combine by their WORST single signal (regime.combined_size_factor), not a product.
    _soft_fl = [regime_size_factor(_g_fl.get("daily_bias", "neutral"), _g_fl.get("daily_exhausted", False), cfg.regime)]
    if _relative_strength_exception(spot_symbol, side_lower, confidence):
      _soft_fl.append(cfg.regime.relative_strength_size_factor)
      logger.info("RELATIVE-STRENGTH LONG: futures limit %s allowed against bearish BTC", spot_symbol)
      _gates_passed_fl.append({"gate": "correlation", "hatch": "relative_strength"})
    if confidence is not None:
      _soft_fl.append(conviction_size_factor(confidence, _eff_min_fl, cfg.regime))
    _soft_fl.append(_edge_state()["size_factor"])                    # loss-streak
    _soft_fl.append(_expectancy_entry_factor(spot_symbol, side_lower))  # direction/symbol expectancy
    # Per-SETUP-FAMILY measured edge: capital follows whichever playbook currently pays its costs.
    # Nothing here decides that trend-following or fading is "right" — each family keeps its own score,
    # and an unproven one trades at the explore size while it earns the evidence that judges it.
    _family_fl = str(setup_family or "").strip().lower() or None
    if _family_fl and _family_fl not in SETUP_FAMILIES:
      logger.warning("SETUP FAMILY: futures limit %s unknown family %r — scoring it as 'other'", spot_symbol, _family_fl)
      _family_fl = "other"
    if not _family_fl:
      # Measured 2026-08-07: the model declared a family on only 4 of 9 entries. An undeclared trade is
      # still scored (inferred below), but the FADE allowance is keyed on the declaration — so silently
      # accepting the omission quietly re-blocks the one playbook we opened up. Log it so it is visible.
      logger.warning(
        "SETUP FAMILY MISSING: futures limit %s %s — no setup_family declared; scoring under an inferred "
        "label. A deliberate fade MUST declare 'fade_extreme' or the alignment gates reject it.",
        side_lower, spot_symbol,
      )
    _quality_fl = combined_size_factor(_soft_fl, floor=cfg.trading.size_quality_floor)
    # The family factor is applied OUTSIDE the soft stack, and deliberately so. `size_quality_floor`
    # exists to stop several independent "be a bit cautious" OPINIONS from compounding a real edge into
    # fee-dust — but the family factor is not an opinion, it is the measured forward return of that
    # playbook against the cost it must clear. Inside the stack the floor clamped it: measured on
    # 2026-08-10 the continuation family was -0.29% net against a 0.166% hurdle, yet no matter how bad
    # the evidence got, the combined soft factor could not go below 0.50. The one signal grounded in
    # data was capped by a guard built for the ones that are not.
    # A family still earning its verdict (< 20 probes) trades at explore-size, NOT full risk: probes
    # record from the market price at call time, so the family's evidence accrues at the same rate no
    # matter how little we stake — cheap to learn a newly-reachable playbook (breakout/range_edge) on a
    # small account, then a size that ramps with the evidence (explore floor at t=1 -> full at t=2).
    # Combined with the measured factor by the WORSE of the two (never the product), the same rule the
    # soft stack uses.
    # The bet is on a SIDE of the playbook, so it is judged on that side's own record once the side has
    # a real sample; a side still thin on its own falls back to the pooled family for the stand-aside
    # and the no-edge shrink but is capped at the explore floor (edge.family_evidence_row). 2026-09-24:
    # continuation SHORTS (n=9, -0.18%) were sized 0.52-0.79 on the LONGS' record (n=40, +1.24%).
    _side_fl = "long" if side_lower == "buy" else "short"
    # Each dual-run trader is judged on ITS OWN record: the LLM on signal_edge, Jev on signal_edge_jev
    # (empty at first -> 'insufficient data' -> the explore floor, the trial size an unproven caller gets).
    _signal_edge_fl = _edge_state().get(_edge_key("signal_edge", trader)) or {}
    _family_measured_fl = family_size_factor(_signal_edge_fl, _family_fl or "other", side=_side_fl)
    _family_explore_fl = family_explore_factor(
      _signal_edge_fl, _family_fl or "other",
      explore_factor=cfg.edge.explore_unproven_family_factor, side=_side_fl,
    )
    _family_scale_fl = min(_family_measured_fl, _family_explore_fl)
    _stake_fl = family_stake_status(_signal_edge_fl, _family_fl or "other", side=_side_fl)
    # Combined with the soft stack by taking the WORSE of the two, never their product — the same rule
    # `combined_size_factor` already applies within the stack, and for the same reason. Multiplying
    # them re-created exactly the compounding that rule exists to prevent: measured live on 2026-08-11,
    # quality 0.50 x family 0.25 = 0.12 effective, which sized a $66 account to a $8.37 notional against
    # a $10.24 contract minimum. Every entry was rejected — **79 agent runs, zero orders placed** in
    # 12.5 hours. Taking the minimum still lets the evidence-based factor dominate whenever it is the
    # more cautious of the two (0.25 here), without stacking two independent cautions into fee-dust.
    _atr_scale_fl = _vol_scale_fl * min(_quality_fl, _family_scale_fl) * _trader_size_scale(trader)
    logger.info("SIZE FACTORS: futures limit %s vol=%.2f quality=%.2f family=%.2f(%s: measured=%.2f explore=%.2f, %s) → worst=%.2f (soft=%s floor=%.2f) → %.0f%%",
                spot_symbol, _vol_scale_fl, _quality_fl, _family_scale_fl, _family_fl or "other",
                _family_measured_fl, _family_explore_fl, describe_stake_row(_stake_fl),
                min(_quality_fl, _family_scale_fl), [round(f, 2) for f in _soft_fl],
                cfg.trading.size_quality_floor, _atr_scale_fl * 100)

    trades_today = memory.trades_today(spot_symbol)
    if trades_today >= cfg.trading.max_trades_per_symbol_per_day:
      return {"rejected": True, "gate": "trade_cap", "reason": "Daily trade cap reached"}

    if cfg.trading.sentiment_filter_enabled:
      latest_sent = memory.latest_sentiment(symbol)
      day_key = int(time.time() // 86400)
      if not latest_sent or latest_sent.get("day") != day_key:
        return {"rejected": True, "gate": "sentiment", "reason": "Sentiment missing for today"}
      if latest_sent.get("score", 0) < cfg.trading.sentiment_min_score:
        return {"rejected": True, "gate": "sentiment", "reason": "Sentiment below threshold", "score": latest_sent.get("score")}

    futures_symbol = _to_futures_symbol(spot_symbol)
    if not futures_symbol:
      return {"error": "Invalid symbol for futures", "symbol": spot_symbol}
    contract = _get_contract_spec(futures_symbol)
    if not contract:
      return {"error": "Futures contract spec unavailable", "futuresSymbol": futures_symbol}

    # New-listing guard: skip freshly-listed, thin, ultra-volatile contracts (the RE-USDT trap).
    if cfg.trading.min_futures_listing_age_days > 0:
      _first_open = _to_float(contract.get("firstOpenDate"))
      _first_open_s = _first_open / 1000.0 if _first_open > 1e12 else _first_open
      if _first_open_s > 0:
        _age_days = (time.time() - _first_open_s) / 86400.0
        if _age_days < cfg.trading.min_futures_listing_age_days:
          logger.warning("NEW-LISTING BLOCK: %s rejected — contract age %.1fd < %.1fd minimum", futures_symbol, _age_days, cfg.trading.min_futures_listing_age_days)
          return {"rejected": True, "gate": "new_listing", "reason": f"New-listing guard: {futures_symbol} is {_age_days:.1f}d old (< {cfg.trading.min_futures_listing_age_days:.0f}d minimum)", "hint": "Freshly-listed perps are thin and ultra-volatile (this is how RE-USDT blew up). Wait for a real price history, or trade an established contract."}

    current_price, _price_source = live_entry_price_sourced(kucoin, kucoin_futures, spot_symbol)
    if current_price is None:
      return {"error": "Unable to fetch current live price for deviation check"}

    # Record the DIRECTION CALL for edge measurement now, before any sizing/RR rejection can discard
    # it. Signal quality is a property of the call, not the execution, so a setup refused for being
    # too small to clear the contract minimum is still evidence about whether the model predicts —
    # and measuring only placed orders coupled the evidence supply to the very risk factor the
    # evidence governs, which deadlocked live on 2026-08-10 (see memory.record_signal_probe).
    # Planned execution for the execution map's counterfactual and crossBand (edge.execution_map):
    # ATR15, bracket, lease, and the net RR this bracket would have if CROSSED at the live price —
    # priced with the same fee/slippage the RR gate uses below. Recorded only; total by construction.
    try:
      _xm_stamp_fl = probe_execution_stamp(
        side_lower, current_price, entry_price_val, stop_loss_price, take_profit_price,
        fee_rate=_to_float(contract.get("takerFeeRate")) or fees.get("futures_taker", 0.0006),
        slippage_rate=_slippage_rate(),
        atr_pct=_g_fl.get("intraday_atr_pct"),
        lease_min=cfg.trading.entry_limit_expiry_minutes,
      )
    except Exception as _xm_stamp_exc:
      logger.warning("EXECUTION STAMP LOST: %s %s probe recorded without its planned-execution fields (%s)",
                     spot_symbol, side_lower, _xm_stamp_exc)
      _xm_stamp_fl = {}
    # The market this call was made in (breadth24, basket median, BTC 24h/72h, BTC daily ADX + bias):
    # read from the poll loop's hourly cache, never fetched here. Recorded on the probe and the entry so
    # verdicts can later be split by market state; nothing on this path reads it back.
    _market_state_fl = _market_state_now()
    # A repeat of the same call (symbol, side, family) inside the family's shortest scored horizon adds
    # no observation but costs a retention slot (memory.record_signal_probe, 2026-09-26). Measured on the
    # caller's own holding mix — the one its verdict is scored over (agent: family_horizon_weights_{name}).
    _repeat_gap_fl = repeat_gap_seconds(
      _edge_state().get(_edge_key("family_horizon_weights", trader))
      or _edge_state().get("family_horizon_weights"),
      _family_fl,
    )
    # A second opinion on the LLM's call (src/judge.py), asked BLIND to its side, family and confidence and
    # recorded on the probe, so it is scored on the same settled return as the stated confidence. Before the
    # stand-aside on purpose: calls on benched sides are judged too (that is the evidence on whether the judge
    # could ever help re-open one). Not for a second trader's calls, not in a dry run.
    _judge_fl = (await _judge_stamp(spot_symbol, side_lower, _family_fl, _repeat_gap_fl, bool(_stake_fl["standAside"]))
                 if trader is None and not dry_run else None)
    _probe_repeat_fl = False
    _probe_stored_fl: Any = False
    try:
      _probe_stored_fl = memory.record_signal_probe(
        spot_symbol, side_lower, current_price, setup_family,
        taker_flow=_taker_flow_reading(spot_symbol),
        market_state=_market_state_fl,
        # Settlement reads the same market as the base (memory._probe_price_source).
        price_source=_price_source,
        # Which model made the call, how sure it said it was, and the floor it had to clear — so
        # edge.confidence_edge_stats can measure, per model, whether stated confidence ranks calls.
        model=_trader_model(trader),
        confidence=confidence,
        min_confidence=_eff_min_fl,
        # Gates this call faced and the hatch that admitted it ([] = faced none). Report-only.
        gates_passed=_gates_passed_fl,
        min_gap_sec=_repeat_gap_fl,
        # Code commit + prompt hash, so a model switch and a prompt change can be told apart. Report-only.
        # (The prompt hash is the LLM's prompt, so a second trader's call carries none.)
        build=_build_for(trader),
        trader=_trader_name(trader),
        judge=_judge_fl,
        **_xm_stamp_fl,
      )
      if _probe_stored_fl is False and _repeat_gap_fl > 0:
        _probe_repeat_fl = True
        logger.info("SIGNAL PROBE REPEAT: %s %s %s already recorded within %.0fm — not stored again",
                    spot_symbol, side_lower, _family_fl or "other", _repeat_gap_fl / 60.0)
    except Exception as _probe_exc:
      # WARNING, not debug: the probe is the evidence supply for every edge verdict, and a verdict
      # with no fresh evidence never changes — so silently dropping probes freezes the scoreboard and
      # stands the book aside indefinitely. That failure ran unseen for three days (2026-09-04 →
      # 09-07) because this line was debug-level. It must be visible in the log the operator reads.
      logger.warning("SIGNAL PROBE LOST: %s %s not recorded (%s) — edge verdicts will go stale",
                     spot_symbol, side_lower, _probe_exc)

    # STAND ASIDE: zero stake on a playbook whose measured net is not above its own noise. The probe
    # above is already recorded, so declining the trade does NOT starve the family's evidence — it keeps
    # scoring from the call and re-opens on its own once its net clears one standard error (t >= 1),
    # the zero point of uncertainty-shrunk Kelly. That bar is stateless and recomputed every run, and it
    # judges the SIDE being entered once that side has its own sample (edge.family_stake_status). This
    # is bet-sizing (survival), not a directional veto (opportunity): it acts only on the bot's own
    # measurement of its own direction calls, and auto-restores. The refusal says WHICH of the two
    # reasons fired — 'no edge' (net <= 0) or 'unproven' (0 < net < SE) — because on 2026-09-24 all nine
    # refusals were the second kind but said 'NO EDGE … coin-flip minus fees', and the model repeated it.
    if cfg.edge.stand_aside_no_edge_family and _stake_fl["standAside"]:
      # Name where the edge actually is, from the live scoreboard. A refusal that does not say where
      # to go just gets the same family re-proposed next poll — which is what live did on 2026-09-07,
      # 21 continuation stand-asides in six hours while range_edge sat unblocked at a measured +0.72%.
      _open = open_families(_signal_edge_fl)
      _refusal = stand_aside_message(_stake_fl, _open,
                                     repeat_gap_min=(_repeat_gap_fl / 60.0) if _probe_repeat_fl else None)
      logger.warning("STAND ASIDE: futures limit %s %s — %s; skipping entry",
                     spot_symbol, side_lower, _refusal["log"])
      return {
        "rejected": True,
        "reason": _refusal["reason"],
        "openFamilies": _open,
        "hint": _refusal["hint"],
      }

    if dry_run:
      # Dual-run shadow: every gate ran and the call is on record (unless it repeated one inside the
      # family's shortest horizon). Stop before sizing and the exchange — nothing below is a gate on the call.
      return {
        "shadow": True,
        "symbol": spot_symbol,
        "side": side_lower,
        "setupFamily": _family_fl,
        "probeRecorded": bool(_probe_stored_fl) if not _probe_repeat_fl else False,
        "repeat": _probe_repeat_fl,
        "stake": describe_stake_row(_stake_fl),
        "sizeScale": round(_atr_scale_fl, 3),
        "livePrice": current_price,
      }

    # JUDGE (live only): a call in the judge's low band, while its own record proves that band loses, trades at
    # the explore size. It joins the WORSE-of rule with the soft stack and the family factor (never a product,
    # never above 1, never a refusal). In shadow the factor is only recorded on the probe.
    _judge_scale_fl = float((_judge_fl or {}).get("factor") or 1.0)
    if getattr(_judge, "live", False) and _judge_scale_fl < 1.0:
      _atr_scale_fl = _vol_scale_fl * min(_quality_fl, _family_scale_fl, _judge_scale_fl) * _trader_size_scale(trader)
      logger.info("JUDGE SIZE: futures limit %s %s in the judge's proven-losing low band (support %.2f) → "
                  "factor %.2f, size %.0f%%", spot_symbol, side_lower, float(_judge_fl.get("s") or 0.0),
                  _judge_scale_fl, _atr_scale_fl * 100)

    # Noise floor on the bracket, applied BEFORE tick rounding, the RR gate and sizing, so the whole
    # chain prices the stop the trade will actually rest on. The target scales with the stop, so the
    # floor never turns into an RR rejection — it expresses itself as smaller size.
    stop_loss_price, take_profit_price, _stop_floor_fl = _floor_bracket_to_noise(
      spot_symbol, side_lower, entry_price_val, float(stop_loss_price), float(take_profit_price),
      context="futures limit",
    )

    tick_size = _to_float(contract.get("tickSize")) or 0.0
    if tick_size > 0:
      entry_price_val = _round_price_to_tick(entry_price_val, tick_size)
      take_profit_price = _round_price_to_tick(float(take_profit_price), tick_size)
      stop_loss_price = _round_price_to_tick(float(stop_loss_price), tick_size)

    # Marketable-entry allowance (fill-rate fix): a passive limit resting away from price fills far less
    # often than one near it, and an unfilled limit captures nothing. An entry may therefore cross the
    # live price by up to `marketable_entry_max_dev_pct` (an outer sanity bound, not a tuned edge); the
    # atomic TP/SL bracket still attaches, so a fill is never naked, and the post-cost RR gate below
    # still runs on the price actually paid. That gate is a FEE/PAYOFF GUARD, not a quality filter.
    #
    # History, honestly labelled. Jul 30 2026: a replay of 82 expired limits reported crossing at +13.05R
    # over 80 (+0.163R), waiting longer at -0.37R at 4h, and "still clears the RR floor after crossing" as
    # a +0.388R filter vs +0.050R for confidence >= 0.80 — all on 1m futures paths read in the WRONG column
    # order. NOT REPRODUCED on a new 124-limit sample (Sep 20-24, correct columns, replay within ~0.2R MAE
    # of real outcomes): the direction of crossing held (+0.216R/placement), but the RR-filter and TTL
    # sub-claims did not — gate passes +0.16R (n=13) vs blocked +0.22R; extra fills after the lease were
    # positive at every horizon to 240m, not negative. And the crossing gain itself is one-regime: rally
    # longs +0.317R (n=83), shorts +0.012R (n=41), fading below zero by Sep 24, and the live model's
    # crosses averaged -0.03R. None of these figures belongs in the prompt; the model reads its own live
    # fill rate and realized R by resting distance (edge.execution_map) instead. The 15-minute TTL is left
    # alone: a longer lease measured positive only for rally longs, which is not a reason to retune it.
    _marketable_ok = cfg.trading.marketable_entry_max_dev_pct > 0 and (
      cfg.trading.marketable_entry_min_confidence <= 0
      or (confidence is not None and confidence >= cfg.trading.marketable_entry_min_confidence)
    )
    deviation = abs(entry_price_val - current_price) / current_price  # used downstream for logging/response
    wrong_side = (side_lower == "buy" and entry_price_val >= current_price) or (side_lower == "sell" and entry_price_val <= current_price)
    if wrong_side:
      if not (_marketable_ok and deviation <= cfg.trading.marketable_entry_max_dev_pct):
        return {
          "rejected": True,
          "reason": f"Marketable/wrong-side limit: {side_lower} at {entry_price_val:.8g} versus live {current_price:.8g}",
          "hint": (
            "A pullback buy must rest below live price; a rally short must rest above it. An entry may "
            f"cross up to {cfg.trading.marketable_entry_max_dev_pct*100:.2f}% of price to fill immediately, "
            "provided the bracket still clears the post-cost reward:risk floor from that worse entry."
          ),
        }
      logger.info("MARKETABLE ENTRY: %s %s crossing %.3f%% to secure a fill (post-cost RR gate still applies)",
                  side_lower, spot_symbol, deviation * 100)
    elif deviation < cfg.trading.min_entry_deviation_pct and not _marketable_ok:
      return {
        "rejected": True,
        "reason": f"entry_price {entry_price_val} is within {deviation*100:.3f}% of current price {current_price:.4f} (minimum deviation: {cfg.trading.min_entry_deviation_pct*100:.2f}%)",
        "hint": "Rest a low-conviction entry on a real pullback/rally, or raise confidence to take a marketable fill.",
        "currentPrice": current_price,
        "entryPrice": entry_price_val,
      }

    multiplier = _to_float(contract.get("multiplier"))
    lot_size = int(contract.get("lotSize") or 1)
    max_order_qty = contract.get("maxOrderQty")
    contract_max_leverage = _to_float(contract.get("maxLeverage")) or None
    fee_rate = _to_float(contract.get("takerFeeRate")) or fees.get("futures_taker", 0.0006)
    slippage_rate = _slippage_rate()
    if multiplier <= 0:
      return {"error": "Invalid contract multiplier", "contract": contract}

    add_on = _add_on_state(futures_symbol, side_lower, float(stop_loss_price), multiplier, current_price)
    if add_on.get("error"):
      return {"rejected": True, "reason": add_on["error"]}
    existing_risk_usd = float(add_on.get("existingRiskUsd") or 0.0)
    existing_notional_usd = float(add_on.get("existingNotionalUsd") or 0.0)

    leverage_caps = [c for c in (snapshot.max_leverage, cfg.trading.max_leverage, contract_max_leverage) if c and c > 0]
    if cfg.trading.max_entry_leverage > 0:
      leverage_caps.append(cfg.trading.max_entry_leverage)
    max_leverage_cap = min(leverage_caps) if leverage_caps else 3.0
    lev = min(max(1.0, lev_requested), max_leverage_cap)
    leverage_clamped = lev < lev_requested - 1e-9

    notional_input = float(notional_usd or 0) * _atr_scale_fl
    # Size TO the risk budget (constant dollar risk per trade) rather than only capping a guessed
    # notional; the cap below then stays as a belt-and-braces guard.
    notional_input = _risk_targeted_notional(
      spot_symbol, entry_price_val, stop_loss_price, _atr_scale_fl, notional_input, context="futures limit",
    )
    _risk_scale_fl = bracket_risk_scale(
      entry=entry_price_val,
      stop_loss=stop_loss_price,
      notional_usd=notional_input,
      equity_usd=snapshot.total_usdt,
      risk_fraction=_effective_risk_fraction(),
    )
    if _risk_scale_fl < 1.0:
      logger.info("RISK-BUDGET CAP: futures limit %s notional %.2f → %.2f (risk <= %.2f%% equity)",
                  spot_symbol, notional_input, notional_input * _risk_scale_fl, _effective_risk_fraction() * 100)
      notional_input *= _risk_scale_fl
    # Concentration cap: shrink notional to <= max_position_equity_pct of total equity (blast-radius guard).
    _conc_scale = concentration_scale(
      notional_input, snapshot.total_usdt, cfg.trading.max_position_equity_pct,
      existing_notional_usd=existing_notional_usd,
    )
    if _conc_scale < 1.0:
      logger.info("PROJECTED CONCENTRATION CAP: futures limit %s new notional %.2f → %.2f (existing %.2f)",
                  spot_symbol, notional_input, notional_input * _conc_scale, existing_notional_usd)
      notional_input *= _conc_scale
    try:
      safe_size = notional_input / entry_price_val
      base_size = min(float(size_override), safe_size) if size_override is not None else safe_size
    except (TypeError, ValueError):
      return {"error": "Invalid size_override"}
    if base_size <= 0:
      return {"error": "Computed size is zero"}

    contracts_raw = base_size / multiplier
    lot = max(1, lot_size)
    _min_notional_fl = lot * multiplier * entry_price_val
    contracts, _min_lot_floored = entry_contracts_at_least_one_lot(contracts_raw, lot)
    # Contracts after each sizing stage (entryContext['sizing']): `contracts` is overwritten by every
    # cap below, so without this a lot rounded DOWN is indistinguishable from a heat/concentration cap.
    _contract_stages_fl: Dict[str, Any] = {"raw": contracts_raw, "lotFloor": contracts}
    if _min_lot_floored:
      logger.info(
        "MIN LOT FLOOR: futures limit %s sized budget %.2f buys less than one lot (%.2f) — "
        "testing one lot against the hard risk budget",
        spot_symbol, notional_input, _min_notional_fl,
      )
    contracts = _risk_capped_contracts(
      contracts, lot, multiplier, entry_price_val, float(stop_loss_price),
      existing_risk_usd=existing_risk_usd,
    )
    _contract_stages_fl["riskCap"] = contracts
    if contracts < lot:
      return {
        "rejected": True,
        "reason": "Contract minimum exceeds the configured per-trade risk budget",
        "riskBudgetUsd": snapshot.total_usdt * _effective_risk_fraction(),
        "minNotionalUsd": _min_notional_fl,
      }
    contracts = _heat_capped_contracts(contracts, lot, multiplier, entry_price_val, float(stop_loss_price))
    _contract_stages_fl["heatCap"] = contracts
    if contracts < lot:
      return {
        "rejected": True,
        "reason": "Portfolio heat limit reached; no risk budget remains for another entry",
        "maxPortfolioHeatPct": cfg.circuit_breaker.max_portfolio_heat_pct,
        "currentRiskUsd": _existing_futures_risk_usd(),
      }
    contracts = _concentration_capped_contracts(
      contracts, lot, multiplier, entry_price_val, existing_notional_usd,
    )
    _contract_stages_fl["concentrationCap"] = contracts
    if contracts < lot:
      return {"rejected": True, "reason": "Contract minimum exceeds remaining same-symbol concentration budget"}
    actual_notional = contracts * multiplier * entry_price_val
    min_notional = lot * multiplier * entry_price_val
    if actual_notional < min_notional:
      return {"rejected": True, "reason": "Below contract minimum notional", "minNotionalUsd": min_notional}
    if max_order_qty and isinstance(max_order_qty, (int, float)) and contracts > max_order_qty:
      return {"rejected": True, "reason": "Exceeds max order size", "maxContracts": max_order_qty}
    if actual_notional > snapshot.max_position_usd:
      return {"rejected": True, "reason": "Exceeds max notional cap", "cap": snapshot.max_position_usd}

    # Reward:risk floor — when a bracket is supplied inline, reject entries that risk more than they
    # aim to make (the futures asymmetry fix; the deferred-bracket path is steered by the prompt).
    if cfg.trading.min_futures_rr > 0 and take_profit_price is not None and stop_loss_price is not None:
      # Keep the admission target structural; adaptive edge control shrinks risk instead.
      _req_rr_fl = cfg.trading.min_futures_rr
      _rr_fl = reward_risk_ratio(side_lower, entry_price_val, take_profit_price, stop_loss_price)
      if _rr_fl is None:
        logger.warning("RR BLOCK: futures limit %s %s rejected — TP/SL on the wrong side of entry", side_lower, spot_symbol)
        return {"rejected": True, "reason": "TP/SL on the wrong side of entry — cannot form a valid bracket", "entryPrice": entry_price_val, "takeProfit": take_profit_price, "stopLoss": stop_loss_price, "hint": "For a long, TP must be above and SL below entry; reverse for a short."}
      _net_rr_fl = net_reward_risk_ratio(
        side_lower, entry_price_val, take_profit_price, stop_loss_price,
        fee_rate=fee_rate, slippage_rate=slippage_rate,
      )
      if _net_rr_fl is None or _net_rr_fl < _req_rr_fl:
        logger.warning(
          "NET RR BLOCK: futures limit %s %s rejected — net reward:risk %.2f (gross %.2f) < %.2f",
          side_lower, spot_symbol, _net_rr_fl or 0.0, _rr_fl, _req_rr_fl,
        )
        return {
          "rejected": True,
          "reason": f"Net reward:risk {(_net_rr_fl or 0.0):.2f} after costs below minimum {_req_rr_fl:.2f}",
          "rr": _rr_fl, "netRr": _net_rr_fl, "minRr": _req_rr_fl,
          "entryPrice": entry_price_val, "takeProfit": take_profit_price, "stopLoss": stop_loss_price,
          "hint": "Use the true structural target and invalidation, then skip the setup if their post-cost payoff is insufficient; do not distort the stop to pass the gate, and do not push the entry farther away to pass it either — distance bought for paper RR costs fills (see edgeReport.executionMap).",
        }

    base_units = contracts * multiplier
    gross_reward = (
      (float(take_profit_price) - entry_price_val) * base_units
      if side_lower == "buy"
      else (entry_price_val - float(take_profit_price)) * base_units
    )
    round_trip_friction = (entry_price_val + float(take_profit_price)) * base_units * (fee_rate + slippage_rate)
    expected_net_profit = gross_reward - round_trip_friction
    expected_roi = expected_net_profit / actual_notional if actual_notional > 0 else None
    if (
      expected_net_profit < cfg.trading.min_net_profit_usd
      and (expected_roi is None or expected_roi < cfg.trading.min_profit_roi_pct)
    ):
      return {
        "rejected": True,
        "reason": "Limit-entry target does not clear the fee/slippage-aware profit floor",
        "expectedNetProfit": expected_net_profit,
        "expectedRoi": expected_roi,
        "roundTripFriction": round_trip_friction,
      }

    _planned_gross_rr = reward_risk_ratio(
      side_lower, entry_price_val, take_profit_price, stop_loss_price,
    )
    _planned_net_rr = net_reward_risk_ratio(
      side_lower, entry_price_val, take_profit_price, stop_loss_price,
      fee_rate=fee_rate, slippage_rate=slippage_rate,
    )
    _planned_max_loss = base_units * (
      abs(entry_price_val - float(stop_loss_price))
      + (entry_price_val + float(stop_loss_price)) * (fee_rate + slippage_rate)
    )
    _entry_context_fl = {
      "policyVersion": "completed-bars-net-rr-directional-risk-v1",
      "model": _trader_model(trader),
      "build": _build_for(trader),
      # Which dual-run trader owns this lifecycle (None = the LLM agent, as before the dual run).
      "trader": None if _trader_name(trader) == "llm" else _trader_name(trader),
      # Leverage applied to this entry (after every cap) — a ratio, published on the closed-trade card.
      "leverage": lev,
      "positionSide": "long" if side_lower == "buy" else "short",
      "entryPrice": entry_price_val,
      "takeProfitPrice": float(take_profit_price),
      "stopLossPrice": float(stop_loss_price),
      "notionalUsd": actual_notional,
      "plannedGrossRr": _planned_gross_rr,
      "plannedNetRr": _planned_net_rr,
      "plannedMaxLossUsd": _planned_max_loss,
      "confidence": confidence,
      # The regime-adjusted confidence floor this call had to clear (edge.confidence_edge_stats).
      "minConfidence": _eff_min_fl,
      # HOW this trade was sized, from the values the code used (equity at placement, every factor and
      # every contract stage). Total by construction: a failure is a WARNING and None, never a refusal.
      # Local memory only — the dashboard publisher is whitelist-based and never publishes it.
      "sizing": sizing_breakdown(
        equity_usd=snapshot.total_usdt,
        eff_risk_frac=_effective_risk_fraction(),
        vol_scale=_vol_scale_fl,
        soft=_soft_fl,
        quality=_quality_fl,
        quality_floor=cfg.trading.size_quality_floor,
        family_measured=_family_measured_fl,
        family_explore=_family_explore_fl,
        family_judged_on=_stake_fl,
        atr_scale=_atr_scale_fl,
        risk_scale=_risk_scale_fl,
        conc_scale=_conc_scale,
        contract_stages=_contract_stages_fl,
        lot_floored=_min_lot_floored,
        planned_max_loss_usd=_planned_max_loss,
        gross_risk_usd=base_units * abs(entry_price_val - float(stop_loss_price)),
      ),
      # How stretched the entry was vs the 15m VWAP (ATR units) — stamped so the post-trade entry-quality
      # review can tell a well-timed pullback entry from a late chase, with no hard gate at entry time.
      "entryExtensionAtr": overextension_atr(
        side_lower, entry_price_val, _g_fl.get("intraday_vwap"), _g_fl.get("intraday_atr_abs"),
      ),
      # The LIVE price when the call was made — not the limit price. Signal edge must be measured from
      # here or the resting discount is scored as prediction (see edge.signal_edge_stats).
      "marketPriceAtSignal": current_price,
      # ...and the market it was read from, so settle_signal_probes (which walks placed trades too)
      # settles this row on the SAME market — never the perp/spot basis scored as a return.
      "priceSource": _price_source,
      # Which playbook this trade belongs to, so signal edge can be scored per family.
      "setupFamily": _family_fl,
      # The funding rate and the contract's OWN settlement clock at the call, so the carry hold and
      # replays know which settlement this trade was opened for (KuCoin: 1h/4h/8h per contract).
      "funding": entry_funding_stamp(_g_fl),
      # Who was hitting the tape when the call was made. Stamped here as well as on the standalone
      # probe because settle_signal_probes also walks placed trades, and edge.taker_flow_edge_stats
      # can only ask "does flow agreement predict?" of calls that carry a reading.
      "takerFlow": _taker_flow_reading(spot_symbol),
      # The MARKET this entry was taken in (see analytics.market_state) — carried to the exit probe so
      # the trail's record can be split by market state (edge.exit_discipline_stats.trailByMarketState).
      "marketState": _market_state_fl,
      # The judge's blind read of this call (src/judge.py), the same stamp as on its probe. Report-only.
      "judge": _judge_fl,
      # Stop geometry actually used, so post-trade review can tell a noise-floored stop from the
      # model's original and judge whether the floor is set where it needs to be.
      "stopAtrMult": (
        abs(entry_price_val - float(stop_loss_price)) / float(_g_fl["intraday_atr_abs"])
        if _to_float(_g_fl.get("intraday_atr_abs")) else None
      ),
      "stopFloorApplied": bool(_stop_floor_fl.get("applied")),
      "plannedStopBeforeFloor": _stop_floor_fl.get("plannedStop"),
      "regime": {
        key: _g_fl.get(key)
        for key in (
          "daily_bias", "daily_bias_raw", "daily_exhausted", "daily_trend_weak",
          "intraday_bias_4h", "intraday_bias_1h", "intraday_bias_15m",
          "market_regime", "strength", "daily_atr_pct", "intraday_atr_pct",
        )
      },
    }

    expiry_ts = int(time.time()) + int(cfg.trading.entry_limit_expiry_minutes * 60)
    pending_protection = {"takeProfitPrice": take_profit_price, "stopLossPrice": stop_loss_price}
    # Attach TP/SL to the entry itself (KuCoin st-orders) when both are supplied, so a limit fill that
    # happens minutes later — between agent runs — is protected the instant it fills, not on the next run.
    _use_bracket = (
      cfg.trading.atomic_bracket_enabled
      and take_profit_price is not None and stop_loss_price is not None
    )
    note = (
      f"Futures limit {side_lower} placed at {entry_price_val} (current {current_price:.4f}, {deviation*100:.2f}% away). "
      f"Order expires in {cfg.trading.entry_limit_expiry_minutes:.0f}min if unfilled. "
      + ("TP/SL are ATTACHED to the order and arm automatically on fill — no action needed unless you want to revise them."
         if _use_bracket else
         "On next run: check open positions — if filled, place bracket TP/SL with place_futures_stop_order.")
    )
    # Where this limit sits in the bot's own execution map (fill rate and realized R by resting distance).
    # A mirror of its record, never a rule — and total: a failure only drops the sentence.
    try:
      _xm_note_fl = execution_bucket_note(
        _edge_state().get("execution_map"), side_lower, entry_price_val, current_price,
        _g_fl.get("intraday_atr_pct"),
        crossed_net_rr=_xm_stamp_fl.get("crossed_net_rr"), rr_floor=cfg.trading.min_futures_rr,
      )
      if _xm_note_fl:
        note = f"{note} {_xm_note_fl}"
    except Exception as _xm_exc:
      logger.warning("EXECUTION MAP NOTE lost for %s (%s) — the order is unaffected", spot_symbol, _xm_exc)

    def _submit(oq: KucoinFuturesOrderRequest) -> Dict[str, Any]:
      """Place only an exchange-atomic entry bracket; never fall back to naked exposure."""
      if not _use_bracket:
        raise RuntimeError("Atomic TP/SL bracket is unavailable")
      r = kucoin_futures.place_bracket_order(
        oq, take_profit_price, stop_loss_price, stop_price_type="MP",
      ).__dict__
      r["bracketAttached"] = True
      return r

    def _build_limit_order(mode: str | None) -> KucoinFuturesOrderRequest:
      mode_norm = None
      auto_deposit = None
      if mode:
        mode_norm = mode.upper()
        if mode_norm == "ISOLATED":
          auto_deposit = False
      return KucoinFuturesOrderRequest(
        symbol=futures_symbol,
        side=side_lower,
        type="limit",
        leverage=str(int(lev)),
        size=str(contracts),
        price=str(entry_price_val),
        clientOid=f"traide-entry-{uuid.uuid4().hex[:24]}",
        marginMode=mode_norm,
        autoDeposit=auto_deposit,
        reduceOnly=False,
      )

    if snapshot.paper_trading:
      order_req = _build_limit_order(None)
      _runtime_futures_pending[order_req.clientOid] = {
        "orderId": order_req.clientOid, "clientOid": order_req.clientOid,
        "symbol": futures_symbol, "side": side_lower, "price": entry_price_val,
        "size": contracts, "reduceOnly": False,
        "createdAt": int(time.time() * 1000),
      }
      record = memory.record_trade(
        spot_symbol, side_lower, actual_notional, paper=True, price=entry_price_val,
        size=contracts * multiplier, venue="futures", filled=False, track_position=False,
        client_oid=order_req.clientOid,
        entry_context=_entry_context_fl,
      )
      decision = None
      if confidence is not None:
        decision = memory.log_decision(spot_symbol, f"futures_{side_lower}_limit", float(confidence), rationale or "paper futures limit entry", paper=True, leverage=lev, trader=_trader_name(trader))
      return {
        "paper": True,
        "pendingLimitEntry": True,
        "orderRequest": order_req.__dict__,
        "entryPrice": entry_price_val,
        "currentPrice": current_price,
        "deviationPct": round(deviation * 100, 3),
        "contracts": contracts,
        "futuresSymbol": futures_symbol,
        "appliedLeverage": lev,
        "leverageClampedFrom": lev_requested if leverage_clamped else None,
        "expiresAt": expiry_ts,
        "pendingProtection": pending_protection,
        "tradeRecord": record,
        "decisionLog": decision,
        "note": note,
      }

    # Detect margin mode from existing position if available
    margin_mode: str | None = None
    try:
      position_info = kucoin_futures.get_position(futures_symbol)
      if isinstance(position_info, dict) and "crossMode" in position_info:
        margin_mode = "cross" if position_info.get("crossMode") else "isolated"
    except Exception:
      pass
    # Honor the configured margin mode (default cross); "auto" preserves the existing position's mode.
    if _futures_margin_mode in ("cross", "isolated"):
      margin_mode = _futures_margin_mode
    elif margin_mode is None:
      margin_mode = "cross"

    order_req = _build_limit_order(margin_mode)
    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        final_entry_book = _refresh_live_futures_truth()
        if final_entry_book.get("error"):
          return {"rejected": True, "reason": final_entry_book["error"]}
        if final_entry_book.get("fingerprint") != initial_entry_fingerprint:
          return {
            "rejected": True,
            "reason": "Account positions, protection, pending orders, or equity changed while this entry was being prepared",
            "hint": "Refresh analysis and size from the latest complete snapshot before retrying.",
          }
        final_equity = float(final_entry_book.get("futuresEquity") or 0.0)
        if initial_entry_equity > 0 and final_equity < initial_entry_equity * 0.995:
          return {
            "rejected": True,
            "reason": "Live futures equity fell materially while this entry was being prepared",
            "hint": "Recompute the lifecycle risk budget from the latest account equity.",
          }
        try:
          kucoin_futures.set_margin_mode(futures_symbol, margin_mode)
        except Exception as exc:
          logger.warning("set_margin_mode failed (continuing): %s", exc)
        _apply_cross_leverage(futures_symbol, lev, margin_mode)
        res = _submit(order_req)
    except Exception as exc:
      _runtime_futures_pending[order_req.clientOid] = {
        "clientOid": order_req.clientOid,
        "symbol": futures_symbol, "side": side_lower, "price": entry_price_val,
        "size": contracts, "reduceOnly": False, "acknowledgementUncertain": True,
        "createdAt": int(time.time() * 1000),
      }
      uncertain_result: Dict[str, Any] = {
        "uncertain": True,
        "pendingLimitEntry": True,
        "reason": f"Atomic bracket acknowledgement was ambiguous: {exc}",
        "futuresSymbol": futures_symbol,
        "orderRequest": order_req.__dict__,
        "hint": "Do NOT retry in this run. Check live pending orders/position on the next poll; no plain fallback was attempted.",
      }
      # The request may have reached the exchange. Persist the intent by clientOid so a later fill
      # can be promoted and attributed; unfilled records do not consume trade caps/cooldowns.
      try:
        uncertain_context = dict(_entry_context_fl)
        uncertain_context["acknowledgementUncertain"] = True
        uncertain_result["tradeRecord"] = memory.record_trade(
          spot_symbol, side_lower, actual_notional, paper=False,
          price=entry_price_val, size=contracts * multiplier, venue="futures", filled=False,
          track_position=False, client_oid=order_req.clientOid,
          entry_context=uncertain_context,
        )
      except Exception as memory_exc:
        logger.error("Unable to persist ambiguous futures entry %s: %s", order_req.clientOid, memory_exc)
        uncertain_result["memoryError"] = str(memory_exc)
      return uncertain_result

    # Exchange acknowledgement is authoritative. Register the pending order before optional local
    # logging so a disk/memory failure can never make the model retry an already-live entry.
    _runtime_oid = str(res.get("orderId") or res.get("clientOid") or order_req.clientOid)
    _runtime_futures_pending[_runtime_oid] = {
      "orderId": res.get("orderId"), "clientOid": res.get("clientOid") or order_req.clientOid,
      "symbol": futures_symbol, "side": side_lower, "price": entry_price_val,
      "size": contracts, "reduceOnly": False,
      "createdAt": int(time.time() * 1000),
    }
    try:
      res["tradeRecord"] = memory.record_trade(
        spot_symbol, side_lower, actual_notional, paper=False,
        price=entry_price_val, size=contracts * multiplier, venue="futures", filled=False,
        track_position=False, order_id=res.get("orderId"),
        client_oid=res.get("clientOid") or order_req.clientOid,
        entry_context=_entry_context_fl,
      )
      if confidence is not None:
        res["decisionLog"] = memory.log_decision(spot_symbol, f"futures_{side_lower}_limit", float(confidence), rationale or "live futures limit entry", paper=False, leverage=lev, trader=_trader_name(trader))
    except Exception as exc:
      logger.error("Live futures entry %s was placed but local memory logging failed: %s", _runtime_oid, exc)
      res["memoryError"] = str(exc)
    res["pendingLimitEntry"] = True
    res["entryPrice"] = entry_price_val
    res["currentPrice"] = current_price
    res["deviationPct"] = round(deviation * 100, 3)
    res["contracts"] = contracts
    res["futuresSymbol"] = futures_symbol
    res["appliedLeverage"] = lev
    res["leverageClampedFrom"] = lev_requested if leverage_clamped else None
    res["expiresAt"] = expiry_ts
    res["pendingProtection"] = pending_protection
    res["note"] = note
    return res

  @function_tool
  async def place_futures_limit_order(
    symbol: str,
    side: str,
    notional_usd: float,
    entry_price: float,
    leverage: float = 1.0,
    size_override: float | None = None,
    confidence: float | None = None,
    rationale: str | None = None,
    take_profit_price: float | None = None,
    stop_loss_price: float | None = None,
    setup_family: str | None = None,
  ) -> Dict[str, Any]:
    """Place a futures limit entry order at a technically derived target price.
    Use for new entries where you want to wait for price to reach a key level
    (EMA resistance/support, Bollinger Band, swing high/low, VWAP) before entering.

    ALWAYS pass `setup_family` — which PLAYBOOK this trade belongs to. One of:
      "funding_carry" — taking the side that is PAID by the funding transfer at each settlement, on the
                        contract's own clock (futures.fundingIntervalHours: 1h, 4h or 8h). analyze_market_context
                        reports futures.fundingSetup when the rate is extreme enough to matter. It is
                        still a DIRECTIONAL trade (one leg, no hedge): the price move is usually larger
                        than the transfer and the paying side is often the one price favours, so it
                        needs a direction case of its own (the crowded side starting to unwind). The
                        funding only adds if the position is open at a settlement.
                        Because its payoff is not the trend continuing, it (and "macro_event") is also
                        the only way past the daily-exhaustion gate — but only when fundingSetup is
                        actually present and pays the side you are entering.
      "continuation"  — trading with an established trend (timeframes agree, you expect it to persist)
      "fade_extreme"  — fading a stretched move back toward value (oversold bounce, overbought fade)
      "breakout"      — entering on a break of a range/level, expecting expansion
      "range_edge"    — buying support / selling resistance inside a defined range
      "other"         — none of the above
    Each family keeps its OWN measured forward-return score (edgeReport.signalEdge.by_family), and
    risk flows toward whichever is currently paying its costs. This is how the bot learns which
    approach works in the current market without anyone hand-picking one — so label honestly. A
    mislabelled trade corrupts the scoreboard that decides where your risk goes.
    May rest away from price, or cross the live price by up to the marketable band
    (MARKETABLE_ENTRY_MAX_DEV_PCT) to fill now. The post-cost RR gate still runs on the price
    actually paid; choose between resting and crossing from edgeReport.executionMap.
    Futures market orders are reserved for closes and emergencies.
    ALWAYS pass take_profit_price AND stop_loss_price: they are attached to the order and arm
    automatically the instant it fills (KuCoin st-orders), so the position is never left unprotected
    in the gap before your next run. Decide the best entry, TP and SL together, up front."""
    result = await _place_futures_limit_order_impl(
      symbol=symbol,
      side=side,
      notional_usd=notional_usd,
      entry_price=entry_price,
      leverage=leverage,
      size_override=size_override,
      confidence=confidence,
      rationale=rationale,
      take_profit_price=take_profit_price,
      stop_loss_price=stop_loss_price,
      setup_family=setup_family,
    )
    # Gate scoreboard (2026-09-25): a refusal by a gate that judged the call used to leave no evidence
    # at all — the gates return before the signal probe. Record it (report-only, its own bucket) and
    # hand back the refusal exactly as the body returned it. Total: _record_gate_refusal never raises.
    _record_gate_refusal(result, symbol, side, setup_family, confidence)
    if isinstance(result, dict) and result.get("gate") == "trader_conflict":
      # The coin is another dual-run trader's lifecycle, so no order — but the call itself is still a direction
      # call, and Jev's calls on the LLM's coins ARE recorded (its shadow path). Record this one the same way
      # (same gates, same probe, no order), so neither trader's record depends on which coins the other held.
      try:
        shadow = await _place_futures_limit_order_impl(
          symbol=symbol, side=side, notional_usd=notional_usd, entry_price=entry_price, leverage=leverage,
          size_override=size_override, confidence=confidence, rationale=rationale,
          take_profit_price=take_profit_price, stop_loss_price=stop_loss_price, setup_family=setup_family,
          dry_run=True,
        )
        _record_gate_refusal(shadow, symbol, side, setup_family, confidence)
        result = {**result, "callRecorded": bool(isinstance(shadow, dict) and shadow.get("probeRecorded"))}
      except Exception as exc:
        logger.warning("TRADER CONFLICT: %s %s call not recorded (%s)", symbol, side, exc)
    return result

  async def _place_futures_stop_order_impl(
    symbol: str,
    side: str,
    leverage: float,
    size: float | None = None,
    stop_price: float | None = None,
    stop: str | None = None,
    stop_price_type: str | None = None,
    take_profit_price: float | None = None,
    stop_loss_price: float | None = None,
    reduce_only: bool | None = None,
    close_order: bool | None = None,
    order_type: str = "limit",
    limit_price: float | None = None,
    client_oid: str | None = None,
  ) -> Dict[str, Any]:
    """Place a futures stop/TP/SL order (works for reduce-only hedges)."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    requested_symbol = symbol
    symbol = _resolve_allowed_spot_symbol(symbol, allowed_symbols)
    if not symbol:
      symbol = _repair_allowed_symbol(requested_symbol)
    if not symbol:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols), "requested": requested_symbol}
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    futures_symbol = _to_futures_symbol(symbol)
    if not futures_symbol:
      return {"error": "Invalid symbol for futures", "symbol": symbol}
    try:
      lev = float(leverage or 0)
    except Exception:
      return {"error": "Invalid leverage"}
    if lev <= 0 or lev > snapshot.max_leverage:
      lev = min(max(1.0, lev), snapshot.max_leverage)
    if size is None or size <= 0:
      return {"error": "size required and >0"}
    contract = _get_contract_spec(futures_symbol)
    contract_max_leverage = _to_float(contract.get("maxLeverage")) if contract else None
    if contract_max_leverage:
      lev = min(lev, contract_max_leverage)
    multiplier = _to_float(contract.get("multiplier")) if contract else None
    lot_size = int(contract.get("lotSize") or 1) if contract else 1
    if multiplier is None or multiplier <= 0:
      return {"error": "Invalid contract multiplier for stops", "contract": contract}
    contracts_raw = float(size) / multiplier
    lot = max(1, lot_size)
    contracts = int(math.ceil(contracts_raw / lot) * lot)
    if contracts <= 0:
      return {"error": "Computed contract size <=0", "contracts": contracts, "baseSize": size, "multiplier": multiplier}
    stop_price_str = f"{stop_price}" if stop_price is not None else None
    tp_str = f"{take_profit_price}" if take_profit_price is not None else None
    sl_str = f"{stop_loss_price}" if stop_loss_price is not None else None

    margin_mode: str | None = None
    try:
      position_info = kucoin_futures.get_position(futures_symbol)
      if isinstance(position_info, dict) and "crossMode" in position_info:
        margin_mode = "cross" if position_info.get("crossMode") else "isolated"
    except Exception as exc:
      logger.warning("Futures position lookup failed for stop order; margin mode unknown: %s", exc)
    if _futures_margin_mode in ("cross", "isolated"):
      margin_mode = _futures_margin_mode

    margin_mode_norm = margin_mode.upper() if margin_mode else None
    order_req = KucoinFuturesOrderRequest(
      symbol=futures_symbol,
      side="buy" if side == "buy" else "sell",
      type="limit" if order_type == "limit" else "market",
      leverage=str(int(lev)),
      size=f"{contracts}",
      price=f"{limit_price}" if limit_price is not None else None,
      clientOid=client_oid or str(uuid.uuid4()),
      stop=stop,
      stopPriceType=stop_price_type,
      stopPrice=stop_price_str,
      reduceOnly=reduce_only,
      closeOrder=close_order,
      takeProfitPrice=tp_str,
      stopLossPrice=sl_str,
      marginMode=margin_mode_norm,
      autoDeposit=False if margin_mode_norm == "ISOLATED" else None,
    )
    if snapshot.paper_trading:
      return {"paper": True, "orderRequest": order_req.__dict__}
    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        if not reduce_only and not close_order:
          try:
            kucoin_futures.set_margin_mode(futures_symbol, margin_mode_norm or "CROSS")
          except Exception as exc:
            logger.warning("set_margin_mode failed for stop order (continuing): %s", exc)
          _apply_cross_leverage(futures_symbol, lev, margin_mode, context="stop order")
        res = kucoin_futures.place_order(order_req).__dict__
      res["orderRequest"] = order_req.__dict__
      return res
    except Exception as exc:
      return {"error": str(exc), "orderRequest": order_req.__dict__}

  @function_tool
  async def place_futures_stop_order(
    symbol: str,
    side: str,
    leverage: float,
    size: float | None = None,
    stop_price: float | None = None,
    stop: str | None = None,
    stop_price_type: str | None = None,
    take_profit_price: float | None = None,
    stop_loss_price: float | None = None,
    reduce_only: bool | None = None,
    close_order: bool | None = None,
    order_type: str = "limit",
    limit_price: float | None = None,
    client_oid: str | None = None,
  ) -> Dict[str, Any]:
    """Place a futures stop/TP/SL order (works for reduce-only hedges)."""
    _foreign_st = _not_yours(symbol)
    if _foreign_st:
      return _foreign_st
    return await _place_futures_stop_order_impl(
      symbol=symbol,
      side=side,
      leverage=leverage,
      size=size,
      stop_price=stop_price,
      stop=stop,
      stop_price_type=stop_price_type,
      take_profit_price=take_profit_price,
      stop_loss_price=stop_loss_price,
      reduce_only=reduce_only,
      close_order=close_order,
      order_type=order_type,
      limit_price=limit_price,
      client_oid=client_oid,
    )

  @function_tool
  async def cancel_futures_order(order_id: str, symbol: str | None = None) -> Dict[str, Any]:
    """Cancel a futures order (stop or regular) by orderId."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    _foreign = _cancel_not_yours(order_id, symbol)
    if _foreign:
      return _foreign
    if snapshot.paper_trading:
      _runtime_futures_pending.pop(str(order_id), None)
      return {"paper": True, "cancelled": {"orderId": order_id, "symbol": symbol}}
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    candidate = None
    for order in list(_runtime_futures_pending.values()) + list(snapshot.futures_pending_orders or []):
      if not isinstance(order, dict):
        continue
      refs = {str(order.get(key) or "") for key in ("id", "orderId", "clientOid")}
      if str(order_id) in refs:
        candidate = dict(order)
        break
    if candidate and not candidate.get("createdAt"):
      with memory._lock:
        trades = list(memory._read().get("trades") or [])
      for trade in reversed(trades):
        if str(order_id) in {str(trade.get("orderId") or ""), str(trade.get("clientOid") or "")}:
          candidate["createdAt"] = int(float(trade.get("ts") or 0) * 1000)
          candidate.setdefault("clientOid", trade.get("clientOid"))
          break
    if candidate:
      normalized = _normalize_symbol(str(candidate.get("symbol") or symbol or ""))
      lease_reason = entry_cancel_guard_reason(
        candidate,
        _gate_for(normalized),
        lease_minutes=cfg.trading.entry_limit_expiry_minutes,
      )
      if lease_reason:
        return {"rejected": True, "reason": lease_reason, "orderId": order_id, "symbol": normalized}
    try:
      with _exchange_write_lock():
        authority_error = _authority_error()
        if authority_error:
          return {"rejected": True, "reason": authority_error}
        res = kucoin_futures.cancel_order(order_id, symbol=symbol)
      _runtime_futures_pending.pop(str(order_id), None)
      # Some snapshots key an order by clientOid while cancellation uses exchange orderId.
      for _key, _order in list(_runtime_futures_pending.items()):
        if str(_order.get("id") or _order.get("orderId") or "") == str(order_id):
          _runtime_futures_pending.pop(_key, None)
      return {"cancelled": res, "orderId": order_id, "symbol": symbol}
    except Exception as exc:
      return {"error": str(exc), "orderId": order_id, "symbol": symbol}

  @function_tool
  async def list_futures_stop_orders(status: str = "active", symbol: str | None = None) -> Dict[str, Any]:
    """List futures stop orders; status: active/done. symbol may be 'DASH-USDT' or 'DASHUSDTM'."""
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    # The exchange takes only the contract name ('DASHUSDTM'); the model speaks 'DASH-USDT'. Sending
    # the raw symbol failed with '100003 Contract parameter invalid' on EVERY filtered check — 9 times
    # in two days, each in the run that had just closed, entered or tightened that symbol. So the call
    # is made UNFILTERED (the same single API call) and filtered here on the resolved contract. The
    # resolver maps coins outside the universe through the live contract list too, so leftover stops
    # on a coin the bot has since removed can still be listed.
    target = None
    if symbol:
      target, err = _resolve_futures_symbol(symbol)
      if err or not target:
        return {"error": err or f"Cannot map '{symbol}' to a futures contract", "status": status,
                "requested": symbol}
    try:
      orders = kucoin_futures.list_stop_orders(status=status)
    except Exception as exc:
      return {"error": str(exc), "status": status, "symbol": target, "requested": symbol}
    if target:
      orders = [
        o for o in (orders or [])
        if isinstance(o, dict) and str(o.get("symbol") or "").strip().upper() == target
      ]
    return {"orders": orders, "status": status, "symbol": target, "requested": symbol}

  @function_tool
  async def list_futures_positions(status: str | None = None) -> Dict[str, Any]:
    """List current futures positions (live fetch; falls back to snapshot)."""
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    try:
      positions = kucoin_futures.list_positions(status=status)
      return {"positions": positions, "status": status}
    except Exception as exc:
      return {"error": str(exc), "status": status, "snapshotPositions": snapshot.futures_positions}


  # ── Fills & closed positions ────────────────────────────────────────────────────────────────────
  @function_tool
  async def get_recent_fills(venue: str = "all", symbol: str | None = None) -> Dict[str, Any]:
    """Get recent trade fills (executions) including those from triggered stop orders. venue: 'spot', 'futures', or 'all'."""
    result: Dict[str, Any] = {}
    resolved = _resolve_allowed_spot_symbol(symbol, allowed_symbols) if symbol else None
    if venue in ("all", "spot"):
      try:
        spot_fills = kucoin.get_fills(symbol=resolved, page_size=30)
        result["spotFills"] = spot_fills
      except Exception as exc:
        result["spotFillsError"] = str(exc)
    if venue in ("all", "futures"):
      if not cfg.kucoin_futures.enabled or not kucoin_futures:
        result["futuresFillsError"] = "Futures disabled"
      else:
        futures_sym = _to_futures_symbol(resolved) if resolved else None
        try:
          futures_fills = kucoin_futures.get_fills(symbol=futures_sym, page_size=30)
          result["futuresFills"] = futures_fills
        except Exception as exc:
          result["futuresFillsError"] = str(exc)
    return result

  @function_tool
  async def get_closed_positions(symbol: str | None = None) -> Dict[str, Any]:
    """Get closed futures positions with realized PnL. Shows positions that were closed (by TP/SL triggers, manual close, or liquidation)."""
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    futures_sym = None
    if symbol:
      resolved = _resolve_allowed_spot_symbol(symbol, allowed_symbols)
      futures_sym = _to_futures_symbol(resolved) if resolved else None
    try:
      closed = kucoin_futures.get_position_history(symbol=futures_sym, page_size=20)
      return {"closedPositions": closed}
    except Exception as exc:
      return {"error": str(exc)}

  _active_contracts_cache: Dict[str, Any] = {"ts": 0.0, "symbols": None}

  def _active_contract_symbols() -> set[str] | None:
    """Set of live KuCoin perpetual symbols, cached 1h. None = lookup unavailable (fail open)."""
    now = time.time()
    if _active_contracts_cache["symbols"] is not None and now - _active_contracts_cache["ts"] < 3600:
      return _active_contracts_cache["symbols"]
    if not kucoin_futures:
      return None
    try:
      contracts = kucoin_futures.list_active_contracts()
      symbols = {str(c.get("symbol") or "").strip().upper() for c in contracts if isinstance(c, dict)}
      symbols.discard("")
      if symbols:
        _active_contracts_cache["symbols"] = symbols
        _active_contracts_cache["ts"] = now
        return symbols
    except Exception as exc:
      logger.debug("Active-contract list unavailable (symbol validation fails open): %s", exc)
    return _active_contracts_cache["symbols"]

  def _resolve_futures_symbol(symbol: str) -> tuple[str | None, str | None]:
    """Resolve flexible symbol input to a futures contract symbol. Returns (futures_sym, error_msg).

    Raw '*USDTM' input used to be passed to the API verbatim, so malformed variants
    ('SOL-USDTM', 'BTCUSDTM' — KuCoin's BTC perp is XBTUSDTM) burned doomed API calls that
    surfaced as opaque '200003 Invalid symbol' / '404000' decision errors. Normalize first,
    then validate against the live contract list (fail-open if the list is unavailable).
    """
    upper = (symbol or "").upper().strip().replace("-", "").replace("/", "").replace("_", "")
    if upper.endswith("USDTM"):
      if upper.startswith("BTC"):
        upper = "XBT" + upper[3:]
      active = _active_contract_symbols()
      if active is not None and upper not in active:
        return None, f"No active KuCoin perpetual named '{upper}'"
      return upper, None
    spot = _resolve_allowed_spot_symbol(symbol, allowed_symbols)
    if not spot:
      spot = _repair_allowed_symbol(symbol)
    if not spot:
      # Outside the universe: map 'X-USDT' -> 'XUSDTM' and accept it when the exchange lists that
      # contract (fail open if the list is unavailable, like the '*USDTM' branch above). This serves the
      # READ-ONLY data tools only — every order tool resolves through the allowed spot symbols and still
      # refuses a coin outside the universe. Before 2026-09-25 a spot-listed coin the bot had not added
      # yet (KCS, BCH, SPX...) failed here as 'Unknown symbol' 14 times in two days, minutes before the
      # bot traded one of them.
      fallback = _to_futures_symbol(_normalize_symbol(symbol))
      if fallback:
        active = _active_contract_symbols()
        if active is None or fallback in active:
          return fallback, None
      return None, f"Unknown symbol '{symbol}'"
    fsym = _to_futures_symbol(spot)
    return fsym, None if fsym else f"Cannot map '{symbol}' to futures"


  # ── Futures market data & whole-universe screening ──────────────────────────────────────────────
  @function_tool
  async def fetch_funding_rate(symbol: str, history_hours: int = 0) -> Dict[str, Any]:
    """Get current funding rate (and predicted next). Set history_hours > 0 to include recent funding rate history."""
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    fsym, err = _resolve_futures_symbol(symbol)
    if err:
      return {"error": err, "requested": symbol}
    result: Dict[str, Any] = {}
    try:
      result["current"] = kucoin_futures.get_funding_rate(fsym)
    except Exception as exc:
      result["currentError"] = str(exc)
    if history_hours > 0:
      history_hours = min(history_hours, 168)
      end_ms = kucoin._timestamp_ms()
      start_ms = end_ms - history_hours * 3600 * 1000
      try:
        result["history"] = kucoin_futures.get_funding_rate_history(fsym, start_at=start_ms, end_at=end_ms)
      except Exception as exc:
        result["historyError"] = str(exc)
    result["symbol"] = fsym
    return result

  @function_tool
  async def fetch_open_interest(symbol: str) -> Dict[str, Any]:
    """Get current open interest, mark price, index price, and key contract specs for a futures symbol."""
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    fsym, err = _resolve_futures_symbol(symbol)
    if err:
      return {"error": err, "requested": symbol}
    try:
      contract = kucoin_futures.get_contract_detail(fsym)
      return {
        "symbol": fsym,
        "openInterest": contract.get("openInterest"),
        "markPrice": contract.get("markPrice"),
        "indexPrice": contract.get("indexPrice"),
        "lastTradePrice": contract.get("lastTradePrice"),
        "fundingFeeRate": contract.get("fundingFeeRate"),
        "predictedFundingFeeRate": contract.get("predictedFundingFeeRate"),
        "turnoverOf24h": contract.get("turnoverOf24h"),
        "volumeOf24h": contract.get("volumeOf24h"),
      }
    except Exception as exc:
      return {"error": str(exc), "symbol": fsym}

  @function_tool
  async def scan_futures_market(top_n: int = 15, sort_by: str = "momentum", side: str = "both") -> Dict[str, Any]:
    """Screen the ENTIRE KuCoin USDT-perpetual universe for tradable opportunities RIGHT NOW.

    DISCOVERY tool — the only one that sees the whole market instead of one named symbol. Ranks all
    active perps so you can find the coin that is actually moving, beyond the current list. It pre-applies
    the same code-level quality bars the entry gates enforce (a 24h-turnover liquidity floor and the
    minimum listing age), so every result is liquid and mature enough to consider — no fresh micro-caps.
    Use it every research run: scan, then validate the best candidates with analyze_market_context /
    fetch_futures_orderbook before add_coin.

    Contracts this bot cannot trade (no live spot pair — execution here is spot-anchored) are left out
    of `results` and named in `excluded`. A row with `quarantined` (remainingHours) or
    `lastAnalysisFailure` (retryAfter / retryInHours) will fail validation again until then — skip it.

    Args:
      top_n: how many to return (max 40).
      sort_by: 'momentum' (largest absolute 24h move, default), 'gainers', 'losers', or 'volume'.
      side: 'both' (default), 'long' (up movers only) or 'short' (down movers only). In a bearish BTC
            daily, alt LONGs are still blocked by the correlation gate — prefer 'short' or majors then.
    """
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    try:
      contracts = kucoin_futures.list_active_contracts()
    except Exception as exc:
      return {"error": f"Could not fetch active contracts: {exc}"}
    screened = _screen_contracts(
      contracts,
      min_turnover=cfg.trading.screener_min_turnover_usd_24h,
      min_age_days=cfg.trading.min_futures_listing_age_days,
      now=time.time(),
      sort_by=sort_by,
      side=side,
      top_n=top_n,
      max_abs_change_pct=cfg.trading.max_24h_volatility_pct,
      # The SAME reachability check add_coin applies (fail open: None keeps the row).
      tradeable=_tradeable_by_bot,
    )
    # What the bot already knows about each row, at zero extra API calls: the adaptive ATR quarantine
    # (add_coin refuses these until it expires) and the last data-quality failure of
    # analyze_market_context with its evidence-derived retry time. Rows are ANNOTATED, never dropped —
    # the unchanged gates decide. Live 09-23/24: ONE, 4, POWER and MUBARAK were re-analysed while
    # quarantined, and TAKE's 1h candle gaps were hit ~1.4 times per run for ~6 hours.
    try:
      _quarantined = {q.get("symbol"): q for q in memory.get_quarantined_coins()}
      _failures = memory.analysis_failures()
      _now_scan = time.time()
      for _row in screened.get("results") or []:
        _q = _quarantined.get(_row.get("symbol"))
        if _q:
          _row["quarantined"] = True
          _row["remainingHours"] = _q.get("remainingHours")
        _f = _failures.get(_row.get("symbol"))
        if _f:
          _row["lastAnalysisFailure"] = _f.get("reason")
          _row["retryAfter"] = _f.get("retryAfter")
          _row["retryInHours"] = round(max(0.0, float(_f.get("retryAfter") or 0) - _now_scan) / 3600.0, 1)
    except Exception as exc:
      logger.warning("SCAN ANNOTATION: quarantine/data-quality flags unavailable this scan (%s)", exc)
    screened.update({
      "minTurnoverUsd": cfg.trading.screener_min_turnover_usd_24h,
      "minAgeDays": cfg.trading.min_futures_listing_age_days,
      "maxAbsChangePct24h": cfg.trading.max_24h_volatility_pct,
      "sortBy": sort_by,
      "side": side,
      "note": (
        "Results cleared the liquidity + listing-age bars. Validate a candidate with "
        "analyze_market_context/fetch_futures_orderbook before add_coin. Entry gates (daily/1h/RR/correlation) "
        "still apply at trade time — in a bearish BTC daily, alt LONGs stay blocked, so prefer shorts or majors. "
        "'excluded' names contracts this bot cannot add or trade (no spot pair); do not research them. "
        "A row marked quarantined or lastAnalysisFailure will fail validation again before its "
        "remainingHours / retryInHours — pick another."
      ),
    })
    return screened

  @function_tool
  async def fetch_futures_orderbook(symbol: str, depth: int = 20) -> Dict[str, Any]:
    """Fetch futures level2 orderbook snapshot (depth 20 or 100). Use to assess futures-specific liquidity and support/resistance."""
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    fsym, err = _resolve_futures_symbol(symbol)
    if err:
      return {"error": err, "requested": symbol}
    depth_safe = 20 if depth <= 20 else 100
    try:
      ob = kucoin_futures.get_orderbook(fsym, depth=depth_safe)
      return normalize_orderbook(ob, depth_safe, fsym)
    except Exception as exc:
      return {"error": str(exc), "symbol": fsym}

  @function_tool
  async def fetch_futures_mark_price(symbol: str) -> Dict[str, Any]:
    """Get current mark price and index price for a futures contract. The basis (mark - index) reveals futures premium/discount and market sentiment."""
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    fsym, err = _resolve_futures_symbol(symbol)
    if err:
      return {"error": err, "requested": symbol}
    try:
      data = kucoin_futures.get_mark_price(fsym)
      mark = float(data.get("value") or 0)
      index = float(data.get("indexPrice") or 0)
      basis = mark - index if mark and index else None
      basis_pct = (basis / index * 100) if basis is not None and index else None
      return {
        "symbol": fsym,
        "markPrice": mark,
        "indexPrice": index,
        "basis": round(basis, 6) if basis is not None else None,
        "basisPct": round(basis_pct, 4) if basis_pct is not None else None,
        "timePoint": data.get("timePoint"),
      }
    except Exception as exc:
      return {"error": str(exc), "symbol": fsym}

  @function_tool
  async def fetch_futures_candles(
    symbol: str,
    interval: str = "15min",
    lookback_minutes: int = 360,
  ) -> Dict[str, Any]:
    """Fetch futures OHLCV candles. Use to compare futures price action vs spot. Intervals: 1min, 5min, 15min, 30min, 1hour, 2hour, 4hour, 8hour, 12hour, 1day, 1week."""
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    fsym, err = _resolve_futures_symbol(symbol)
    if err:
      return {"error": err, "requested": symbol}
    granularity_map = {
      "1min": 1, "5min": 5, "15min": 15, "30min": 30,
      "1hour": 60, "2hour": 120, "4hour": 240, "8hour": 480,
      "12hour": 720, "1day": 1440, "1week": 10080,
    }
    gran = granularity_map.get(interval)
    if gran is None:
      return {"error": "Invalid interval", "allowed": list(granularity_map.keys())}
    lookback_min = max(1, min(int(lookback_minutes or 0), 10080))
    end_ms = kucoin._timestamp_ms()
    points = min(500, max(1, lookback_min // gran))
    start_ms = end_ms - points * gran * 60 * 1000
    try:
      candles = kucoin_futures.get_candles(fsym, granularity=gran, start_at=start_ms, end_at=end_ms)
      return {
        "symbol": fsym,
        "interval": interval,
        "points": candles[:500],
        "rows": len(candles),
        "note": "Each row: [time_ms, open, high, low, close, volume, turnover]",
      }
    except Exception as exc:
      return {"error": str(exc), "symbol": fsym}

  @function_tool
  async def fetch_contract_details(symbol: str) -> Dict[str, Any]:
    """Get full contract specification: multiplier, lotSize, tickSize, maxLeverage, maxOrderQty, takerFee, makerFee, funding interval, settlement currency, etc."""
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}
    fsym, err = _resolve_futures_symbol(symbol)
    if err:
      return {"error": err, "requested": symbol}
    try:
      return {"symbol": fsym, "contract": kucoin_futures.get_contract_detail(fsym)}
    except Exception as exc:
      return {"error": str(exc), "symbol": fsym}

  async def _set_futures_position_protection_impl(
    symbol: str,
    take_profit_price: float | None = None,
    stop_loss_price: float | None = None,
    stop_price_type: str = "MP",
    cancel_existing: bool = True,
    *,
    trader: Dict[str, Any] | None = None,
  ) -> Dict[str, Any]:
    """Body of the set_futures_position_protection tool. ``trader`` is set only by code callers (a dual-run
    trader re-bracketing its OWN position); the stop stays monotonic whoever calls (it can only tighten)."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    _foreign = _not_yours(symbol, trader)
    if _foreign:
      return _foreign
    requested_symbol = symbol
    symbol = _resolve_allowed_spot_symbol(symbol, allowed_symbols)
    if not symbol:
      symbol = _repair_allowed_symbol(requested_symbol)
    if not symbol:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols), "requested": requested_symbol}
    if not cfg.kucoin_futures.enabled or not kucoin_futures:
      return {"error": "Futures disabled in config"}

    futures_symbol = _to_futures_symbol(symbol)
    if not futures_symbol:
      return {"error": "Invalid symbol for futures", "symbol": symbol}

    tp_val = _to_float(take_profit_price)
    sl_val = _to_float(stop_loss_price)
    if not tp_val and not sl_val:
      return {"error": "At least one of take_profit_price or stop_loss_price is required"}

    price_type = (stop_price_type or "MP").upper()
    if price_type not in {"TP", "MP", "IP"}:
      return {"error": "Invalid stop_price_type", "allowed": ["IP", "MP", "TP"]}

    try:
      position = kucoin_futures.get_position(futures_symbol)
    except Exception as exc:
      return {"error": f"Position lookup failed: {exc}", "symbol": symbol, "futuresSymbol": futures_symbol}

    if not isinstance(position, dict):
      return {"error": "Unexpected position payload", "position": position, "symbol": symbol, "futuresSymbol": futures_symbol}

    current_qty = _to_float(position.get("currentQty"))
    if abs(current_qty) <= 0:
      return {"error": "No open futures position", "symbol": symbol, "futuresSymbol": futures_symbol, "position": position}

    contract = _get_contract_spec(futures_symbol)
    multiplier = _to_float(contract.get("multiplier")) if contract else None
    if multiplier is None or multiplier <= 0:
      return {"error": "Invalid contract multiplier for protection", "contract": contract, "futuresSymbol": futures_symbol}

    base_size = abs(current_qty) * multiplier
    if base_size <= 0:
      return {"error": "Computed protection size <= 0", "currentQty": current_qty, "multiplier": multiplier}

    leverage_val = _to_float(position.get("realLeverage")) or _to_float(position.get("leverage")) or snapshot.max_leverage
    if leverage_val <= 0:
      leverage_val = snapshot.max_leverage or 1.0

    exit_side = "sell" if current_qty > 0 else "buy"
    tp_stop = "up" if current_qty > 0 else "down"
    sl_stop = "down" if current_qty > 0 else "up"

    cancelled: list[Dict[str, Any]] = []
    cancel_errors: list[Dict[str, Any]] = []
    try:
      active_orders = kucoin_futures.list_stop_orders(status="active", symbol=futures_symbol) or []
    except Exception as exc:
      # Replacement without knowing the live stop set is unsafe: we could loosen protection or
      # cancel the wrong lifecycle. Existing exchange protection remains untouched.
      return {"error": f"Unable to verify existing protection: {exc}", "futuresSymbol": futures_symbol}

    tick_size = _to_float(contract.get("tickSize")) if contract else None
    if tick_size and tick_size > 0:
      if sl_val:
        sl_val = _round_price_to_tick(sl_val, tick_size)
      if tp_val:
        tp_val = _round_price_to_tick(tp_val, tick_size)

    mark_price = _to_float(position.get("markPrice")) or _live_entry_price(symbol) or 0.0
    if tp_val and mark_price > 0:
      invalid_tp_side = tp_val <= mark_price if current_qty > 0 else tp_val >= mark_price
      if invalid_tp_side:
        return {
          "error": "Take profit is on the wrong side of the live mark price",
          "takeProfit": tp_val,
          "markPrice": mark_price,
        }
    stop_adjustment = None
    existing_loss_prices = [
      _to_float(order.get("stopPrice"))
      for order in active_orders
      if isinstance(order, dict)
      and str(order.get("side") or "").lower() == exit_side
      and (_order_flag(order.get("reduceOnly")) or _order_flag(order.get("closeOrder")))
      and str(order.get("stop") or "").lower() == sl_stop
      and _to_float(order.get("stopPrice"))
    ]
    if sl_val and existing_loss_prices:
      strongest = max(existing_loss_prices) if current_qty > 0 else min(existing_loss_prices)
      loosens = sl_val < strongest if current_qty > 0 else sl_val > strongest
      if loosens:
        stop_adjustment = {"requested": sl_val, "keptAtLeast": strongest, "reason": "stop protection is monotonic"}
        sl_val = strongest
    if sl_val and mark_price > 0:
      invalid_side = sl_val >= mark_price if current_qty > 0 else sl_val <= mark_price
      if invalid_side:
        return {"error": "Stop loss is already beyond the live mark price", "stopLoss": sl_val, "markPrice": mark_price}

    bracket: Dict[str, Any] = {}
    if sl_val:
      bracket["stopLoss"] = await _place_futures_stop_order_impl(
        symbol=symbol,
        side=exit_side,
        leverage=leverage_val,
        size=base_size,
        stop_price=sl_val,
        stop=sl_stop,
        stop_price_type=price_type,
        reduce_only=True,
        close_order=True,
        order_type="market",
        client_oid=f"{futures_symbol.lower()}-sl-{uuid.uuid4().hex[:12]}",
      )
      if bracket["stopLoss"].get("error"):
        return {
          "error": "Replacement stop placement failed; existing protection was preserved",
          "replacement": bracket["stopLoss"],
          "stopAdjustment": stop_adjustment,
          "cancelledOrders": [],
        }
    if tp_val:
      if cfg.trading.partial_tp_enabled and base_size > 0:
        contract_spec = _get_contract_spec(futures_symbol) or {}
        lot_size = int(contract_spec.get("lotSize") or 1)
        cur_price = mark_price
        reference_entry = _to_float(position.get("avgEntryPrice")) or cur_price
        tp_distance = abs(tp_val - reference_entry) if reference_entry > 0 else 0
        tp1_price = reference_entry + tp_distance * 0.6 * (1 if current_qty > 0 else -1) if tp_distance > 0 else tp_val
        if tick_size and tick_size > 0:
          tp1_price = _round_price_to_tick(tp1_price, tick_size)
        tp2_price = tp_val
        raw_contracts = abs(current_qty)
        size_t1 = int(raw_contracts * 0.6 / lot_size) * lot_size
        size_t2 = int((raw_contracts - size_t1) / lot_size) * lot_size
        tranches_placed = []
        if size_t1 > 0 and ((current_qty > 0 and tp1_price > cur_price) or (current_qty < 0 and tp1_price < cur_price)):
          size_t1_base = size_t1 * multiplier
          res1 = await _place_futures_stop_order_impl(
            symbol=symbol, side=exit_side, leverage=leverage_val, size=size_t1_base,
            stop_price=tp1_price, stop=tp_stop, stop_price_type=price_type,
            reduce_only=True, close_order=False, order_type="market",
            client_oid=f"{futures_symbol.lower()}-tp1-{uuid.uuid4().hex[:12]}",
          )
          tranches_placed.append({"tranche": 1, "contracts": size_t1, "price": tp1_price, "result": res1})
        if size_t2 > 0 and ((current_qty > 0 and tp2_price > cur_price) or (current_qty < 0 and tp2_price < cur_price)):
          size_t2_base = size_t2 * multiplier
          res2 = await _place_futures_stop_order_impl(
            symbol=symbol, side=exit_side, leverage=leverage_val, size=size_t2_base,
            stop_price=tp2_price, stop=tp_stop, stop_price_type=price_type,
            reduce_only=True, close_order=True, order_type="market",
            client_oid=f"{futures_symbol.lower()}-tp2-{uuid.uuid4().hex[:12]}",
          )
          tranches_placed.append({"tranche": 2, "contracts": size_t2, "price": tp2_price, "result": res2})
        if tranches_placed:
          bracket["takeProfit"] = {"staged": True, "tranches": tranches_placed}
        else:
          bracket["takeProfit"] = await _place_futures_stop_order_impl(
            symbol=symbol, side=exit_side, leverage=leverage_val, size=base_size,
            stop_price=tp_val, stop=tp_stop, stop_price_type=price_type,
            reduce_only=True, close_order=True, order_type="market",
            client_oid=f"{futures_symbol.lower()}-tp-{uuid.uuid4().hex[:12]}",
          )
      else:
        bracket["takeProfit"] = await _place_futures_stop_order_impl(
          symbol=symbol,
          side=exit_side,
          leverage=leverage_val,
          size=base_size,
          stop_price=tp_val,
          stop=tp_stop,
          stop_price_type=price_type,
          reduce_only=True,
          close_order=True,
          order_type="market",
          client_oid=f"{futures_symbol.lower()}-tp-{uuid.uuid4().hex[:12]}",
        )

    def _placement_ok(result: Any) -> bool:
      if not isinstance(result, dict) or result.get("error"):
        return False
      if result.get("staged"):
        tranches = result.get("tranches") or []
        return bool(tranches) and all(_placement_ok(item.get("result")) for item in tranches)
      return bool(result.get("paper") or result.get("orderId") or result.get("clientOid"))

    replace_dirs: set[str] = set()
    if sl_val and _placement_ok(bracket.get("stopLoss")):
      replace_dirs.add(sl_stop)
    if tp_val and _placement_ok(bracket.get("takeProfit")):
      replace_dirs.add(tp_stop)
    if cancel_existing:
      for order in active_orders:
        if not isinstance(order, dict) or str(order.get("stop") or "").lower() not in replace_dirs:
          continue
        order_side = str(order.get("side") or "").lower()
        if order_side != exit_side:
          continue
        if not (_order_flag(order.get("reduceOnly")) or _order_flag(order.get("closeOrder"))):
          continue
        order_id = str(order.get("id") or order.get("orderId") or "").strip()
        if not order_id:
          continue
        if snapshot.paper_trading:
          cancelled.append({"paper": True, "orderId": order_id, "symbol": futures_symbol})
          continue
        try:
          with _exchange_write_lock():
            authority_error = _authority_error()
            if authority_error:
              cancel_errors.append({"orderId": order_id, "error": authority_error})
              continue
            res = kucoin_futures.cancel_order(order_id, symbol=futures_symbol)
          cancelled.append({"orderId": order_id, "response": res})
        except Exception as exc:
          cancel_errors.append({"orderId": order_id, "error": str(exc)})

    return {
      "symbol": symbol,
      "futuresSymbol": futures_symbol,
      "positionSide": "long" if current_qty > 0 else "short",
      "positionQty": current_qty,
      "protectionSize": base_size,
      "exitSide": exit_side,
      "cancelledOrders": cancelled,
      "cancelErrors": cancel_errors,
      "bracket": bracket,
      "stopAdjustment": stop_adjustment,
      "position": position,
    }

  @function_tool
  async def set_futures_position_protection(
    symbol: str,
    take_profit_price: float | None = None,
    stop_loss_price: float | None = None,
    stop_price_type: str = "MP",
    cancel_existing: bool = True,
  ) -> Dict[str, Any]:
    """Add or replace TP/SL for an existing open futures position using reduce-only close orders."""
    return await _set_futures_position_protection_impl(
      symbol, take_profit_price, stop_loss_price, stop_price_type, cancel_existing,
    )


  # ── Transfers & account state ───────────────────────────────────────────────────────────────────
  @function_tool
  async def transfer_funds(
    direction: str,
    currency: str = "USDT",
    amount: float = 0.0,
  ) -> Dict[str, Any]:
    """Transfer funds between spot (trade), futures (contract), and financial (earn/pool)."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    dir_norm = (direction or "").lower()
    allowed_dirs = {
      "spot_to_futures",
      "futures_to_spot",
      "financial_to_spot",
      "spot_to_financial",
      "financial_to_futures",
      "futures_to_financial",
    }
    if dir_norm not in allowed_dirs:
      return {"error": "Invalid direction", "allowed": sorted(allowed_dirs)}
    try:
      amt = float(amount or 0)
    except (TypeError, ValueError):
      return {"error": "Invalid amount"}
    if amt <= 0:
      return {"error": "Amount must be positive"}
    amt = math.floor(amt * 1e8) / 1e8

    # Pull fresh balances to avoid stale state.
    spot_accounts = kucoin.get_trade_accounts()
    spot_balance_map: Dict[str, float] = {}
    for bal in spot_accounts:
      spot_balance_map[bal.currency] = spot_balance_map.get(bal.currency, 0.0) + float(bal.available or 0)

    financial_balance_map: Dict[str, float] = {}
    try:
      financial_accounts = kucoin.get_financial_accounts()
      for bal in financial_accounts:
        financial_balance_map[bal.currency] = financial_balance_map.get(bal.currency, 0.0) + float(bal.available or 0)
    except Exception as exc:
      # Keep going; availability checks will fail gracefully if needed.
      financial_accounts = []
      financial_balance_map = {}

    futures_available = 0.0
    futures_overview: Dict[str, Any] | None = None
    if cfg.kucoin_futures.enabled and kucoin_futures:
      try:
        futures_overview = kucoin_futures.get_account_overview()
        futures_available = _to_float(futures_overview.get("availableBalance"))
      except Exception as exc:
        # Record but continue to avoid hard failure.
        futures_overview = {"error": str(exc)}

    route_map = {
      "spot_to_futures": ("trade", "contract"),
      "futures_to_spot": ("contract", "trade"),
      "financial_to_spot": ("financial", "trade"),
      "spot_to_financial": ("trade", "financial"),
      "financial_to_futures": ("financial", "contract"),
      "futures_to_financial": ("contract", "financial"),
    }
    from_acct, to_acct = route_map[dir_norm]
    cur = currency.upper()

    if from_acct == "trade":
      available = spot_balance_map.get(cur, 0.0)
      if amt > available:
        return {"rejected": True, "reason": "Insufficient spot balance", "available": available}
    elif from_acct == "financial":
      available = financial_balance_map.get(cur, 0.0)
      if amt > available:
        return {"rejected": True, "reason": "Insufficient financial balance", "available": available}
    elif from_acct == "contract":
      if not cfg.kucoin_futures.enabled or not kucoin_futures:
        return {"error": "Futures disabled or client unavailable"}
      available = futures_available
      if amt > available:
        return {
          "rejected": True,
          "reason": "Insufficient futures balance",
          "available": available,
          "futuresOverview": futures_overview,
        }

    if snapshot.paper_trading:
      return {
        "paper": True,
        "direction": dir_norm,
        "currency": currency.upper(),
        "amount": amt,
        "from": from_acct,
        "to": to_acct,
        "spotAvailable": spot_balance_map.get(cur, 0.0),
        "financialAvailable": financial_balance_map.get(cur, 0.0),
        "futuresAvailable": futures_available,
      }

    try:
      # Financial/Earn balances often require redemption before they are transferable.
      if dir_norm in {"financial_to_spot", "financial_to_futures"}:
        redeem_res = kucoin.redeem_earn_for_currency(cur, amt)
        if redeem_res.get("error"):
          return {
            "error": redeem_res.get("error"),
            "detail": redeem_res,
            "direction": dir_norm,
            "currency": currency.upper(),
            "amount": amt,
          }

        # After redeem, attempt to ensure funds are in trade (spot) before any futures transfer.
        main_accounts = kucoin.get_accounts("main")
        trade_accounts = kucoin.get_trade_accounts()
        main_available = sum(float(a.available or 0) for a in main_accounts if a.currency == cur)
        trade_available = sum(float(a.available or 0) for a in trade_accounts if a.currency == cur)

        if trade_available < amt and main_available >= amt:
          kucoin.transfer_funds(currency=cur, amount=amt, from_account="main", to_account="trade")
          trade_available = sum(float(a.available or 0) for a in kucoin.get_trade_accounts() if a.currency == cur)

        if dir_norm == "financial_to_spot":
          return {
            "transfer": {"redeem": redeem_res, "spotAvailableAfter": trade_available},
            "method": "redeem->spot",
            "direction": dir_norm,
            "currency": currency.upper(),
            "amount": amt,
            "spotAvailable": trade_available,
            "financialAvailable": financial_balance_map.get(cur, 0.0),
            "futuresAvailable": futures_available,
          }

        # financial_to_futures: move from trade to futures after redeem.
        step2 = kucoin.transfer_funds(currency=cur, amount=amt, from_account="trade", to_account="contract")
        return {
          "transfer": {"redeem": redeem_res, "trade_to_futures": step2},
          "method": "redeem->spot->futures",
          "direction": dir_norm,
          "currency": currency.upper(),
          "amount": amt,
          "spotAvailable": trade_available,
          "financialAvailable": financial_balance_map.get(cur, 0.0),
          "futuresAvailable": futures_available,
          "futuresOverview": futures_overview,
        }

      if dir_norm in {"spot_to_financial", "futures_to_financial"}:
        return {
          "error": "Transfers into Earn/Financial are not supported via API. Subscribe to Earn products directly.",
          "direction": dir_norm,
          "currency": currency.upper(),
          "amount": amt,
        }

      res = kucoin.transfer_funds(
        currency=currency.upper(),
        amount=amt,
        from_account=from_acct,  # type: ignore[arg-type]
        to_account=to_acct,  # type: ignore[arg-type]
      )
      return {
        "transfer": res,
        "method": "universal-transfer",
        "direction": dir_norm,
        "currency": currency.upper(),
        "amount": amt,
        "spotAvailable": spot_balance_map.get(cur, 0.0),
        "financialAvailable": financial_balance_map.get(cur, 0.0),
        "futuresAvailable": futures_available,
        "futuresOverview": futures_overview,
      }
    except Exception as exc:
      key_hint = ""
      try:
        key_hint = (kucoin.api_key or "")[-6:]
      except Exception:
        key_hint = ""
      return {
        "error": str(exc),
        "direction": dir_norm,
        "currency": currency.upper(),
        "amount": amt,
        "apiKeySuffix": key_hint or None,
        "baseUrl": getattr(kucoin, "base_url", None),
      }

  @function_tool
  async def fetch_account_state() -> Dict[str, Any]:
    """Get up-to-date balances for all spot accounts and futures (including non-trade funds)."""
    try:
      spot_accounts_fresh = kucoin.get_trade_accounts()
      main_accounts_fresh = kucoin.get_accounts("main")
      fin_accounts_fresh = kucoin.get_financial_accounts()
    except Exception as exc:
      return {"error": f"account_fetch_failed: {exc}"}

    futures_overview = None
    futures_error = None
    if cfg.kucoin_futures.enabled and kucoin_futures:
      try:
        futures_overview = kucoin_futures.get_account_overview()
      except Exception as exc:
        futures_error = f"futures_fetch_failed: {exc}"

    spot_totals = _aggregate_account_totals(spot_accounts_fresh)
    main_totals = _aggregate_account_totals(main_accounts_fresh)
    fin_totals = _aggregate_account_totals(fin_accounts_fresh)
    return _build_compact_account_state(
      spot_totals=spot_totals,
      funding_totals=main_totals,
      financial_totals=fin_totals,
      futures_overview=futures_overview,
      futures_enabled=bool(cfg.kucoin_futures.enabled),
      futures_error=futures_error,
    )

  @function_tool
  async def refresh_fee_rates() -> Dict[str, Any]:
    """Fetch latest fee rates (spot base fee). Futures fee not provided by API; keep previous/default."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    try:
      base_fee = kucoin.get_base_fee()
      spot_taker = float(base_fee.get("takerFeeRate") or 0.001)
      spot_maker = float(base_fee.get("makerFeeRate") or 0.001)
    except Exception as exc:
      return {"error": f"base_fee_failed: {exc}"}
    entry = memory.save_fee_info(
      spot_taker=spot_taker,
      spot_maker=spot_maker,
      futures_taker=fees.get("futures_taker"),
      futures_maker=fees.get("futures_maker"),
    )
    return {"fee": entry}


  # ── Planning, memory & coin-list curation ───────────────────────────────────────────────────────
  @function_tool
  async def save_trade_plan(title: str, summary: str, actions: List[str]) -> Dict[str, Any]:
    """Persist a trading plan (title, summary, actions) for recall."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    return memory.save_plan(title=title, summary=summary, actions=actions, author="Trading Agent")

  @function_tool
  async def latest_plan() -> Dict[str, Any]:
    """Get the latest stored trading plan."""
    return {"latest_plan": memory.latest_plan()}

  @function_tool
  async def latest_items(kind: str, limit: int = 5) -> Dict[str, Any]:
    """Fetch latest N memory entries (plans/research/sentiments/decisions/trades/triggers/coins/fees)."""
    if not kind:
      return {"error": "kind required"}
    return memory.latest_items(kind, limit)

  @function_tool
  async def clear_plans() -> Dict[str, Any]:
    """Clear all stored plans and triggers."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    return memory.clear_plans()

  @function_tool
  async def set_auto_trigger(
    symbol: str,
    direction: str,
    rationale: str,
    target_price: float | None = None,
    stop_price: float | None = None,
    condition: str | None = None,
    expires_minutes: float = 360.0,
  ) -> Dict[str, Any]:
    """Store a time-bounded price trigger idea. condition is 'above' or 'below'."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    symbol = _normalize_symbol(symbol)
    if symbol not in allowed_symbols:
      return {"error": "Unsupported symbol", "allowed": sorted(allowed_symbols)}
    return memory.save_trigger(
      symbol=symbol,
      direction=direction,
      rationale=rationale,
      target_price=target_price,
      stop_price=stop_price,
      condition=condition,
      expires_minutes=expires_minutes,
    )

  @function_tool
  async def list_triggers() -> Dict[str, Any]:
    """List stored auto triggers (buy/sell ideas) for follow-up."""
    return {"triggers": memory.latest_triggers()}

  @function_tool
  async def list_coins() -> Dict[str, Any]:
    """List active coins plus automatic risk quarantines and data-quality failures not worth re-researching yet."""
    return {
      "coins": memory.get_coins(default=list(allowed_symbols)),
      "quarantined": memory.get_quarantined_coins(),
      # analyze_market_context's own refusals (candle gaps, stale/invalid bars), each with the time the
      # failure's evidence can first age out. Informational: analysis is never blocked by it.
      "analysisFailures": memory.analysis_failures(),
    }

  @function_tool
  async def add_coin(symbol: str, reason: str) -> Dict[str, Any]:
    """Add a risk-eligible coin after fresh context, liquidity, maturity, and volatility checks."""
    if not symbol:
      return {"error": "symbol required"}
    norm = _normalize_symbol(symbol)
    quarantine = next(
      (item for item in memory.get_quarantined_coins() if item.get("symbol") == norm),
      None,
    )
    if quarantine:
      return {
        "rejected": True,
        "reason": (
          f"Cannot add {norm}: automatic risk quarantine remains active for "
          f"{quarantine.get('remainingHours', 0):.1f}h"
        ),
        "quarantine": quarantine,
        "hint": "Do not re-analyze this candidate until retryAfter; scan another liquid contract.",
      }
    # Same reachability check as scan_futures_market's `excluded` (shared helper; fails open on None).
    # A perp-only contract (FHE, TAKE, 1000BONK, stock perps) used to fail below as 'not found on
    # KuCoin', which read like a typo and was retried; this says what is actually true.
    if _tradeable_by_bot(norm) is False:
      return {
        "rejected": True,
        "reason": f"Cannot add {norm}: {NOT_TRADEABLE_HERE} (execution is spot-anchored)",
        "hint": "Pick a candidate from scan_futures_market's results; its excluded list names these.",
      }
    try:
      kucoin.get_ticker(norm)
    except Exception:
      return {"error": f"Symbol {norm} not found on KuCoin. Verify the symbol exists before adding."}
    context_error = _entry_context_error(norm, confidence=1.0)
    if context_error:
      return {"rejected": True, "reason": f"Cannot add {norm}: {context_error}"}
    gate = _gate_for(norm)
    daily_atr = _to_float(gate.get("daily_atr_pct"))
    atr_hard = float(cfg.trading.max_atr_pct_for_entry) * 1.5
    if daily_atr is None or daily_atr > atr_hard:
      return {"rejected": True, "reason": f"Cannot add {norm}: daily ATR is invalid or above {atr_hard:.1f}%"}
    extreme_move = _extreme_24h_move(norm)
    if extreme_move is not None:
      return {"rejected": True, "reason": f"Cannot add {norm}: 24h move {extreme_move:+.2f}% exceeds safety cap"}
    fsym = _to_futures_symbol(norm)
    contract = _get_contract_spec(fsym) if fsym else None
    if not contract:
      return {"rejected": True, "reason": f"Cannot add {norm}: active futures contract unavailable"}
    turnover = _to_float(contract.get("turnoverOf24h")) or 0.0
    if turnover < cfg.trading.screener_min_turnover_usd_24h:
      return {"rejected": True, "reason": f"Cannot add {norm}: 24h turnover {turnover:.0f} below liquidity floor"}
    first_open = _to_float(contract.get("firstOpenDate")) or 0.0
    first_open_sec = first_open / 1000.0 if first_open > 1e12 else first_open
    if first_open_sec and (time.time() - first_open_sec) / 86400.0 < cfg.trading.min_futures_listing_age_days:
      return {"rejected": True, "reason": f"Cannot add {norm}: futures contract is too new"}
    entry = memory.add_coin(norm, reason)
    return {"added": entry, "coins": memory.get_coins(default=list(allowed_symbols))}

  @function_tool
  async def remove_coin(symbol: str, reason: str, exit_plan: str) -> Dict[str, Any]:
    """Remove a coin from the active universe with an exit plan noted."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if not symbol:
      return {"error": "symbol required"}
    if not exit_plan:
      return {"error": "exit_plan required to remove coin"}
    norm = _normalize_symbol(symbol)
    futures_symbol = _to_futures_symbol(norm)
    live_position = any(
      str(position.get("symbol") or "") == futures_symbol
      and abs(_to_float(position.get("currentQty"))) > 0
      for position in (snapshot.futures_positions or [])
      if isinstance(position, dict)
    )
    pending_order = any(
      str(order.get("symbol") or "") == futures_symbol
      for order in (snapshot.futures_pending_orders or [])
      if isinstance(order, dict)
    )
    if kucoin_futures and futures_symbol:
      try:
        current_position = kucoin_futures.get_position(futures_symbol) or {}
        live_position = live_position or abs(_to_float(current_position.get("currentQty"))) > 0
        live_orders = kucoin_futures.list_orders(status="active") or []
        pending_order = pending_order or any(
          str(order.get("symbol") or "") == futures_symbol
          for order in live_orders if isinstance(order, dict)
        )
      except Exception as exc:
        return {
          "rejected": True,
          "reason": f"Cannot verify {norm} is flat before removal: {exc}",
        }
    # Spot DUST does not hold a coin in the universe (utils.SPOT_DUST_VALUE_USD): a ~$0.005 KCS remainder
    # refused every removal of KCS on 2026-09-25/26. Unknown price -> treated as a real holding.
    _spot_qty = _spot_position_size(norm)
    _spot_ticker = (getattr(snapshot, "tickers", None) or {}).get(norm)
    _spot_px = _to_float(getattr(_spot_ticker, "price", None)) if _spot_ticker is not None else 0.0
    _spot_live = _spot_qty > 0 and not (_spot_px > 0 and _spot_qty * _spot_px < SPOT_DUST_VALUE_USD)
    if live_position or pending_order or _spot_live:
      return {
        "rejected": True,
        "reason": f"Cannot remove {norm} while a live position or pending order still requires management",
        "exitPlan": exit_plan,
      }
    entry = memory.remove_coin(norm, reason, exit_plan)
    return {"removed": entry, "coins": memory.get_coins(default=list(allowed_symbols))}

  @function_tool
  async def log_macro_calendar(events: List[MacroEventInput]) -> Dict[str, Any]:
    """Store the schedule of upcoming HIGH-IMPACT macro releases (CPI, FOMC, NFP, PCE, Jackson Hole).

    Use web_search to look up the official schedule (BLS / Federal Reserve release calendars, or any
    economic calendar), then pass the events here. These dates are published a year in advance, so this
    is a calendar, not a news feed — refresh it every day or two, not every run.

    Each event needs all three of name, ts and impact ("high"|"medium"|"low"). Give ts as
    the exact release time in UTC (US CPI and NFP are 08:30 ET; FOMC statements 14:00 ET — convert,
    and mind US daylight saving). Anything already past, or missing a name or ts, is dropped.

    This REPLACES the whole calendar, so always send the full forward list, not a single addition.

    What it does: code opens no NEW position in the hour before a high-impact release (open positions
    and their brackets are untouched), and you may declare setup_family='macro_event' to trade the
    resolution in the hour after — scored in signalEdge.by_family like every other playbook. An empty
    or stale calendar simply means no blackout, so a missed refresh never blocks trading.
    """
    stored = memory.record_macro_events([e.model_dump() for e in (events or [])])
    return {
      "stored": stored,
      "calendar": memory.macro_events(within_hours=336),
      "note": (
        f"{stored} upcoming high-impact release(s) recorded. Entries are blocked for "
        f"{cfg.regime.macro_event_before_min:.0f} min before each, and 'macro_event' setups are "
        f"available for {cfg.regime.macro_event_after_min:.0f} min after."
      ) if stored else "No valid future events supplied — calendar cleared, no blackout is in effect.",
    }

  @function_tool
  async def log_sentiment(symbol: str, score: float, rationale: str, source: str = "") -> Dict[str, Any]:
    """Store a sentiment score (0-1) with rationale and source for gating trades."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    try:
      score_val = float(score)
    except (TypeError, ValueError):
      return {"error": "Invalid score"}
    if not symbol:
      return {"error": "symbol required"}
    entry = memory.log_sentiment(_normalize_symbol(symbol), score_val, rationale, source)
    return {"sentiment": entry}

  @function_tool
  async def log_decision(
    symbol: str,
    action: str,
    confidence: float,
    reason: str,
    pnl: float | None = None,
    paper: bool = False,
  ) -> Dict[str, Any]:
    """Record decision/confidence for calibration."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if not symbol:
      return {"error": "symbol required"}
    try:
      conf = float(confidence)
    except (TypeError, ValueError):
      return {"error": "Invalid confidence"}
    normalized = _normalize_symbol(symbol)
    lifecycle: Dict[str, Any] = {}
    if pnl is not None and memory._is_realized_close(action):
      position = next(
        (p for p in snapshot.futures_positions if _normalize_symbol(p.get("symbol") or "") == normalized),
        None,
      )
      if position:
        lifecycle = lifecycle_for_close(action, position)   # {} on a side flip; see the helper
    entry = memory.log_decision(
      normalized, action, conf, reason, pnl=pnl, paper=paper, **lifecycle,
    )
    return {"decision": entry}


  # ── News & research sources ─────────────────────────────────────────────────────────────────────
  @function_tool
  async def fetch_kucoin_news(limit: int = 10) -> Dict[str, Any]:
    """Fetch latest Kucoin news RSS (lang=en). Returns list of {title, link, pubDate}."""
    url = "https://www.kucoin.com/rss/news?lang=en"
    try:
      resp = requests.get(url, timeout=10)
      resp.raise_for_status()
    except Exception as exc:
      return {"error": f"fetch_failed: {exc}"}

    try:
      import xml.etree.ElementTree as ET

      root = ET.fromstring(resp.content)
      items: List[Dict[str, Any]] = []
      for item in root.findall(".//item")[: max(1, min(int(limit or 0), 20))]:
        title_el = item.find("title")
        link_el = item.find("link")
        date_el = item.find("pubDate")
        items.append(
          {
            "title": (title_el.text or "").strip() if title_el is not None else "",
            "link": (link_el.text or "").strip() if link_el is not None else "",
            "pubDate": (date_el.text or "").strip() if date_el is not None else "",
          }
        )
      return {"items": items}
    except Exception as exc:
      return {"error": f"parse_failed: {exc}"}

  @function_tool
  async def fetch_coindesk_news(limit: int = 10) -> Dict[str, Any]:
    """Fetch latest CoinDesk news via RSS. Returns list of {title, link, pubDate, description}."""
    url = "https://www.coindesk.com/arc/outboundfeeds/rss"
    try:
      resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
      resp.raise_for_status()
    except Exception as exc:
      return {"error": f"fetch_failed: {exc}"}

    try:
      import xml.etree.ElementTree as ET

      root = ET.fromstring(resp.content)
      items: List[Dict[str, Any]] = []
      for item in root.findall(".//item")[: max(1, min(int(limit or 0), 20))]:
        title_el = item.find("title")
        link_el = item.find("link")
        date_el = item.find("pubDate")
        desc_el = item.find("description")
        items.append(
          {
            "title": (title_el.text or "").strip() if title_el is not None else "",
            "link": (link_el.text or "").strip() if link_el is not None else "",
            "pubDate": (date_el.text or "").strip() if date_el is not None else "",
            "description": (desc_el.text or "").strip() if desc_el is not None else "",
          }
        )
      return {"items": items}
    except Exception as exc:
      return {"error": f"parse_failed: {exc}"}

  @function_tool
  async def log_research(topic: str, summary: str, actions: List[str]) -> Dict[str, Any]:
    """Record a research note/strategy idea (persists in memory)."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if not topic or not summary:
      return {"error": "topic and summary required"}
    return memory.save_plan(title=f"Research: {topic}", summary=summary, actions=actions, author="Research Agent")

  @function_tool
  async def add_source(name: str, url: str, reason: str) -> Dict[str, Any]:
    """Add a data/research source to memory."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if not name or not url:
      return {"error": "name and url required"}
    entry = memory.save_plan(title=f"Source: {name}", summary=url, actions=[reason or ""], author="Research Agent")
    return {"source": entry}

  @function_tool
  async def remove_source(name: str, reason: str) -> Dict[str, Any]:
    """Mark a data/research source as removed."""
    authority_error = _authority_error()
    if authority_error:
      return {"rejected": True, "reason": authority_error}
    if not name or not reason:
      return {"error": "name and reason required"}
    entry = memory.save_plan(title=f"Removed Source: {name}", summary=reason, actions=[], author="Research Agent")
    return {"removed": entry}

  # ── Dual run: code-only entry points (src/jev.py). Never registered as agent tools. ────────────────
  async def place_futures_limit_order_for(trader: Dict[str, Any], dry_run: bool = False, **kwargs: Any) -> Dict[str, Any]:
    """The LLM tool's exact path (body + gate-refusal record) for a code caller that names its trader.

    ``dry_run`` = shadow: same gates, same signal probe, no order (see _place_futures_limit_order_impl)."""
    result = await _place_futures_limit_order_impl(**kwargs, trader=trader, dry_run=dry_run)
    _record_gate_refusal(result, kwargs.get("symbol"), kwargs.get("side"), kwargs.get("setup_family"),
                         kwargs.get("confidence"), trader=trader)
    return result

  async def analyze_for(symbol: str) -> Dict[str, Any]:
    """analyze_market_context for a code caller: same body, same gate state and analysis cache."""
    return await _analyze_market_context_impl(symbol)

  def latest_analyses(max_age_sec: float = 600.0) -> Dict[str, Dict[str, Any]]:
    """{symbol: analysis result} for every symbol analysed this run within ``max_age_sec`` (deep copies)."""
    now = time.time()
    return {
      sym: copy.deepcopy(entry["result"]) for sym, entry in list(_analysis_cache.items())
      if isinstance(entry, dict) and now - float(entry.get("ts") or 0.0) <= max_age_sec
    }

  def owner_of(symbol: str) -> str | None:
    """'llm' / 'jev' when that trader holds a resting entry or an open position on ``symbol``, else None."""
    spot = _resolve_allowed_spot_symbol(str(symbol or ""), allowed_symbols) or _normalize_symbol(str(symbol or ""))
    return _owner_of_futures_symbol(_to_futures_symbol(spot) if spot else None)

  async def close_futures_position_for(trader: Dict[str, Any], symbol: str, *, confidence: float | None = None,
                                       rationale: str | None = None) -> Dict[str, Any]:
    """Close the WHOLE live position on ``symbol`` for a dual-run trader that owns it, through the LLM's own
    reduce-only market-order body (live position re-read there, ownership checked, close marker stamped).
    Sized from the live position; never opens exposure (reduce_only)."""
    spot = _resolve_allowed_spot_symbol(str(symbol or ""), allowed_symbols) or _normalize_symbol(str(symbol or ""))
    fsym = _to_futures_symbol(spot) if spot else None
    if not fsym or not kucoin_futures:
      return {"error": "Futures unavailable for this symbol", "symbol": symbol}
    try:
      pos = kucoin_futures.get_position(fsym) or {}
    except Exception as exc:
      return {"error": f"Position lookup failed: {exc}", "symbol": spot}
    qty = _to_float(pos.get("currentQty")) or 0.0
    if not qty:
      return {"error": "No open position to close", "symbol": spot}
    contract = _get_contract_spec(fsym) or {}
    multiplier = _to_float(contract.get("multiplier")) or 0.0
    price = _to_float(pos.get("markPrice")) or _live_entry_price(spot) or 0.0
    if multiplier <= 0 or price <= 0:
      return {"error": "Contract multiplier or mark price unavailable", "symbol": spot}
    size = abs(qty) * multiplier
    return await _place_futures_market_order_impl(
      symbol=spot, side="sell" if qty > 0 else "buy", notional_usd=size * price * 1.05, leverage=1.0,
      size_override=size, confidence=confidence, rationale=rationale or "dual-run position close",
      reduce_only=True, auto_protect=False, trader=trader,
    )

  async def protect_position_for(trader: Dict[str, Any], symbol: str, *, stop_loss_price: float | None = None,
                                 take_profit_price: float | None = None) -> Dict[str, Any]:
    """Re-bracket a dual-run trader's OWN position through the LLM tool's body (the stop stays monotonic)."""
    return await _set_futures_position_protection_impl(
      symbol, take_profit_price=take_profit_price, stop_loss_price=stop_loss_price, trader=trader,
    )

  def positions_of(name: str) -> list[Dict[str, Any]]:
    """Open futures positions trader ``name`` owns, each with its live stop orders: [{position, stops}]."""
    out = []
    for p in snapshot.futures_positions or []:
      if not isinstance(p, dict) or not (_to_float(p.get("currentQty")) or 0.0):
        continue
      fsym = str(p.get("symbol") or "").upper()
      if _owner_of_futures_symbol(fsym) != name:
        continue
      stops = [o for o in (snapshot.futures_stop_orders or []) if isinstance(o, dict)
               and str(o.get("symbol") or "").upper() == fsym]
      out.append({"position": copy.deepcopy(p), "stops": copy.deepcopy(stops)})
    return out

  def live_mark_for(symbol: Any) -> float | None:
    """The contract's LIVE mark price (one public read), or None. For a dual-run trader's protect step: the
    position's own ``markPrice`` comes from the snapshot taken when the run started, minutes earlier, and a
    stop placed one noise band from a stale price can sit inside the noise of the real one. Never raises."""
    try:
      fsym = _to_futures_symbol(_normalize_symbol(str(symbol or ""))) if kucoin_futures else None
      if not fsym:
        return None
      mark = _to_float((kucoin_futures.get_mark_price(fsym) or {}).get("value"))
      return mark if mark and mark > 0 else None
    except Exception as exc:
      logger.debug("live mark unavailable for %s: %s", symbol, exc)
      return None

  def market_state_now() -> Dict[str, Any] | None:
    """The poll loop's cached market state (cache read only — never a fetch)."""
    return _market_state_now()

  def trader_book(name: str) -> list[str]:
    """Spot symbols on which trader ``name`` holds a resting entry or an open position right now."""
    fsyms = {str(o.get("symbol") or "").upper() for o in _runtime_futures_pending.values()
             if isinstance(o, dict) and not _order_flag(o.get("reduceOnly")) and not _order_flag(o.get("closeOrder"))}
    fsyms |= {str(p.get("symbol") or "").upper() for p in (snapshot.futures_positions or [])
              if isinstance(p, dict) and (_to_float(p.get("currentQty")) or 0.0)}
    out = []
    for fsym in sorted(f for f in fsyms if f):
      if _owner_of_futures_symbol(fsym) == name:
        out.append(_normalize_symbol(fsym))
    return out

  return SimpleNamespace(
    place_futures_limit_order_for=place_futures_limit_order_for,
    close_futures_position_for=close_futures_position_for,
    protect_position_for=protect_position_for,
    positions_of=positions_of,
    live_mark_for=live_mark_for,
    market_state_now=market_state_now,
    analyze_for=analyze_for,
    latest_analyses=latest_analyses,
    owner_of=owner_of,
    trader_book=trader_book,
    place_market_order=place_market_order,
    place_limit_order=place_limit_order,
    place_spot_stop_order=place_spot_stop_order,
    cancel_spot_stop_order=cancel_spot_stop_order,
    cancel_spot_limit_order=cancel_spot_limit_order,
    list_spot_stop_orders=list_spot_stop_orders,
    set_spot_position_protection=set_spot_position_protection,
    decline_trade=decline_trade,
    fetch_recent_candles=fetch_recent_candles,
    fetch_orderbook=fetch_orderbook,
    analyze_market_context=analyze_market_context,
    plan_spot_position=plan_spot_position,
    place_futures_market_order=place_futures_market_order,
    place_futures_limit_order=place_futures_limit_order,
    place_futures_stop_order=place_futures_stop_order,
    cancel_futures_order=cancel_futures_order,
    list_futures_stop_orders=list_futures_stop_orders,
    list_futures_positions=list_futures_positions,
    get_recent_fills=get_recent_fills,
    get_closed_positions=get_closed_positions,
    fetch_funding_rate=fetch_funding_rate,
    fetch_open_interest=fetch_open_interest,
    scan_futures_market=scan_futures_market,
    fetch_futures_orderbook=fetch_futures_orderbook,
    fetch_futures_mark_price=fetch_futures_mark_price,
    fetch_futures_candles=fetch_futures_candles,
    fetch_contract_details=fetch_contract_details,
    set_futures_position_protection=set_futures_position_protection,
    transfer_funds=transfer_funds,
    fetch_account_state=fetch_account_state,
    refresh_fee_rates=refresh_fee_rates,
    save_trade_plan=save_trade_plan,
    latest_plan=latest_plan,
    latest_items=latest_items,
    clear_plans=clear_plans,
    set_auto_trigger=set_auto_trigger,
    list_triggers=list_triggers,
    list_coins=list_coins,
    add_coin=add_coin,
    remove_coin=remove_coin,
    log_sentiment=log_sentiment,
    log_macro_calendar=log_macro_calendar,
    log_decision=log_decision,
    fetch_kucoin_news=fetch_kucoin_news,
    fetch_coindesk_news=fetch_coindesk_news,
    log_research=log_research,
    add_source=add_source,
    remove_source=remove_source,
  )
