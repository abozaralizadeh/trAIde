"""Regime-aware entry adjustments, enforced in code alongside the daily gate.

Two pure-function guards (unit-tested in tests/test_regime.py):

  B — Regime throttle: in a *hostile* regime (bearish or RSI-exhausted daily) raise the
      confidence bar and shrink position size, so the bot trades less and more selectively
      instead of churning low-conviction bounce-scalps in a downtrend.

  D — Trend-aligned shorts: the daily gate normally blocks *all* continuation entries when the
      daily is RSI-exhausted (anti-FOMO). In a confirmed downtrend that also blocks the
      trend-aligned short — forcing the bot to only ever long bounces. This re-permits a short
      into an exhausted-bearish daily, but only when 1h (and 15m) confirm the bounce has rolled
      over and confidence clears a higher bar, so it fires on trend continuation rather than on
      shorting a fresh oversold low.

These are deliberately small and side-effect free; the call sites in src/agent.py decide what to
do with the results.
"""

from __future__ import annotations

import math
from typing import Any, Dict

from .config import RegimeConfig


def is_hostile_regime(daily_bias: str, daily_exhausted: bool) -> bool:
  """A regime where the bot should be more selective: bearish daily or RSI-exhausted (either side).

  SIDE-BLIND by construction: the caller passes no side, so the raised floor (REGIME_CAUTION_MIN_CONFIDENCE)
  and the size factor (REGIME_CAUTION_SIZE_FACTOR) also apply to a trend-ALIGNED short on a bearish,
  non-exhausted daily, while a trend-aligned long on a bullish daily keeps the base floor. That scope is an
  accident of the original aim (throttling bounce-longs in a downtrend), not a measured choice. It is left
  as is on purpose: all 13 confidence_floor refusals on record (Sep 25-28) were shorts, but only 5 were on a
  bearish daily and those de-overlap to ~ +0.09% at 4h (about the fee). The side-aware form,
  ``exhausted or daily opposes side``, is pre-registered with its evidence bar in
  docs/analysis/2026-09-28-recommendations.md (S2) — change it on that evidence, not on one flush.
  """
  return bool(daily_exhausted) or (daily_bias == "bearish")


def effective_min_confidence(base_min: float, daily_bias: str, daily_exhausted: bool, cfg: RegimeConfig) -> float:
  """Confidence floor for an entry — raised in a hostile regime, never lowered."""
  if cfg.throttle_enabled and is_hostile_regime(daily_bias, daily_exhausted):
    return max(base_min, cfg.caution_min_confidence)
  return base_min


def regime_size_factor(daily_bias: str, daily_exhausted: bool, cfg: RegimeConfig) -> float:
  """Position-size multiplier (<= 1.0) applied in a hostile regime, else 1.0."""
  if cfg.throttle_enabled and is_hostile_regime(daily_bias, daily_exhausted):
    return cfg.caution_size_factor
  return 1.0


def conviction_size_factor(confidence, min_confidence, cfg: RegimeConfig) -> float:
  """Position-size multiplier (<= 1.0) scaled by how far confidence clears the floor.

  An entry whose confidence barely clears the admission floor is low-conviction and gets
  `cfg.conviction_min_size_factor` of full size; size then ramps linearly to 1.0 as confidence
  approaches `cfg.conviction_full_confidence`. This shrinks exactly the low-conviction full-size
  trades that drove the SOL drawdown (the agent's own "mixed/low-conviction" read should size down,
  not in/out). Fails open to 1.0 when disabled or confidence/floor are unknown.
  """
  if not cfg.conviction_sizing_enabled:
    return 1.0
  try:
    conf = float(confidence)
    floor = float(min_confidence)
    full = float(cfg.conviction_full_confidence)
  except (TypeError, ValueError):
    return 1.0
  min_factor = min(1.0, max(0.0, float(cfg.conviction_min_size_factor)))
  if conf >= full:
    return 1.0
  if conf <= floor or full <= floor:
    return min_factor
  frac = (conf - floor) / (full - floor)
  return min_factor + frac * (1.0 - min_factor)


def combined_size_factor(factors, floor: float = 0.5) -> float:
  """Combine soft position-size multipliers by taking the WORST single signal, not their product.

  The old admission path multiplied regime × relative-strength × conviction × loss-streak ×
  expectancy into one running scale. Each is an independent "be a bit cautious" read of 0.5-0.6,
  so five of them compounded a 1% risk budget down to ~0.03% — every position became fee-dust that
  could not clear round-trip costs even when the trade was right (the account's small wins / big
  losses shape). Taking the minimum applies only the single most cautious signal, floored so a real
  edge is still sized to matter. Hard dollar-risk caps (ATR, risk budget, concentration, heat) are
  applied separately downstream and still shrink from here — this only governs the *soft* stack.

  ``factors`` may contain ``None`` (ignored). Each is clamped to [0, 1]. Empty → 1.0 (no shrink).
  ``floor`` bounds the combined result from below (1.0 disables soft shrink entirely).
  """
  vals = []
  for f in factors or ():
    try:
      if f is None:
        continue
      vals.append(min(1.0, max(0.0, float(f))))
    except (TypeError, ValueError):
      continue
  if not vals:
    return 1.0
  try:
    lo = min(1.0, max(0.0, float(floor)))
  except (TypeError, ValueError):
    lo = 0.0
  return max(lo, min(vals))


def overextension_atr(side: str, price, vwap, atr) -> float | None:
  """How far a price sits beyond the intraday VWAP anchor, in ATR units, in a trade's direction.

  Positive = extended in the trade's direction (a long above VWAP / a short below it) → later in the
  move, likelier to pull back before continuing; negative = on the favorable side (a pullback below
  VWAP for a long). This is a *decision-support measurement*, surfaced to the agent so it can plan the
  highest-EV entry (target the pullback/retest, not chase the peak) — deliberately NOT a hard gate:
  entry timing is the model's judgement, bounded by the risk caps, and improves as the model does.
  Returns ``None`` on missing/invalid inputs so callers can simply omit it from context.
  """
  try:
    p = float(price)
    v = float(vwap)
    a = float(atr)
  except (TypeError, ValueError):
    return None
  if a <= 0 or p <= 0 or v <= 0 or not (math.isfinite(p) and math.isfinite(v) and math.isfinite(a)):
    return None
  s = (side or "").lower()
  if s in ("buy", "long"):
    return (p - v) / a
  if s in ("sell", "short"):
    return (v - p) / a
  return None


def resolve_gate_deadlock(
  *,
  daily_bias: str,
  daily_exhausted: bool,
  side: str,
  bias_1h: str,
  bias_15m: str,
  confidence,
  cfg: RegimeConfig,
) -> bool:
  """True if a daily-aligned entry should pass the 1h-alignment gate to break a both-blocked deadlock.

  The deadlock the audit flagged: in a clean (non-exhausted) daily trend, the daily gate blocks the
  counter-trend direction while the 1h gate — reacting to a counter-trend *bounce* within that daily
  trend — blocks the daily-aligned direction, stranding the agent flat in both directions. This
  re-permits the daily-aligned trade (a short in a bearish daily, a long in a bullish daily) past the
  1h gate, but only when the bounce is stalling (15m no longer confirms the 1h counter-move) and
  confidence clears a raised bar — so it takes the trend-continuation trade rather than knife-catching
  a live bounce. Disjoint from `allow_trend_aligned_short` (which handles the exhausted-daily case).
  """
  if not cfg.deadlock_break_enabled:
    return False
  bias = str(daily_bias or "").strip().lower()
  s = (side or "").lower()
  if daily_exhausted or bias not in ("bullish", "bearish"):
    return False
  daily_aligned = (bias == "bearish" and s == "sell") or (bias == "bullish" and s == "buy")
  if not daily_aligned:
    return False
  one_h = str(bias_1h or "").strip().lower()
  one_h_opposes = (one_h == "bullish" and s == "sell") or (one_h == "bearish" and s == "buy")
  if not one_h_opposes:
    return False
  fifteen = str(bias_15m or "").strip().lower()
  fifteen_still_counter = (fifteen == "bullish" and s == "sell") or (fifteen == "bearish" and s == "buy")
  if fifteen_still_counter:
    return False
  try:
    if float(confidence or 0.0) < cfg.deadlock_min_confidence:
      return False
  except (TypeError, ValueError):
    return False
  return True


def block_alt_long_in_btc_downtrend(
  *,
  symbol: str,
  side: str,
  btc_daily_bias: str,
  cfg: RegimeConfig,
  local_daily_bias: str = "neutral",
  bias_4h: str = "neutral",
  bias_1h: str = "neutral",
  bias_15m: str = "neutral",
  strength: str = "weak",
  daily_exhausted: bool = False,
  confidence=None,
) -> bool:
  """True if a LONG on a non-major altcoin should be blocked because BTC's daily regime is bearish.

  Alts are high-beta to BTC: longing them while the market leader is in a confirmed daily
  downtrend is the setup that blew up on RE-USDT. Majors (cfg.alt_majors) are exempt — they have
  their own per-symbol daily gate. Only fires on a strict bearish BTC daily read.
  """
  if not cfg.alt_long_block_enabled:
    return False
  if (side or "").lower() not in ("buy", "long"):
    return False
  base = (symbol or "").split("-")[0].strip().upper()
  if not base or base in {m.upper() for m in (cfg.alt_majors or ())}:
    return False
  if str(btc_daily_bias or "").strip().lower() != "bearish":
    return False
  # Let a true relative-strength leader through at reduced size (the caller applies the factor).
  # All four local timeframes must agree, the daily cannot be exhausted, and the model must clear
  # a deliberately high bar.  Missing context therefore preserves the conservative block.
  if is_relative_strength_alt_long(
    symbol=symbol,
    side=side,
    btc_daily_bias=btc_daily_bias,
    local_daily_bias=local_daily_bias,
    bias_4h=bias_4h,
    bias_1h=bias_1h,
    bias_15m=bias_15m,
    strength=strength,
    daily_exhausted=daily_exhausted,
    confidence=confidence,
    cfg=cfg,
  ):
    return False
  return True


def is_relative_strength_alt_long(
  *,
  symbol: str,
  side: str,
  btc_daily_bias: str,
  local_daily_bias: str,
  bias_4h: str,
  bias_1h: str,
  bias_15m: str,
  strength: str,
  daily_exhausted: bool,
  confidence,
  cfg: RegimeConfig,
) -> bool:
  """Whether an alt long is strong enough to override a bearish-BTC correlation veto.

  This captures rotating leadership without hardcoding yesterday's winning symbol.  The exception
  is intentionally narrow and callers must still apply the configured reduced-size factor plus all
  ordinary volatility, R:R, fee and concentration gates.
  """
  if not cfg.relative_strength_longs_enabled or daily_exhausted:
    return False
  if (side or "").lower() not in ("buy", "long"):
    return False
  base = (symbol or "").split("-")[0].strip().upper()
  if not base or base in {m.upper() for m in (cfg.alt_majors or ())}:
    return False
  if str(btc_daily_bias or "").strip().lower() != "bearish":
    return False
  aligned = (local_daily_bias, bias_4h, bias_1h, bias_15m)
  if any(str(v or "").strip().lower() != "bullish" for v in aligned):
    return False
  if str(strength or "").strip().lower() != "strong":
    return False
  try:
    return float(confidence or 0.0) >= float(cfg.relative_strength_min_confidence)
  except (TypeError, ValueError):
    return False


def bracket_risk_scale(
  *,
  entry,
  stop_loss,
  notional_usd,
  equity_usd,
  risk_fraction,
) -> float:
  """Scale an entry down so its stop-defined dollar loss stays within the equity risk budget.

  This only shrinks; it never increases a model-requested position.  Unknown/invalid inputs fail
  open because the entry call separately requires a valid bracket.
  """
  try:
    e = float(entry)
    sl = float(stop_loss)
    notional = float(notional_usd)
    equity = float(equity_usd)
    fraction = float(risk_fraction)
  except (TypeError, ValueError):
    return 1.0
  if e <= 0 or sl <= 0 or notional <= 0 or equity <= 0 or fraction <= 0:
    return 1.0
  stop_fraction = abs(e - sl) / e
  if stop_fraction <= 0:
    return 1.0
  planned_risk = notional * stop_fraction
  budget = equity * fraction
  return min(1.0, max(0.0, budget / planned_risk))


def noise_floored_stop(
  side: str,
  entry,
  stop_loss,
  atr_abs,
  floor_mult: float,
  *,
  max_widen_mult: float = 4.0,
):
  """Push a stop that sits *inside the instrument's noise band* out to the edge of it.

  A stop is only an invalidation level if price reaching it means something. When the stop sits
  closer than one bar of ordinary volatility, it is hit by noise before the thesis can resolve —
  the trade is a coin-flip on microstructure regardless of how good the read was.

  The live account's own record (Jul 2026, 27 closed futures lifecycles) is unambiguous: the median
  stop sat at 1.4x the 15m ATR (~0.7x the 1h ATR — *less than one hourly bar*), median favourable
  excursion was only +0.27R against targets planned at 2.3-2.7R gross, and **not one trade in the
  sample reached its take-profit**. Trades with tighter-than-median stops averaged -0.40R; wider ones
  -0.08R. Replaying those same entries on real 1m paths with this floor applied turns -4.5R into
  +4.9R, and the effect is flat-positive for every floor from 1.5x to 5x ATR — it is the geometry
  that matters, not the constant.

  This is a *survival* guard, not an opportunity gate: it never vetoes a setup and never changes
  which symbol or direction is traded. It only widens the risk leg. Because position size is
  stop-defined, a wider stop automatically buys fewer contracts, so dollar risk per trade is
  unchanged — the trade simply gets room to breathe.

  Args:
    side: "buy"/"long" or "sell"/"short".
    entry: entry price.
    stop_loss: the stop the caller planned.
    atr_abs: ATR in absolute price units on the decision timeframe (15m), or None if unknown.
    floor_mult: minimum stop distance as a multiple of ``atr_abs``. <=0 disables the floor.
    max_widen_mult: never widen the stop by more than this factor. A stop that would need a 4x+
      widening is not a slightly-tight stop, it is a different trade — leave it alone and let the
      RR gate judge it, rather than silently rewriting the caller's thesis.

  Returns ``(stop_price, info)``. ``stop_price`` is the original stop when no widening applies, so
  callers can use the result unconditionally. ``info["applied"]`` says whether it moved.
  """
  info = {"applied": False, "reason": "no floor applied"}
  try:
    e = float(entry)
    sl = float(stop_loss)
    atr = float(atr_abs) if atr_abs is not None else None
    mult = float(floor_mult)
  except (TypeError, ValueError):
    return stop_loss, {"applied": False, "reason": "non-numeric inputs"}
  if atr is None or not math.isfinite(atr) or atr <= 0 or mult <= 0 or e <= 0:
    return stop_loss, {"applied": False, "reason": "no usable ATR"}
  s = (side or "").lower()
  if s in ("buy", "long"):
    planned = e - sl
    long_side = True
  elif s in ("sell", "short"):
    planned = sl - e
    long_side = False
  else:
    return stop_loss, {"applied": False, "reason": "unknown side"}
  if planned <= 0:
    return stop_loss, {"applied": False, "reason": "stop on the wrong side of entry"}
  required = mult * atr
  if planned >= required:
    info["reason"] = "planned stop already outside the noise band"
    info.update(plannedAtrMult=planned / atr, requiredAtrMult=mult)
    return stop_loss, info
  # Cap the rewrite: widen toward the floor but never past ``max_widen_mult`` x the planned stop.
  widened = min(required, planned * max(1.0, float(max_widen_mult)))
  new_stop = e - widened if long_side else e + widened
  return new_stop, {
    "applied": True,
    "reason": (
      f"stop was {planned / atr:.2f}x ATR (inside the noise band); widened to "
      f"{widened / atr:.2f}x ATR so the level is a real invalidation"
    ),
    "plannedStop": sl,
    "newStop": new_stop,
    "plannedAtrMult": planned / atr,
    "requiredAtrMult": mult,
    "widenFactor": widened / planned,
    "capped": widened < required - 1e-12,
  }


def scale_target_to_widened_stop(side: str, entry, take_profit, widen_factor):
  """Keep a bracket's planned R-multiple when the noise floor rescales the risk leg.

  The stop floor was measured live on 2026-08-02 and produced an interaction I did not anticipate:
  widening the risk leg while leaving the target where the model put it **mechanically destroys
  reward:risk**, and the admission gate then rejects the trade. Over the first 12.5 live hours the
  median *gross* RR of rejected setups fell 1.79 -> 1.23 even though the cost-model fix had cut the
  friction drag 0.62 -> 0.28; the two changes cancelled, rejections stayed flat at 0.19/run, and the
  order rate dropped 72%.

  The resolution is that the floor is a statement about the *scale of movement*, not about the thesis.
  If the model's stop sat inside the noise band, its target was drawn on that same too-tight scale —
  so when code rescales risk by ``widen_factor`` the reward leg has to travel with it, leaving the
  intended R-multiple untouched and the floor RR-neutral. Position size still shrinks, so dollar risk
  per trade is unchanged; the trade simply gets proportional room on both legs. This is not "moving
  the target to pass the gate": the R-multiple the model chose is preserved exactly, only the unit of
  R changes. Replaying the recorded lifecycles, holding the target at a constant multiple of the
  *floored* stop scores +4.12R against +4.09R for the unscaled target — outcomes are insensitive to
  target distance over 0.8-2.0R, so this restores throughput without trading away exit quality.

  Returns the (possibly unchanged) take-profit, so callers can apply it unconditionally.
  """
  try:
    e = float(entry)
    tp = float(take_profit)
    factor = float(widen_factor)
  except (TypeError, ValueError):
    return take_profit
  if not math.isfinite(factor) or factor <= 1.0 or e <= 0:
    return take_profit
  s = (side or "").lower()
  if s in ("buy", "long"):
    reward = tp - e
    if reward <= 0:
      return take_profit
    return e + reward * factor
  if s in ("sell", "short"):
    reward = e - tp
    if reward <= 0:
      return take_profit
    return e - reward * factor
  return take_profit


def _funding_interval_label(interval_hours) -> str | None:
  """'1h' / '4h' / '8h' for a known positive interval, else None (the clock is unknown)."""
  try:
    hours = float(interval_hours)
  except (TypeError, ValueError):
    return None
  if not math.isfinite(hours) or hours <= 0:
    return None
  return f"{hours:g}h"


def funding_rate_label(rate, interval_hours=None) -> str:
  """Say what a funding rate IS: a rate PER SETTLEMENT on this contract's own clock.

  KuCoin quotes every contract's current rate per payment, and the payment interval is per contract —
  on 2026-09-24, 428 of 690 contracts settled every 4h, 257 every 8h and 3 every hour, and KuCoin
  shortens a contract's interval when its funding turns extreme (ONE-USDT 8h->1h on 09-17, G-USDT on
  09-20). Until 2026-09-25 every rate was printed as '%/8h', so ONE's HOURLY -0.196% read as if it
  were paid three times a day instead of twenty-four: the model's own data understated a 1h carry ~8x.
  The 8h-equivalent is printed next to the real per-settlement rate so carries on different clocks
  compare on one basis. With the clock unknown it says 'per settlement' and claims no interval.
  """
  try:
    r = float(rate)
  except (TypeError, ValueError):
    return "funding rate unknown"
  label = _funding_interval_label(interval_hours)
  if label is None:
    return f"{r * 100:+.4f}% per settlement"
  if abs(float(interval_hours) - 8.0) < 1e-9:
    return f"{r * 100:+.4f}% per 8h settlement"
  per_8h = r * 8.0 / float(interval_hours)
  return f"{r * 100:+.4f}% per {label} settlement (~{per_8h * 100:+.4f}% per 8h equivalent)"


def funding_clock_from_rate(funding_rate_payload) -> tuple[float, float] | None:
  """``(next_settlement_ts, interval_sec)`` in epoch SECONDS from KuCoin's current-funding payload.

  ``/api/v1/funding-rate/{symbol}/current`` returns ``fundingTime`` (the NEXT settlement, ms) and
  ``granularity`` (the payment interval, ms) — e.g. ONEUSDTM on 2026-09-24: granularity 3600000,
  fundingTime 18:00 UTC; TRUSTUSDTM: 14400000 on an offset 03/07/11/15/19/23 UTC grid. None when
  either is missing or not a positive finite number, so callers fall back rather than guess.
  """
  if not isinstance(funding_rate_payload, dict):
    return None
  try:
    next_ts = float(funding_rate_payload.get("fundingTime")) / 1000.0
    interval = float(funding_rate_payload.get("granularity")) / 1000.0
  except (TypeError, ValueError):
    return None
  if not (math.isfinite(next_ts) and math.isfinite(interval)) or next_ts <= 0 or interval <= 0:
    return None
  return next_ts, interval


def funding_carry_setup(funding_rate, cost_pct, *, payments_to_cover: float = 2.0, interval_hours=None):
  """Flag a FUNDING-CARRY opportunity: take the side that is PAID to hold.

  Positive funding means longs pay shorts, so the SHORT side is paid; negative funding means the LONG side
  is paid. The well-documented carry edge is the HEDGED one (long spot + short perp, so price cancels),
  and it is small (BTC/ETH ~6-11%/yr 2020-24 at low fees, ~4% in 2025, mostly basis convergence; He,
  Manela, Ross & von Wachter). This bot holds ONE leg, so its carry is a directional trade with a funding
  credit on top, and that version is a documented loser: across 1.73M settlements on 670 contracts the
  price moved against the receiving side by more than the transfer (shorts collecting >= 8bp saw price
  rise 24.7bp against 14.9bp collected), and since 2024 the PAYING side has tended to win on price over
  1-8h. This bot's own record agrees (Dec 20 2026, 302 calls since Sep 2: carry longs collected +0.37%
  of funding per 4h while price fell further, -1.13% net per call, t -2.6; carry shorts -0.33%). So the
  note states that plainly; the extreme rate is a POSITIONING reading the model must still make a
  direction case on. The hedged version was replayed on 45 days of KuCoin settlements (Dec 2026): about
  +0.1-0.3% of notional per trade after four legs of fees, t ~1, one leg mismatch of -11%. It now runs on
  paper only (src/hedged_carry.py), which never touches this note or the trading agent.

  Settlements are NOT on one clock: KuCoin quotes the interval per contract (1h, 4h or 8h, shortened
  when funding is extreme), and ``funding_rate`` is the rate per settlement on that clock.
  ``interval_hours`` is the contract's own interval (from the exchange's ``granularity``); the text
  prints the real per-settlement rate plus an 8h equivalent, and None means the clock is unknown.

  A directional (non-hedged) version is not the pure arbitrage: price risk remains. But it stacks two
  independent effects that point the same way — you are paid to hold, AND an extreme funding rate marks
  crowded positioning on the other side, which is the setup most prone to unwinding.

  The threshold is derived, never hardcoded: it fires when one funding payment covers at least
  ``1/payments_to_cover`` of the measured round-trip cost, i.e. the carry alone pays for the trade within
  ``payments_to_cover`` settlements. That keeps it tied to the bot's own measured friction — as execution
  costs fall the bar falls with them, with nothing to re-tune. It stays PER PAYMENT on purpose (2026-09-25):
  normalising it to 8h would admit every 1h contract at an eighth of today's rate, which widens the carry
  universe — an opportunity change, not a wording fix.

  Returns ``None`` when funding is not extreme enough to matter, else the side that receives it.
  """
  try:
    rate = float(funding_rate)
    cost = float(cost_pct)
  except (TypeError, ValueError):
    return None
  if not math.isfinite(rate) or not math.isfinite(cost) or cost <= 0:
    return None
  threshold = cost / max(1e-9, float(payments_to_cover))
  if abs(rate) < threshold:
    return None
  side = "sell" if rate > 0 else "buy"
  payer = "longs pay shorts" if rate > 0 else "shorts pay longs"
  payments = cost / abs(rate)
  label = funding_rate_label(rate, interval_hours)
  interval = _funding_interval_label(interval_hours)
  hours = payments * float(interval_hours) if interval is not None else None
  clock = (
    f" — about {hours:.1f}h on this contract's {interval} settlement clock" if hours is not None
    else " (this contract's settlement interval is unknown)"
  )
  return {
    "side": side,
    "fundingRate": rate,
    "fundingIntervalHours": float(interval_hours) if interval is not None else None,
    "thresholdRate": threshold,
    "coversCostInPayments": round(payments, 2),
    "hoursToCoverCost": round(hours, 2) if hours is not None else None,
    "reason": f"funding {label} ({payer})",
    "note": (
      f"FUNDING CARRY AVAILABLE — funding is {label}, so {payer}: a {side.upper()} is "
      f"PAID to hold, and the carry alone covers the round-trip cost in about "
      f"{payments:.1f} funding payment(s){clock}. Contracts settle on their OWN clock (1h, 4h or 8h, "
      "shortened when funding is extreme), so compare carries on the 8h equivalent, not the raw rate. "
      "This is still a DIRECTIONAL trade: you hold one leg with no hedge, the price move is usually far "
      "larger than the transfer, and the side that pays funding is often the side price keeps favouring. "
      "So the receiving side needs a direction case of its own (the crowded book actually starting to "
      "unwind), and the funding only adds to a call that is right. Most such trades have resolved at "
      "their bracket before any settlement and collected zero funding, so what this family measures is "
      "the POSITIONING read, not the transfer. Declare setup_family='funding_carry' to take it; if you "
      "also want the carry, the position has to still be open at the settlement. It is scored in "
      "signalEdge.by_family like every other playbook."
    ),
  }


def next_funding_settlement(now_ts, *, interval_hours: float = 8.0) -> float | None:
  """Epoch seconds of the next point strictly after ``now_ts`` on an epoch-aligned UTC grid.

  This is the FALLBACK clock, used only when the contract's own is unknown. It is not KuCoin's
  schedule: KuCoin quotes the interval per contract (on 2026-09-24, 428 of 690 contracts settled every
  4h, 257 every 8h, 3 every 1h), some grids are offset from the epoch (TRUSTUSDTM settles at
  03/07/11/15/19/23 UTC), and KuCoin shortens a contract's interval when funding turns extreme. The
  exchange-anchored clock is :func:`first_settlement_after`.
  """
  try:
    now = float(now_ts)
    step = float(interval_hours) * 3600.0
  except (TypeError, ValueError):
    return None
  if not math.isfinite(now) or not math.isfinite(step) or step <= 0:
    return None
  return (math.floor(now / step) + 1.0) * step


def first_settlement_after(fill_ts, next_settlement_ts, interval_sec) -> float | None:
  """The first settlement strictly after ``fill_ts`` on the contract's own clock.

  The exchange tells us one point on its grid (``next_settlement_ts``, KuCoin ``fundingTime``) and the
  step (``interval_sec``, KuCoin ``granularity``); every settlement is ``next + k*interval`` for some
  integer k. k may be NEGATIVE — the stamp can be older than the fill (read at analysis, filled later)
  or newer (re-read while the position is held) — so this walks the grid either way instead of
  assuming the stamp is ahead. That also covers offset grids such as TRUSTUSDTM's 03/07/11 UTC,
  which no epoch-aligned grid reproduces. Invariant: ``fill < result <= fill + interval``.

  All arguments are epoch SECONDS. None when any input is missing, non-finite or non-positive.
  """
  try:
    fill = float(fill_ts)
    nxt = float(next_settlement_ts)
    step = float(interval_sec)
  except (TypeError, ValueError):
    return None
  if not all(math.isfinite(v) for v in (fill, nxt, step)) or fill <= 0 or nxt <= 0 or step <= 0:
    return None
  k = math.floor((nxt - fill) / step)
  settle = nxt - k * step
  if settle <= fill:
    settle += step
  return settle


def first_settlement_in_history(history, fill_ts) -> tuple[bool, float | None]:
  """``(usable, first)`` from a KuCoin funding-rate HISTORY: the first settlement strictly after the fill.

  ``usable`` is False when the payload is not a list (unknown — the caller falls back to the clocks);
  ``first`` is None when the history is usable but holds no settlement after the fill yet. Timepoints
  are milliseconds (``timepoint`` or ``timePoint``); returns epoch SECONDS. Never raises.
  """
  if not isinstance(history, (list, tuple)):
    return False, None
  try:
    fill = float(fill_ts)
  except (TypeError, ValueError):
    return False, None
  if not math.isfinite(fill) or fill <= 0:
    return False, None
  first = None
  for item in history:
    if not isinstance(item, dict):
      continue
    raw = item.get("timepoint") if item.get("timepoint") is not None else item.get("timePoint")
    try:
      ts = float(raw)
    except (TypeError, ValueError):
      continue
    if not math.isfinite(ts) or ts <= 0:
      continue
    if ts > 1e12:
      ts /= 1000.0
    if ts > fill and (first is None or ts < first):
      first = ts
  return True, first


def _entry_funding_clock(entry_context) -> tuple[float, float] | None:
  """The contract's clock stamped on the entry (``entryContext.funding``) at order placement."""
  funding = entry_context.get("funding") if isinstance(entry_context, dict) else None
  if not isinstance(funding, dict):
    return None
  nxt, step = funding.get("nextSettlementTs"), funding.get("intervalSec")
  if nxt is None or step is None:
    return None
  return nxt, step


def _pos_finite(value) -> float | None:
  try:
    out = float(value)
  except (TypeError, ValueError):
    return None
  return out if math.isfinite(out) and out > 0 else None


# Playbooks whose thesis needs TIME that the exit stack's minute-scale profit-taking (breakeven ratchet, trail, early
# cut — tuned for trend trades) never gives it. A fade bets that a 15m RSI extreme reverts over HOURS: the playbook was
# first measured at a 4h hold (edge.family_size_factor's 50-day study: positive in both halves), and on 2026-10-09 the
# LLM's own fade-short calls (31 independent, 16 days, up/flat/down days) were a coin flip at 15m (-0.04%, 48% right)
# but +1.96% / 74% right at 4h; replayed on 5m futures bars with a 2-2.5x ATR15 stop and a 4h exit they made +0.22R a
# trade (+6.9R) where the bot, closing them after a median 12 min, made -0.14R (-2.2R over 16). The hold suppresses
# only the code's EARLY PROFIT-TAKING; the stop the model set stays live on the exchange, so the loss cap is unchanged.
# The same horizon is what the playbook is scored at (edge.family_horizon_weights): a family judged at the 12 minutes
# it used to be held for was benched for good on the coin flip its exits produced.
PLAYBOOK_HOLD_MIN: Dict[str, int] = {"fade_extreme": 240}


def playbook_hold_deadline(entry_context: Any, fill_ts: Any = None) -> float | None:
  """Until when a time-held playbook (``PLAYBOOK_HOLD_MIN``) is left to its bracket, or None if it is not one.

  Anchored on the fill (``fill_ts``, else the entry context's own ``fillTs``). Never raises."""
  try:
    ctx = entry_context if isinstance(entry_context, dict) else {}
    hold_min = PLAYBOOK_HOLD_MIN.get(str(ctx.get("setupFamily") or "").strip().lower())
    if not hold_min:
      return None
    anchor = float(fill_ts if fill_ts is not None else ctx.get("fillTs"))
    return anchor + hold_min * 60.0 if math.isfinite(anchor) and anchor > 0 else None
  except (TypeError, ValueError):
    return None


def carry_hold_deadline(
  entry_context, now_ts, *, next_settlement_ts=None, interval_sec=None, interval_hours: float = 8.0,
  first_paid_ts=None, unpaid_as_of_ts=None,
) -> float | None:
  """When a funding-carry position may start being managed for profit, or None if it is not one.

  A carry trade earns from the funding transfer, so it only pays if it is still open when the transfer
  happens. Every other exit mechanic here is tuned for trades that live minutes — the measured median
  hold is 13 minutes against a settlement cycle of 60 to 480 minutes — so without this the carry
  playbook can never actually collect, and degrades into a directional punt whose edge we have
  measured at zero.

  This is deliberately NOT an opportunity decision: the model still chooses whether to take the trade
  and where the bracket goes. It only says that *the code's own* early profit-taking must not fire
  before the trade's thesis has had its one scheduled chance to pay. The exchange-side stop is
  untouched throughout, so the loss cap is exactly the one the model set.

  WHICH settlement, on WHOSE clock (2026-09-25). Until then this always used an epoch 8h grid, but
  KuCoin settles most contracts every 4h and extreme-funding ones every hour — and extreme funding is
  exactly the carry universe (15 of the first 18 carry trades were on 1h/4h contracts). The hold ran
  up to 7h past the payment it was waiting for, with breakeven, trail and early-cut all off. Sources,
  in order: the live exchange clock passed in (``next_settlement_ts`` + ``interval_sec``, seconds), then
  the clock stamped on the entry (``entry_context['funding']``), then the old 8h epoch grid. The result
  can be LATER than the 8h grid would give on an offset grid (TRUST fill 23:30 -> 03:00, not 00:00);
  that is the contract's real settlement, so it is right.

  WHEN THE INTERVAL CHANGED AFTER THE FILL (2026-09-25 review). Walking the LIVE grid back to the fill
  assumes the contract settled on today's grid ever since — false exactly when KuCoin shortens the
  interval because funding turned extreme, which is the carry universe. A carry filled 09:30 on an 8h
  clock (next 16:00) whose contract switches to 1h at 11:00 read a 10:00 "settlement" that never
  happened, the hold lifted at 11:05, and the trail could close it before the first real payment at
  12:00; the reverse (4h->8h) re-engaged a hold after the carry had already collected. So:

  * ``first_paid_ts`` — the first settlement after the fill in the exchange's own funding HISTORY
    (``first_settlement_in_history``, fetched by the poll loop's funding clock) — is exact and wins.
  * ``unpaid_as_of_ts`` — that history was read at this time and held no settlement after the fill —
    means the live ``next_settlement_ts`` (a real future settlement) is the first one.
  * Without history: if the live interval differs from the one stamped at entry by more than 1s, the
    grid changed after the fill, so the deadline is the EARLIER of the stamped clock's first settlement
    and the live next settlement (if after the fill) — never a walk of the new grid into the past.
  * Otherwise (same interval, or no stamp) the live grid is walked back to the fill as before.

  Returns the settlement epoch, clamped to the entry's own cycle so a position cannot be held open
  indefinitely by re-deriving a fresh deadline every poll.
  """
  if not isinstance(entry_context, dict):
    return None
  family = str(entry_context.get("setupFamily") or "").strip().lower()
  if family != "funding_carry":
    return None
  opened = entry_context.get("fillTs") or entry_context.get("ts")
  try:
    opened_f = float(opened)
  except (TypeError, ValueError):
    return None
  if not math.isfinite(opened_f) or opened_f <= 0:
    return None
  # Anchor on the ENTRY, not on "now": the deadline is the first settlement after the fill, so a
  # position that has already carried through it becomes normally managed instead of rolling forward.
  deadline = None
  stamped = _entry_funding_clock(entry_context)
  live_next = _pos_finite(next_settlement_ts)
  live_step = _pos_finite(interval_sec)
  paid = _pos_finite(first_paid_ts)
  unpaid_asof = _pos_finite(unpaid_as_of_ts)
  if paid is not None and paid > opened_f:
    deadline = paid                                   # the exchange's own record: exact
  elif unpaid_asof is not None and live_next is not None and live_next > max(opened_f, unpaid_asof):
    deadline = live_next                              # nothing paid since the fill; next one is real
  if deadline is None and live_next is not None and live_step is not None:
    stamped_step = _pos_finite(stamped[1]) if stamped is not None else None
    if stamped_step is not None and abs(live_step - stamped_step) > 1.0:
      # The interval changed after the fill: the live grid says nothing about the past.
      cands = [first_settlement_after(opened_f, stamped[0], stamped[1])]
      if live_next > opened_f:
        cands.append(live_next)
      cands = [c for c in cands if c is not None]
      deadline = min(cands) if cands else None
    else:
      deadline = first_settlement_after(opened_f, live_next, live_step)
  if deadline is None and stamped is not None:
    deadline = first_settlement_after(opened_f, stamped[0], stamped[1])
  if deadline is None:
    deadline = next_funding_settlement(opened_f, interval_hours=interval_hours)
  if deadline is None:
    return None
  try:
    if float(now_ts) >= deadline:
      return None
  except (TypeError, ValueError):
    return None
  return deadline


def held_position_noise_pct(entry_context) -> float | None:
  """The noise band of an OPEN trade, as a percentage of its entry price.

  One definition of "smaller than this is not information" now serves three places: the entry stop is
  floored to it, the trail rides one of them behind the peak, and — here — a price move smaller than
  one band on a symbol we already hold is not a reason to wake the model for a fresh decision.

  This is orchestration, not a veto. The position keeps its bracket, ProtectionManager still evaluates
  it every poll, and the agent still wakes on a move that clears the band, on any other symbol, and on
  its scheduled runs. It only stops the model being asked to re-decide an hours-long thesis every time
  price wiggles a quarter of the trade's own stop distance — which it was: the measured median hold is
  13 minutes against brackets whose targets need hours, and 16 of the last closes were the agent
  closing its own position (vs 2 by the profit-lock). NOTE: an earlier claim that those closes cost
  ~2.6R came from a replay that read futures candles in the wrong column order; re-measured correctly
  they slightly HELPED (+0.84R over 17). This mechanism stands on the timescale argument alone — a
  re-decision on a move smaller than the trade's own noise band is noise — not on a P&L claim.
  """
  if not isinstance(entry_context, dict):
    return None
  entry = entry_context.get("fillPrice") or entry_context.get("entryPrice")
  stop = entry_context.get("stopLossPrice")
  try:
    entry_f = float(entry)
    stop_f = float(stop)
    atr_mult = float(entry_context.get("stopAtrMult") or 0.0)
  except (TypeError, ValueError):
    return None
  if not (math.isfinite(entry_f) and math.isfinite(stop_f)) or entry_f <= 0 or atr_mult <= 0:
    return None
  risk_pct = abs(entry_f - stop_f) / entry_f * 100.0
  if not math.isfinite(risk_pct) or risk_pct <= 0:
    return None
  return risk_pct / atr_mult


def macro_event_window(
  events,
  now_ts,
  *,
  before_min: float = 60.0,
  after_min: float = 60.0,
  min_impact: str = "high",
):
  """The scheduled macro release we are currently near, or None.

  Scheduled macro data is the one *news* input with the same mechanical property that makes funding
  carry worth taking: you do not have to predict the event, only know that it is coming. CPI and FOMC
  dates are published a year ahead, so this needs a calendar rather than a news feed — no latency race,
  which is a race a 60-second poll loop with an LLM in it would lose by construction.

  The window widths default to one hour either side because that is where the effect is measured to
  live, not because an hour is a round number: through 2026 BTC's explanatory power against CPI
  surprises concentrated at the **one-hour** horizon (Block Scholes), and single prints moved it 4-8%
  intraday. Note the effect is DECAYING — BTC shrugged off the July 2026 print and Deribit's CPI-day
  premium fell from +25% to under 5% — which is exactly why the post-event side is a scored playbook
  (``macro_event``) that de-sizes itself rather than an assumption.

  Returns a dict with ``phase`` in {"before", "after"}, the event, and minutes to/since it. Unknown or
  malformed rows are skipped, and an empty calendar returns None, so a stale or failed fetch degrades
  to ordinary behaviour instead of blocking trading.
  """
  try:
    now = float(now_ts)
  except (TypeError, ValueError):
    return None
  if not math.isfinite(now):
    return None
  wanted = str(min_impact or "high").strip().lower()
  best = None
  for row in events or []:
    if not isinstance(row, dict):
      continue
    impact = str(row.get("impact") or "").strip().lower()
    if wanted == "high" and impact != "high":
      continue
    try:
      ets = float(row.get("ts"))
    except (TypeError, ValueError):
      continue
    if not math.isfinite(ets):
      continue
    delta_min = (ets - now) / 60.0
    if 0 <= delta_min <= max(0.0, float(before_min)):
      cand = {"phase": "before", "event": row, "minutesTo": round(delta_min, 1)}
    elif -max(0.0, float(after_min)) <= delta_min < 0:
      cand = {"phase": "after", "event": row, "minutesSince": round(-delta_min, 1)}
    else:
      continue
    # Nearest event wins when two are close together (CPI and a Fed speaker can share a morning).
    if best is None or abs(delta_min) < best[0]:
      best = (abs(delta_min), cand)
  return best[1] if best else None


def macro_calendar_refresh_reason(
  events,
  updated_ts,
  now_ts,
  *,
  max_age_hours: float = 24.0,
) -> str | None:
  """Why the macro calendar needs refreshing now, or None when it is current.

  The schedule itself is published a year ahead, so a refresh is only needed to roll the window
  forward and pick up the rare rescheduling — daily is enough, which is where ``max_age_hours``
  comes from; it is a property of how the data is published, not of any market regime.

  This decision lives in CODE because leaving it to the model failed in a specific, self-reinforcing
  way (2026-09-23): the refresh only ran when the Research Agent ran, research is forced only after
  several runs with no trade, and forcing is blocked while positions are open. During a winning
  trend the book is almost never flat, so research never ran and the calendar sat 67h stale holding a
  single event — the better the bot traded, the blinder the macro guard became.

  Returns "never refreshed", "stale (NNh old)", or "no upcoming events" — or None.
  """
  try:
    now = float(now_ts)
  except (TypeError, ValueError):
    return None
  try:
    updated = float(updated_ts) if updated_ts is not None else None
  except (TypeError, ValueError):
    updated = None
  if updated is None or not math.isfinite(updated) or updated <= 0:
    return "never refreshed"
  age_h = (now - updated) / 3600.0
  if age_h > float(max_age_hours):
    return f"stale ({age_h:.0f}h old)"
  upcoming = 0
  for row in events or []:
    try:
      if isinstance(row, dict) and float(row.get("ts")) > now:
        upcoming += 1
    except (TypeError, ValueError):
      continue
  if upcoming == 0:
    return "no upcoming events"
  return None


def macro_event_entry_block(window, *, enabled: bool = True) -> str | None:
  """Reason to decline NEW risk right now because a scheduled release is imminent, else None.

  This is a risk control, not an opportunity call — the same family as the drawdown circuit breaker
  and the portfolio-heat cap, and it makes no claim about direction. It only refuses to *open* fresh
  exposure in the minutes before a print that is known to repeatedly move the market several times a
  typical stop distance. Existing positions are left entirely alone: they keep their brackets and the
  model is told the event is coming so it can decide for itself whether to stand aside or hold.

  Deliberately silent AFTER the event: that side is the model's to trade via setup_family='macro_event'.
  """
  if not enabled or not isinstance(window, dict) or window.get("phase") != "before":
    return None
  ev = window.get("event") or {}
  name = str(ev.get("name") or "scheduled macro release")
  return (
    f"Macro event blackout: {name} in {window.get('minutesTo')} min — no NEW risk opened into a "
    "scheduled high-impact release (open positions keep their brackets and are unaffected)"
  )


def verify_declared_setup(setup_family, *, side=None, funding_setup=None, macro_window=None) -> str | None:
  """Reason a DECLARED playbook does not match reality, or None when the declaration checks out.

  The declaration carve-out (:func:`allow_declared_setup`) exists because ``breakout`` and
  ``range_edge`` are judgement calls with no computable trigger — they could never reach the book
  otherwise, so the model's word is the only evidence available and rightly decides.

  ``funding_carry`` and ``macro_event`` are different in kind: both have an OBJECTIVE trigger the code
  can evaluate itself — is funding actually extreme enough to pay, is a release actually inside the
  window. Accepting those on the label alone turns the carve-out into a universal gate-bypass token,
  and it happened live on 2026-09-02: XMR funding was 0.0523%/8h against a 0.0700% threshold, so
  ``funding_carry_setup`` returned None and "FUNDING CARRY AVAILABLE" had never once been logged — yet
  a short was declared ``funding_carry``, admitted past the 1h gate on the label, and closed at -0.6R.
  The carry it stood to earn was 0.0523% against a 1.89% stop, a 1:36 ratio: it was a directional
  short wearing a carry label, and the ``funding_carry`` scoreboard was being scored on it.

  This does NOT decide whether the trade is a good idea — that stays the model's call. It only says a
  mechanical playbook must actually have its mechanism present. The same trade may still be taken
  under the family it really is, where it faces that family's ordinary gates and is scored honestly.
  Families with no computable trigger are always accepted here.
  """
  fam = str(setup_family or "").strip().lower()

  if fam == "funding_carry":
    if not isinstance(funding_setup, dict):
      return (
        "declared 'funding_carry' but funding is not extreme enough to pay for the trade — the "
        "measured rate does not clear the threshold derived from round-trip cost, so there is no "
        "carry to collect. Declare the playbook this really is, or take a symbol whose funding does "
        "qualify (analyze_market_context reports futures.fundingSetup when one does)"
      )
    paid_side = str(funding_setup.get("side") or "").strip().lower()
    declared_side = str(side or "").strip().lower()
    if paid_side and declared_side and paid_side != declared_side:
      return (
        f"declared 'funding_carry' on a {declared_side.upper()} but funding is "
        f"{funding_rate_label(funding_setup.get('fundingRate') or 0.0, funding_setup.get('fundingIntervalHours'))}, "
        f"so it is the {paid_side.upper()} side that is PAID — this entry would pay the carry, not receive it"
      )
    return None

  if fam == "macro_event":
    phase = (macro_window or {}).get("phase") if isinstance(macro_window, dict) else None
    if phase != "after":
      return (
        "declared 'macro_event' but no high-impact release has just landed — this playbook is the "
        "resolution window AFTER a scheduled print, and macroEvents shows none in that window"
      )
    return None

  # breakout / range_edge / anything else: no computable trigger exists, so the declaration stands.
  return None


def tf_conflict_opposes(timeframe_conflict, bias_15m, side) -> bool:
  """True when the timeframe-conflict gate's condition holds against ``side``: the summary flags a
  timeframe conflict AND a non-neutral 15m bias opposes the entry.

  ONE statement of the condition, shared by the order path (``tools._place_futures_limit_order_impl``),
  the gate-state reading (``tools.directional_gates_against``) and ``entryMap.fadeSetup``. That gate has
  no fade route — only a verified mechanical playbook passes it — so a fade the 15m opposes under a
  conflict is refused in code. On Sep 28 the analysis advertised TAO x2 / FIL fade longs that this gate
  then refused ("TF CONFLICT BLOCK"): the hint must not offer what the gate refuses.
  """
  s = str(side or "").strip().lower()
  if s in ("long",):
    s = "buy"
  elif s in ("short",):
    s = "sell"
  b = str(bias_15m or "").strip().lower()
  if not timeframe_conflict or b == "neutral":
    return False
  return (b == "bearish" and s == "buy") or (b == "bullish" and s == "sell")


def fade_setup_available(rsi, cfg: RegimeConfig):
  """Flag a live fade-extreme opportunity at analysis time, so the playbook is FINDABLE.

  Unblocking the gates was necessary but not sufficient: over the first 39 measured signals, 38 were
  `continuation` and only one was a fade. The model was not withholding fades — it had no prompt at
  the moment of decision telling it one was on the table. Every piece of guidance the analysis emits
  (entry_hint, the entryMap note, the ATR-extension framing) is written for arriving at a good price
  on a *trend* trade, and the regime label reads "trending" on ~93% of symbols, so the mean-reversion
  hints keyed on "ranging" essentially never fire.

  This says the quiet part out loud: RSI is at an extreme, a fade is permitted here, and it must be
  declared as such to pass the alignment gates. It asserts nothing about whether fading is a good
  idea — `signalEdge.by_family` keeps that score, and risk follows the measurement. It exists so the
  hypothesis can be *tested at all*, which it currently cannot be at one probe per 39.

  Returns ``None`` when there is no extreme, else a dict describing the available direction.
  """
  if not getattr(cfg, "fade_extreme_enabled", False):
    return None
  try:
    value = float(rsi)
  except (TypeError, ValueError):
    return None
  if not math.isfinite(value):
    return None
  oversold = float(getattr(cfg, "fade_extreme_oversold_rsi", 30.0))
  overbought = float(getattr(cfg, "fade_extreme_overbought_rsi", 70.0))
  if value <= oversold:
    side, why = "buy", f"15m RSI {value:.0f} <= {oversold:.0f} (oversold)"
  elif value >= overbought:
    side, why = "sell", f"15m RSI {value:.0f} >= {overbought:.0f} (overbought)"
  else:
    return None
  return {
    "side": side,
    "rsi15m": round(value, 1),
    "reason": why,
    "note": (
      f"FADE SETUP AVAILABLE — {why}. A {side.upper()} here fades the stretch back toward value. "
      "This is a different PLAYBOOK from trend continuation, and the 1h/daily will oppose it by "
      "definition — that is what makes it a fade, not a reason to skip it. To take it you MUST pass "
      "setup_family='fade_extreme' to place_futures_limit_order; without that declaration the "
      "alignment gates reject it. It is scored separately in signalEdge.by_family, so taking it is "
      "how the bot learns whether this playbook pays."
    ),
  }


def allow_fade_extreme(
  *,
  side: str,
  setup_family: str | None,
  rsi: float | None,
  cfg: RegimeConfig,
) -> bool:
  """Permit a declared FADE-EXTREME entry past the trend-alignment gates.

  The bot could only ever express one playbook. Its `market_regime` label read "trending" on 68 of 69
  recorded entries, so the mean-reversion hints never fired; the daily gate blocks counter-daily
  entries; and the 1h-alignment gate blocks any entry the 1h opposes. A fade of an oversold extreme
  has the 1h opposing it *by definition* — that is what makes it a fade — so the architecture made the
  setup unreachable. Meanwhile the family it could express, trend continuation, measured -0.017% gross
  over 3,408 samples on the live universe: flat, and flat does not cover a 0.10% round trip.

  This does not assert that fading works. Measured on the same 50 days it was positive in both halves
  but only t~1.0-1.6 over 135 independent events — suggestive, not established, and mean reversion
  always flatters itself in a range. The point is to let the setup REACH the model so
  `edge.signal_edge_stats` can score it per family and risk can follow whatever actually pays. An
  unmeasurable hypothesis can never be disproved either.

  The extreme test uses the textbook RSI 30/70 bands rather than anything fitted to this sample, and
  requires the extreme to be *against* the entry direction — buying only into oversold, selling only
  into overbought. Everything downstream (stop floor, RR floor, risk budget, family sizing) still
  applies, so this widens what may be proposed, never what may be risked.
  """
  if not getattr(cfg, "fade_extreme_enabled", False):
    return False
  if str(setup_family or "").strip().lower() != "fade_extreme":
    return False
  try:
    value = float(rsi)
  except (TypeError, ValueError):
    return False
  if not math.isfinite(value):
    return False
  s = (side or "").lower()
  if s in ("buy", "long"):
    return value <= float(getattr(cfg, "fade_extreme_oversold_rsi", 30.0))
  if s in ("sell", "short"):
    return value >= float(getattr(cfg, "fade_extreme_overbought_rsi", 70.0))
  return False


def allow_declared_setup(
  *,
  setup_family: str | None,
  cfg: RegimeConfig,
) -> bool:
  """Permit a deliberately-declared alternative playbook past the trend-alignment gates.

  The alignment gates (daily + 1h) only ever admit a *trend-aligned* entry freely, and a trend-aligned
  entry is tagged ``continuation`` by ``edge.infer_setup_family``. So continuation was the only playbook
  that could reach the book at all: it accumulated ~every probe, measured "no edge", and the bot kept
  taking it because it had nothing else it was allowed to express. ``allow_fade_extreme`` opened ONE
  escape hatch, keyed on a genuine RSI extreme. But ``breakout`` and ``range_edge`` had no hatch and are
  never auto-inferred, so a counter-trend breakout or range fade was rejected before it could ever log a
  probe — no placement, no probe, ``samples: 0`` forever. The taxonomy listed five families while the
  gates made three of them structurally unreachable.

  This generalises the fade-extreme carve-out: a family the operator has listed in
  ``declarable_setup_families`` is admitted past the gates *on the model's declaration alone*. That is
  deliberate and philosophy-consistent — WHICH playbook to run is an OPPORTUNITY call (the model's job),
  and a hardcoded trend gate deciding it is exactly the kind of veto this codebase avoids. Survival is
  still fully code-governed, just DOWNSTREAM of the gate rather than at it: the probe is recorded at the
  call, ``family_explore_factor`` sizes an unproven playbook down to exploration-size, ``family_size_factor``
  shrinks it if it measures a shortfall, and ``family_stand_aside`` puts it at zero stake while, over a
  real sample, its net return is not above its own standard error (t = net/SE < 1 — "no edge", or a
  positive net still inside its noise). So a declared breakout that turns out not to pay still logs its
  evidence and is then sized down, and to zero — by MEASUREMENT, not by a pre-trade trend veto.
  This widens what may be PROPOSED, never what may be RISKED.

  No market-condition test is attached on purpose. A regime filter (e.g. "only range_edge in a ranging
  tape") would re-block the family, because the live ``market_regime`` label reads "trending" ~93% of the
  time — that mislabel is precisely why range_edge never fired. The declaration is the trigger; the
  scoreboard is the judge.
  """
  if not getattr(cfg, "declared_setups_enabled", False):
    return False
  fam = str(setup_family or "").strip().lower()
  if not fam:
    return False
  declarable = tuple(str(f).strip().lower() for f in (getattr(cfg, "declarable_setup_families", ()) or ()))
  return fam in declarable


# Playbooks that do NOT earn their payoff from the daily trend continuing, and whose mechanism
# verify_declared_setup can check on its own. Both properties are required — see
# allow_mechanical_setup for why neither alone is enough.
MECHANICAL_SETUP_FAMILIES = ("funding_carry", "macro_event")


def allow_mechanical_setup(
  *,
  setup_family: str | None,
  cfg: RegimeConfig,
) -> bool:
  """Permit a non-directional playbook past the daily-EXHAUSTION gate.

  Anti-FOMO exists to refuse one specific bet: "this trend has run 80 RSI points and I want to bet it
  runs further." That is a good refusal. But the gate identifies that bet by *side vs daily bias*
  alone, so it cannot distinguish it from a trade whose payoff has nothing to do with the trend. It
  charged the full anti-FOMO veto against a ``funding_carry`` — whose return is the funding payment,
  collected at settlement, whether price goes up, down or nowhere.

  Live cost, 2026-09-10/11: RAY-USDT rallied ~96% in a week on tokenized-stock volume, dragging daily
  RSI to 83 while funding went to **-0.19%/8h paid to longs**. The agent proposed the carry long
  ~54 times over two days. Every one was refused "Daily exhaustion: bullish trend overextended — no
  continuation entry", and it correctly never retried or relabelled. The opposite side was no escape
  either: the fade short is stood aside as a measured no-edge family. With the whole market bullish
  AND overbought at once (BTC 14d RSI ~80, 56% of alts back above their 200DMA), that intersection
  closed both halves of the daily gate and the book went to **zero orders** while the poll loop kept
  running ~190 times a day.

  The branch below this one, for an entry OPPOSING a healthy daily, has four escape hatches. The
  exhaustion branch had exactly one, ``allow_trend_aligned_short``, which requires a bearish daily and
  a sell. A buy into an exhausted bullish daily had no path at all, whatever it declared.

  Why this is narrower than ``allow_declared_setup``, which admits any declared family on the model's
  word: there, the thing being bypassed is a *direction* gate, and direction is the model's call. Here
  the thing being bypassed is an *extension* gate, and "I promise this isn't FOMO" is exactly the claim
  a label cannot be trusted to make — accepting it would make anti-FOMO one word away from disabled,
  which is how the 2026-09-02 ``funding_carry`` bypass happened (see verify_declared_setup). So this
  admits only families that are BOTH non-directional in their thesis AND objectively verifiable, and
  the caller must still run verify_declared_setup: a ``funding_carry`` must show funding that actually
  clears the cost-derived threshold and pays the side being entered. ``breakout`` and ``range_edge``
  are deliberately excluded — a breakout long at RSI 83 *is* the continuation bet anti-FOMO is for.

  Survival stays downstream and unchanged: the probe is recorded, ``family_explore_factor`` sizes an
  unproven playbook to exploration-size, and ``family_stand_aside`` drops it to zero while its measured
  net is not above its own standard error (t < 1). This widens what may be PROPOSED, never what may be
  RISKED.
  """
  if not allow_declared_setup(setup_family=setup_family, cfg=cfg):
    return False
  return str(setup_family or "").strip().lower() in MECHANICAL_SETUP_FAMILIES


def coherent_risk_fraction(
  configured_fraction,
  max_daily_drawdown_pct,
  max_consecutive_losses,
):
  """The risk-per-trade fraction that is actually consistent with the circuit breakers.

  A per-trade risk budget and a daily drawdown stop are not independent settings: if one trade risks
  R% and the day halts at D%, the bot can only absorb D/R losers before it stops trading. The live
  config asked for 2% per trade against a 3% daily stop — **two losses would end the day**, on an
  account taking 5-9 trades a day. That inconsistency went unnoticed for months only because realized
  risk was never actually 2% (it averaged 0.52%, because sizing merely *capped* at the budget instead
  of targeting it), so the drawdown stop never had a chance to bite.

  Deriving the fraction from limits the operator already set keeps the two coherent with no extra
  knob to maintain: allow ``max_consecutive_losses`` full stop-outs plus one before the daily stop
  trips. With 3% / (3+1) that is 0.75%. Never raises above ``configured_fraction`` — the configured
  value stays a ceiling, so this can only make the posture more survivable.
  """
  try:
    configured = float(configured_fraction)
  except (TypeError, ValueError):
    return {"value": 0.0, "source": "invalid"}
  if configured <= 0:
    return {"value": 0.0, "source": "disabled"}
  try:
    drawdown = float(max_daily_drawdown_pct) / 100.0
    losses = int(max_consecutive_losses)
  except (TypeError, ValueError):
    return {"value": configured, "source": "configured"}
  if drawdown <= 0 or losses <= 0:
    return {"value": configured, "source": "configured"}
  derived = drawdown / (losses + 1)
  if derived >= configured:
    return {"value": configured, "source": "configured", "derived": derived}
  return {
    "value": derived,
    "source": "derived",
    "configured": configured,
    "reason": (
      f"{drawdown:.1%} daily drawdown stop / {losses + 1} tolerated stop-outs = {derived:.2%} per trade "
      f"(configured {configured:.2%} would halt the day after {max(1, int(drawdown / configured))} losses)"
    ),
  }


def risk_targeted_notional(*, entry, stop_loss, equity_usd, risk_fraction):
  """Notional that puts exactly ``risk_fraction`` of equity at risk for this stop distance.

  The counterpart to :func:`bracket_risk_scale`, which only ever *shrinks* a model-requested size.
  Capping alone is not sizing: it leaves the actual bet to whatever notional the model happened to
  name, so the live account's realized risk ranged over **18.9x** (min $0.06, max $1.17 on a ~$68
  account) with no relation to conviction or outcome. The cost of that is not theoretical — across the
  35 recorded lifecycles the winners were systematically the small bets and the losers the large ones,
  so the last 9 trades came in at **+0.50R but -$0.12**. A positive edge only becomes money if every
  trade bets the same fraction of it.

  Returns ``None`` when inputs cannot form a sizing decision, so callers keep their previous behavior.
  """
  try:
    e = float(entry)
    sl = float(stop_loss)
    equity = float(equity_usd)
    fraction = float(risk_fraction)
  except (TypeError, ValueError):
    return None
  if e <= 0 or sl <= 0 or equity <= 0 or fraction <= 0:
    return None
  stop_fraction = abs(e - sl) / e
  if stop_fraction <= 0:
    return None
  return (equity * fraction) / stop_fraction


def reward_risk_ratio(side: str, entry, take_profit, stop_loss):
  """Reward:risk of an entry bracket — |TP - entry| / |entry - SL| — or None if it can't form.

  Returns None when inputs are non-numeric, the stop distance is non-positive, or the TP/SL sit on
  the wrong side of entry for the direction (a long needs TP above and SL below entry; a short the
  reverse). Callers treat None as a reject: a bracket that can't be measured shouldn't be traded.
  """
  try:
    e = float(entry)
    tp = float(take_profit)
    sl = float(stop_loss)
  except (TypeError, ValueError):
    return None
  s = (side or "").lower()
  if s in ("buy", "long"):
    reward = tp - e
    risk = e - sl
  elif s in ("sell", "short"):
    reward = e - tp
    risk = sl - e
  else:
    return None
  if risk <= 0 or reward <= 0:
    return None
  return reward / risk


def net_reward_risk_ratio(
  side: str,
  entry,
  take_profit,
  stop_loss,
  *,
  fee_rate: float = 0.0,
  slippage_rate: float = 0.0,
):
  """Reward/risk after estimated entry+exit fees and slippage.

  Gross chart distance is not trade expectancy: friction reduces a winner and increases a loser.
  Rates are per side, matching the execution gate's existing conservative cost model. Returns
  ``None`` for an invalid bracket and ``0`` when costs consume all projected reward.
  """
  gross = reward_risk_ratio(side, entry, take_profit, stop_loss)
  if gross is None:
    return None
  try:
    e = float(entry)
    tp = float(take_profit)
    sl = float(stop_loss)
    rate = max(0.0, float(fee_rate)) + max(0.0, float(slippage_rate))
  except (TypeError, ValueError):
    return None
  direction = str(side or "").lower()
  if direction in {"buy", "long"}:
    gross_reward = tp - e
    gross_risk = e - sl
  else:
    gross_reward = e - tp
    gross_risk = sl - e
  net_reward = gross_reward - (e + tp) * rate
  net_risk = gross_risk + (e + sl) * rate
  if net_risk <= 0:
    return None
  return max(0.0, net_reward) / net_risk


def concentration_scale(
  notional_usd: float,
  total_equity_usd: float,
  max_pct: float,
  existing_notional_usd: float = 0.0,
) -> float:
  """Shrink an order so projected same-symbol notional stays within the equity cap.

  Returns 1.0 when the cap is disabled (max_pct<=0), equity is unknown (<=0), or the position is
  already within the cap. Caps the per-position blast radius regardless of leverage.
  """
  try:
    notional = float(notional_usd)
    equity = float(total_equity_usd)
    pct = float(max_pct)
    existing = max(0.0, float(existing_notional_usd))
  except (TypeError, ValueError):
    return 1.0
  if pct <= 0 or equity <= 0 or notional <= 0:
    return 1.0
  cap = pct * equity
  remaining = max(0.0, cap - existing)
  if notional <= remaining:
    return 1.0
  return max(0.0, remaining / notional)


def risk_capped_contracts(
  requested_contracts: int,
  lot_size: int,
  multiplier: float,
  entry_price: float,
  stop_price: float,
  equity_usd: float,
  risk_fraction: float,
  existing_risk_usd: float = 0.0,
) -> int:
  """Cap a new leg by the remaining risk budget for the whole position lifecycle."""
  try:
    requested = int(requested_contracts)
    lot = max(1, int(lot_size))
    risk_per_contract = float(multiplier) * abs(float(entry_price) - float(stop_price))
    remaining = max(0.0, float(equity_usd) * float(risk_fraction) - float(existing_risk_usd))
  except (TypeError, ValueError):
    return int(requested_contracts)
  if requested <= 0 or risk_per_contract <= 0:
    return requested
  maximum = int(math.floor((remaining / risk_per_contract) / lot) * lot)
  return min(requested, maximum)


def add_on_guard_reason(
  *,
  current_qty: float,
  new_side: str,
  avg_entry: float,
  protective_stop: float | None,
  proposed_stop: float,
  fee_buffer_fraction: float = 0.0,
) -> str | None:
  """Reject pyramiding that reverses, re-risks, or loosens an existing lifecycle."""
  qty = float(current_qty)
  side = str(new_side or "").lower()
  same_direction = (qty > 0 and side == "buy") or (qty < 0 and side == "sell")
  if not same_direction:
    return "Opposite-side entry would implicitly reverse an open position; close it explicitly with reduce_only first"
  if protective_stop is None:
    return "Add-on blocked until the existing position has a verified breakeven-or-better stop"
  entry = float(avg_entry)
  stop = float(protective_stop)
  proposed = float(proposed_stop)
  fee = max(0.0, float(fee_buffer_fraction))
  breakeven = entry * (1 + fee) if qty > 0 else entry * (1 - fee)
  locked = stop >= breakeven if qty > 0 else stop <= breakeven
  if not locked:
    return "Add-on blocked until existing lifecycle risk is locked at breakeven"
  loosens = proposed < stop if qty > 0 else proposed > stop
  if loosens:
    return "Add-on stop would loosen existing protection"
  return None


def oi_price_signal(price_direction: str | None, oi_trend: str | None) -> tuple[str, str]:
  """Classify price/OI quadrants only when a real, timestamped OI trend exists."""
  price = str(price_direction or "").lower()
  oi = str(oi_trend or "").lower()
  if price not in {"up", "down"} or oi not in {"up", "down"}:
    return "neutral", "Open-interest change is unavailable or flat; do not use OI as confirmation."
  if price == "up" and oi == "up":
    return "strong_trend", "Rising price + rising OI supports trend continuation."
  if price == "up" and oi == "down":
    return "short_covering", "Rising price + falling OI suggests short covering; do not treat it as fresh long conviction."
  if price == "down" and oi == "up":
    return "aggressive_shorts", "Falling price + rising OI indicates new short positioning and bearish continuation risk."
  return "long_capitulation", "Falling price + falling OI indicates long liquidation/capitulation and possible exhaustion."


def allow_reversal_long(
  *,
  daily_bias: str,
  side: str,
  bias_1h: str,
  bias_15m: str,
  confidence,
  cfg: RegimeConfig,
) -> bool:
  """True if a LONG should be permitted past a bearish daily gate because a reversal is confirmed.

  The daily gate hard-blocks longs while the 1D trend reads bearish — a lagging signal that stays
  bearish through the *bottom* of a move, so the bot structurally cannot catch the reversal (it sat
  out an +11% ETH bounce in the Jul 2-5 2026 chop, blocked from every long). This yields the gate ONLY
  when the lower timeframes have clearly turned up (1h and 15m both bullish) and confidence clears a
  high bar — so it fires on a confirmed turn, not on knife-catching a falling market. The R:R floor
  still applies to whatever it lets through, and non-major alts remain blocked by the correlation gate.
  """
  if not cfg.reversal_longs_enabled:
    return False
  if str(daily_bias or "").strip().lower() != "bearish" or (side or "").lower() not in ("buy", "long"):
    return False
  if str(bias_1h or "").strip().lower() != "bullish":
    return False
  if cfg.reversal_long_require_15m and str(bias_15m or "").strip().lower() != "bullish":
    return False
  try:
    if float(confidence or 0.0) < cfg.reversal_long_min_confidence:
      return False
  except (TypeError, ValueError):
    return False
  return True


def allow_reversal_short(
  *,
  daily_bias: str,
  side: str,
  bias_1h: str,
  bias_15m: str,
  confidence,
  cfg: RegimeConfig,
) -> bool:
  """True if a SHORT should be permitted past a bullish daily gate because a roll-over is confirmed.

  Exact mirror of `allow_reversal_long`. When the market flipped to a bullish daily regime
  (July 2026 recovery), the daily gate blocked every short while intraday had clearly turned down
  (Jul 7-8 pullback: SOL -5%, ETH -2.3% with 'daily is bullish, shorts blocked' repeating in the
  log) — the same lagging-daily straitjacket as before, mirrored. Yields the gate ONLY when 1h and
  15m are both bearish and confidence clears a high bar: a confirmed turn, not fading strength.
  The per-symbol R:R floor, bench, and sizing throttles still apply to whatever passes.
  """
  if not cfg.reversal_shorts_enabled:
    return False
  if str(daily_bias or "").strip().lower() != "bullish" or (side or "").lower() not in ("sell", "short"):
    return False
  if str(bias_1h or "").strip().lower() != "bearish":
    return False
  if cfg.reversal_short_require_15m and str(bias_15m or "").strip().lower() != "bearish":
    return False
  try:
    if float(confidence or 0.0) < cfg.reversal_short_min_confidence:
      return False
  except (TypeError, ValueError):
    return False
  return True


def allow_trend_aligned_short(
  *,
  daily_exhausted: bool,
  daily_bias_raw: str,
  side: str,
  bias_1h: str,
  bias_15m: str,
  confidence,
  cfg: RegimeConfig,
) -> bool:
  """True if a SHORT into an exhausted-bearish daily should be permitted past the anti-FOMO gate.

  Requires the lower timeframes to confirm the downtrend is resuming (1h bearish, and 15m bearish
  unless disabled) plus a higher confidence bar — so it fires on trend continuation, not on
  shorting a fresh oversold bounce that may squeeze.
  """
  if not cfg.trend_shorts_enabled:
    return False
  if not (daily_exhausted and daily_bias_raw == "bearish" and (side or "").lower() == "sell"):
    return False
  if bias_1h != "bearish":
    return False
  if cfg.trend_short_require_15m and bias_15m != "bearish":
    return False
  try:
    if float(confidence or 0.0) < cfg.trend_short_min_confidence:
      return False
  except (TypeError, ValueError):
    return False
  return True
