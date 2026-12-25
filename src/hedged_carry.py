"""Hedged cash-and-carry, SHADOW ONLY (Dec 20 2026).

Long spot + short perp on the same coin, in equal base units, held while the perp's funding pays the short.
Price cancels between the legs (up to the basis), so the pair earns funding minus four legs of fees. It is
the one funding edge with years of evidence behind it (He, Manela, Ross & von Wachter: BTC/ETH ~6-11%/yr
2020-24 at low fees, ~4% in 2025), and it is SMALL: a 45-day KuCoin replay on Dec 20 2026 found about
+0.1-0.3% of notional per trade after fees, t ~1, with one leg mismatch of -11%
(docs/analysis/2026-12-20-why-it-is-not-making-money.md). The bot's own one-leg "carry" is a directional
trade and lost; this is the hedged version, measured before anyone puts money on it.

THIS MODULE NEVER TRADES. It opens and closes VIRTUAL pairs at live quotes:

* entry at the spot ASK and the perp BID (what a taker gets), exit at the spot BID and the perp ASK, so both
  spreads are paid; four taker fees at the exchange's own per-symbol rates (spot fee class coefficient
  included, no VIP or KCS discount);
* funding credited only from the exchange's SETTLED history (``/contract/funding-rates``), per settlement, on
  each contract's own clock (1h/4h/8h), on the perp leg's value at the time;
* a pair "fills" only if this account could really put it on: at least one contract lot inside
  ``notional_usdt`` and enough size in both books. When the top level is too thin, the depth-20 books are
  read (a few candidates per scan) and the pair fills at the average price of walking them, and the bar is
  checked again at that cost. A close walks the books the same way; marks between use the top of book;
* every scan marks open pairs to their exit quotes and keeps the highest perp price seen against the short
  (the hedge leg's liquidation risk), sampled per scan, so a wick between scans is missed.

One entry rule and one exit rule, mirroring the Dec 20 replay so the shadow tests what was replayed:

* ENTER when the rate that just settled covers the pair's estimated round trip (four fees + both spreads,
  read live per pair) within ``payments_to_cover`` settlements, and the rate now forming is not negative
  (never open what the exit rule would close), and both legs are priced alike (within 10%, or it is no hedge). Cheapest to cover first. Positive funding only: the reverse
  pair needs borrowed spot, and only a few dozen alts are margin-borrowable on KuCoin. The bar is WIDE on
  purpose (10): the replay's ~3 assumed a fee-only round trip, and on Dec 20 2026 the extreme rates sat on
  thin books with 2-12% round trips, so a 3-settlement bar would record nothing and teach nothing.
* EXIT at the last scan before a settlement whose forming rate is negative, so it is never paid. No time stop
  and no take profit: a pair that keeps being paid stays open, the way a real carry would.

Every pair stores its entry rate against its cost (``coverPayments``), so the report's bands show which part of
that range actually pays. That is how a live bar would be chosen, without running a second rule.

Report-only: dashboard (ratios only), Supervisor, an hourly log line. Never the trading prompt (a test greps
agent.py and tools.py): the LLM trader and this record stay independent. Going live would need its own code
(spot buy + perp short + margin) and the owner's yes; ``liveReview`` only says whether the record has reached
the bar the owner set (t >= 2 on >= 20 closed pairs).

Total by construction: every exchange read is bounded by the poll loop's measurement budget, backed off after
a failure and logged at WARNING once per failure streak; nothing here raises into the loop.
"""
from __future__ import annotations

import copy
import logging
import math
import statistics
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .utils import normalize_symbol

logger = logging.getLogger(__name__)

HEDGED_CARRY_MODES = ("off", "shadow")

CLOSED_CAP = 500             # closed pairs kept (oldest dropped); the report reads all of them
RECENT_ROWS = 12             # closed pairs listed in the report
NEAREST_ROWS = 5             # pairs closest to the entry bar, listed per scan (what the shadow is waiting for)
_RETRY_SEC = 300             # first retry after a failed read; doubles per failure
_RETRY_MAX_SEC = 3600        # ...up to this
_PUBLISH_LAG_SEC = 60        # wait this long after a settlement before asking the history for it
_GIVE_UP_SEC = 6 * 3600      # a settlement the history never lists is written off after this
_UNPRICED_SCANS = 4          # an open pair with no usable quotes this many scans in a row closes at its last marks
_BOOK_WALKS_PER_SCAN = 4     # candidates per scan whose order books are read when the top level is too thin
_LOG_SEC = 3600              # the hourly status line
# A validity check, not a tuning knob: the two legs only hedge each other when they price the same thing. A
# perp follows an index of several exchanges, and KuCoin's own spot can be cut off from it (Dec 21 2026: TAC
# spot 0.00030 vs perp 0.00056, +87%; the 4 h pair booked +18.5% of pure price noise and turned the record
# positive). Across 440 pairs on Dec 25 the median gap was 0.5% and the 95th percentile 4.7%.
_MAX_ENTRY_GAP = 0.10
_MATCH_SEC = 60              # a settlement in the history matches an expected one within this many seconds

# Keys a published row may carry. The report is built field by field from these, never by copying a stored
# row: stored rows also hold sizes (lots, base quantity), which never leave the bot (disclosure policy).
_PART_KEYS = ("netPct", "fundingPct", "feesPct", "spreadPct", "basisPct", "pricePct")


# ── small helpers ────────────────────────────────────────────────────────────

def _f(value: Any) -> Optional[float]:
  try:
    out = float(value)
  except (TypeError, ValueError):
    return None
  return out if math.isfinite(out) else None


def _spent(budget: Any) -> bool:
  """True (and counted) when a measurement budget is given and used up; no budget = unbounded."""
  if budget is None:
    return False
  try:
    if budget.spent():
      budget.defer()
      return True
  except Exception:
    return False
  return False


def _mean_t(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
  """Mean and t = mean / (stdev / sqrt(n)); t is None below two values or with zero spread."""
  if not values:
    return None, None
  mean = statistics.fmean(values)
  if len(values) < 2:
    return mean, None
  sd = statistics.stdev(values)
  if sd <= 0:
    return mean, None
  return mean, mean / (sd / math.sqrt(len(values)))


def _r(value: Optional[float], nd: int = 4) -> Optional[float]:
  return None if value is None else round(float(value), nd)


# ── quotes: one scan of the whole universe from three public calls ──────────

def parse_quotes(contracts: Iterable[Any], spot_tickers: Iterable[Any], futures_tickers: Iterable[Any],
                 now: float, *, reachable: Optional[Callable[[str, set], Optional[bool]]] = None
                 ) -> Dict[str, Dict[str, Any]]:
  """Per USDT-margined perp with a live spot pair: both books' best bid/ask and size, both taker fees, the
  funding rate that just settled and the one forming, the next settlement time and the contract's sizing.

  ``contracts`` is ``/api/v1/contracts/active``, ``spot_tickers`` the spot ``allTickers`` rows,
  ``futures_tickers`` the futures ``allTickers`` rows. ``reachable(fsym, quoted_spot_symbols)`` is the bot's
  ONE reachability check (agent._bot_can_trade); False drops the contract, None (list unavailable) keeps it.
  A contract missing anything needed to price a pair honestly (a one-sided or crossed book, no fee, no
  rate, no clock) is left out. Pure.
  """
  spot_rows: Dict[str, Dict[str, Any]] = {}
  for row in spot_tickers or []:
    if isinstance(row, dict) and row.get("symbol"):
      spot_rows[str(row["symbol"]).strip().upper()] = row
  fut_rows: Dict[str, Dict[str, Any]] = {}
  for row in futures_tickers or []:
    if isinstance(row, dict) and row.get("symbol"):
      fut_rows[str(row["symbol"]).strip().upper()] = row
  quoted = set(spot_rows)
  out: Dict[str, Dict[str, Any]] = {}
  for c in contracts or []:
    if not isinstance(c, dict):
      continue
    fsym = str(c.get("symbol") or "").strip().upper()
    if not fsym.endswith("USDTM") or c.get("isInverse") or str(c.get("status") or "").lower() != "open":
      continue
    spot = normalize_symbol(fsym)
    if reachable is not None:
      try:
        if reachable(fsym, quoted) is False:
          continue
      except Exception:
        pass
    s, ft = spot_rows.get(spot), fut_rows.get(fsym)
    if not s or not ft:
      continue
    spot_bid, spot_ask = _f(s.get("buy")), _f(s.get("sell"))
    perp_bid, perp_ask = _f(ft.get("bestBidPrice")), _f(ft.get("bestAskPrice"))
    if not all(v is not None and v > 0 for v in (spot_bid, spot_ask, perp_bid, perp_ask)):
      continue
    if spot_bid > spot_ask or perp_bid > perp_ask:
      continue
    taker = _f(s.get("takerFeeRate"))
    coef = _f(s.get("takerCoefficient"))
    perp_fee = _f(c.get("takerFeeRate"))
    if taker is None or perp_fee is None or taker < 0 or perp_fee < 0:
      continue
    spot_fee = taker * (coef if coef is not None and coef > 0 else 1.0)
    multiplier = _f(c.get("multiplier"))
    lot = _f(c.get("lotSize")) or 1.0
    if multiplier is None or multiplier <= 0 or lot <= 0:
      continue
    gran_ms = _f(c.get("currentFundingRateGranularity")) or _f(c.get("fundingRateGranularity"))
    next_ms = _f(c.get("nextFundingRateDateTime"))
    next_ts = next_ms / 1000.0 if next_ms is not None else None
    if next_ts is None or next_ts < now - _MATCH_SEC:
      countdown = _f(c.get("nextFundingRateTime"))
      next_ts = now + countdown / 1000.0 if countdown is not None and countdown >= 0 else None
    if next_ts is None:
      continue
    out[fsym] = {
      "symbol": fsym,
      "spot": spot,
      "spotBid": spot_bid, "spotAsk": spot_ask,
      "spotBidSize": _f(s.get("bestBidSize")), "spotAskSize": _f(s.get("bestAskSize")),
      "perpBid": perp_bid, "perpAsk": perp_ask,
      "perpBidSize": _f(ft.get("bestBidSize")), "perpAskSize": _f(ft.get("bestAskSize")),
      "spotFee": spot_fee, "perpFee": perp_fee,
      "rateNow": _f(c.get("fundingFeeRate")),
      "rateLast": _f(c.get("lastTimeFundingRate")),
      "nextSettleTs": next_ts,
      "intervalH": gran_ms / 3_600_000.0 if gran_ms else None,
      "multiplier": multiplier, "lotSize": lot,
      "mmr": _f(c.get("maintainMargin")) or 0.0,
    }
  return out


def round_trip_cost(q: Dict[str, Any]) -> float:
  """Estimated round trip of one pair as a fraction of notional: four taker fees plus both full spreads
  (half of each is paid at entry, half at exit). Read live per pair, so it follows the exchange."""
  spot_mid = (q["spotBid"] + q["spotAsk"]) / 2.0
  perp_mid = (q["perpBid"] + q["perpAsk"]) / 2.0
  spread = (q["spotAsk"] - q["spotBid"]) / spot_mid + (q["perpAsk"] - q["perpBid"]) / perp_mid
  return 2.0 * (q["spotFee"] + q["perpFee"]) + spread


def entry_gap(spot_mid: Any, perp_mid: Any) -> Optional[float]:
  """How far the perp's mid is from the spot's, as a fraction of spot (None when either is unusable). Pure."""
  s, p = _f(spot_mid), _f(perp_mid)
  return p / s - 1.0 if s is not None and p is not None and s > 0 else None


def not_a_hedge(row: Dict[str, Any]) -> bool:
  """True when a stored pair OPENED with its legs further apart than ``_MAX_ENTRY_GAP``. Judged on the entry
  only, never on the result: a pair whose legs drift apart later is a real loss and stays scored. Pure."""
  gap = entry_gap(row.get("entrySpotMid"), row.get("entryPerpMid"))
  return gap is not None and abs(gap) > _MAX_ENTRY_GAP


def walk_book(levels: Any, qty: float) -> Optional[float]:
  """Average price of filling ``qty`` against book levels ``[[price, size], ...]`` (best first), or None
  when the levels run out first. Sizes in the book's own unit (base for spot, contracts for the perp). Pure."""
  try:
    need = float(qty)
  except (TypeError, ValueError):
    return None
  if not (need > 0):
    return None
  left, paid = need, 0.0
  for level in levels or []:
    try:
      price, size = _f(level[0]), _f(level[1])
    except (TypeError, IndexError):
      continue
    if price is None or size is None or price <= 0 or size <= 0:
      continue
    take = min(left, size)
    paid += take * price
    left -= take
    if left <= need * 1e-12:
      return paid / need
  return None


# ── one pair ────────────────────────────────────────────────────────────────

def entry_check(q: Dict[str, Any], now: float, *, payments_to_cover: float, notional: float,
                book: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Dict[str, Any]], str]:
  """The entry rule for one contract: (new pair, "open") or (None, why not). Pure.

  Why-nots: ``no_rate``, ``below`` (the settled rate does not cover the round trip in
  ``payments_to_cover`` settlements), ``forming_negative`` (the next payment would go against the short),
  ``price_gap`` (spot and perp are not priced alike, so the pair would not be a hedge),
  ``lot`` (one contract lot is more than this account's notional), ``depth`` (the top of a book is too thin
  and no ``book`` was given, or the books run out), ``depth_cost`` (filling it means walking the books, and
  at those prices the rate no longer covers the round trip). ``book`` is ``{spotAsks, spotBids, perpBids,
  perpAsks}`` (depth-20 levels).
  """
  rate_last, rate_now = q.get("rateLast"), q.get("rateNow")
  if rate_last is None or rate_now is None:
    return None, "no_rate"
  cost = round_trip_cost(q)
  threshold = cost / max(1e-9, float(payments_to_cover))
  if rate_last <= 0 or rate_last < threshold:
    return None, "below"
  if rate_now < 0:
    return None, "forming_negative"
  gap = entry_gap((q["spotBid"] + q["spotAsk"]) / 2.0, (q["perpBid"] + q["perpAsk"]) / 2.0)
  if gap is None or abs(gap) > _MAX_ENTRY_GAP:
    return None, "price_gap"
  unit = q["multiplier"] * q["lotSize"]               # base units per lot
  lots = math.floor(float(notional) / (unit * q["spotAsk"]))
  if lots < 1:
    return None, "lot"
  base_qty = lots * unit
  contracts = lots * q["lotSize"]
  spot_mid = (q["spotBid"] + q["spotAsk"]) / 2.0
  perp_mid = (q["perpBid"] + q["perpAsk"]) / 2.0
  entry_spot, entry_perp, from_book = q["spotAsk"], q["perpBid"], False
  ask_size, bid_size = q.get("spotAskSize"), q.get("perpBidSize")
  if ask_size is None or bid_size is None or ask_size < base_qty or bid_size < contracts:
    if not book:
      return None, "depth"
    vs, vp = walk_book(book.get("spotAsks"), base_qty), walk_book(book.get("perpBids"), contracts)
    if vs is None or vp is None:
      return None, "depth"
    # Walking the books costs that much again on the way out (the exit walks them too), so the bar is
    # re-checked on that round trip, not on the top-of-book one.
    cost = 2.0 * (q["spotFee"] + q["perpFee"]) + 2.0 * (vs - spot_mid) / spot_mid + 2.0 * (perp_mid - vp) / perp_mid
    threshold = cost / max(1e-9, float(payments_to_cover))
    if rate_last < threshold:
      return None, "depth_cost"
    entry_spot, entry_perp, from_book = vs, vp, True
  row = {
    "symbol": q["symbol"], "spot": q["spot"], "openTs": float(now),
    "entrySpot": entry_spot, "entryPerp": entry_perp, "fromBook": from_book,
    "entrySpotMid": spot_mid, "entryPerpMid": perp_mid,
    # sizes stay local (never published): they only prove the pair would have filled
    "lots": lots, "baseQty": base_qty, "contracts": contracts,
    "spotFee": q["spotFee"], "perpFee": q["perpFee"], "mmr": q.get("mmr") or 0.0,
    "entryRate": rate_last, "entryRateNow": rate_now,
    "estCostPct": round(cost * 100.0, 4), "thresholdRate": threshold,
    "coverPayments": round(cost / rate_last, 3),
    "intervalH": q.get("intervalH"), "nextSettleTs": q["nextSettleTs"],
    "due": [], "credited": [], "fundingPct": 0.0, "unmatchedSettlements": 0,
    "peakAdversePct": 0.0, "missingScans": 0,
  }
  _set_marks(row, q, now)
  return row, "open"


def _set_marks(row: Dict[str, Any], q: Dict[str, Any], now: float) -> None:
  row["markTs"] = float(now)
  row["markSpotBid"], row["markPerpAsk"] = q["spotBid"], q["perpAsk"]
  row["markSpotMid"] = (q["spotBid"] + q["spotAsk"]) / 2.0
  row["markPerpMid"] = (q["perpBid"] + q["perpAsk"]) / 2.0
  row["markRateNow"] = q.get("rateNow")
  adverse = (row["markPerpMid"] / row["entryPerpMid"] - 1.0) * 100.0
  row["peakAdversePct"] = round(max(float(row.get("peakAdversePct") or 0.0), adverse), 4)


def mark_pair(row: Dict[str, Any], q: Dict[str, Any], now: float) -> None:
  """Refresh an open pair's marks and its settlement clock. A settlement the previous scan promised that
  has now passed goes on the pair's ``due`` list until the settled history credits it. Pure (mutates row)."""
  prev = _f(row.get("nextSettleTs"))
  nxt = _f(q.get("nextSettleTs"))
  if prev is not None and prev <= now and prev > float(row.get("openTs") or 0.0):
    if nxt is None or nxt > prev + 1.0:
      due = [float(d) for d in row.get("due") or []]
      if all(abs(d - prev) > _MATCH_SEC for d in due) and not _credited_at(row, prev):
        due.append(prev)
      row["due"] = sorted(due)
  if nxt is not None:
    row["nextSettleTs"] = nxt
  if q.get("intervalH"):
    row["intervalH"] = q["intervalH"]
  row["missingScans"] = 0
  _set_marks(row, q, now)


def _credited_at(row: Dict[str, Any], ts: float) -> bool:
  return any(abs(float(c.get("ts") or 0.0) - ts) <= _MATCH_SEC for c in row.get("credited") or [])


def pair_parts(row: Dict[str, Any]) -> Dict[str, float]:
  """What the pair made, as % of its entry spot notional, at its exit quotes (closed) or its latest marks
  (open, i.e. if it were closed now): price legs at the quotes, the same at mids (basis change), the spread
  paid (their difference), four taker fees, funding credited so far, and the net. Pure."""
  es, ep = float(row["entrySpot"]), float(row["entryPerp"])
  closed = row.get("closeTs") is not None
  xs = float(row["exitSpot"] if closed else row["markSpotBid"])
  xp = float(row["exitPerp"] if closed else row["markPerpAsk"])
  xs_mid = float(row["exitSpotMid"] if closed else row["markSpotMid"])
  xp_mid = float(row["exitPerpMid"] if closed else row["markPerpMid"])
  price = (xs - es) / es + (ep - xp) / es
  basis = (xs_mid - float(row["entrySpotMid"])) / es + (float(row["entryPerpMid"]) - xp_mid) / es
  fees = float(row["spotFee"]) * (es + xs) / es + float(row["perpFee"]) * (ep + xp) / es
  funding = float(row.get("fundingPct") or 0.0) / 100.0
  net = price + funding - fees
  return {
    "netPct": round(net * 100.0, 4), "fundingPct": round(funding * 100.0, 4),
    "feesPct": round(fees * 100.0, 4), "spreadPct": round((basis - price) * 100.0, 4),
    "basisPct": round(basis * 100.0, 4), "pricePct": round(price * 100.0, 4),
  }


def close_pair(row: Dict[str, Any], now: float, reason: str, q: Optional[Dict[str, Any]] = None,
               book: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
  """Close a pair at ``q``'s exit quotes (spot bid, perp ask), or at its last marks when ``q`` is None. With
  ``book`` the exit walks it for the pair's own size (selling spot into the bids, buying the perp back from
  the asks), the same way a thin entry did. Returns the closed row with its parts. Pure (mutates and returns
  row)."""
  if q is not None:
    _set_marks(row, q, now)
  row["closeTs"] = float(now)
  row["exitSpot"], row["exitPerp"] = row["markSpotBid"], row["markPerpAsk"]
  row["exitSpotMid"], row["exitPerpMid"] = row["markSpotMid"], row["markPerpMid"]
  if book:
    vs = walk_book(book.get("spotBids"), row.get("baseQty"))
    vp = walk_book(book.get("perpAsks"), row.get("contracts"))
    if vs is not None and vp is not None:
      row["exitSpot"], row["exitPerp"], row["exitFromBook"] = vs, vp, True
  row["reason"] = reason
  # A settlement still expected at or before the close waits for the history; later ones are not ours.
  row["due"] = [d for d in row.get("due") or [] if float(d) <= now]
  row["parts"] = pair_parts(row)
  return row


def credit_settlements(row: Dict[str, Any], history: Iterable[Any]) -> int:
  """Credit settled funding rows (``{fundingRate, timepoint ms}``) that fall inside the pair's holding window
  (after it opened, at or before it closed) and are not credited yet. Each pays ``rate x perp value`` on the
  short, as % of the entry spot notional, at the perp's latest mid. Matching expected settlements leave
  ``due``. Returns how many were credited. Pure (mutates row)."""
  open_ts = float(row.get("openTs") or 0.0)
  end = row.get("closeTs")
  px = _f(row.get("exitPerpMid")) or _f(row.get("markPerpMid")) or float(row["entryPerpMid"])
  es = float(row["entrySpot"])
  credited = list(row.get("credited") or [])
  have = {int(float(c.get("ts") or 0)) for c in credited}
  added = 0
  for h in history or []:
    if not isinstance(h, dict):
      continue
    tp, rate = _f(h.get("timepoint")), _f(h.get("fundingRate"))
    if tp is None or rate is None:
      continue
    ts = tp / 1000.0
    if ts <= open_ts or (end is not None and ts > float(end)):
      continue
    if int(ts) in have:
      continue
    credited.append({"ts": int(ts), "rate": rate, "pct": round(rate * px / es * 100.0, 6)})
    have.add(int(ts))
    added += 1
  credited.sort(key=lambda c: c["ts"])
  row["credited"] = credited
  row["fundingPct"] = round(sum(float(c["pct"]) for c in credited), 6)
  row["due"] = [d for d in row.get("due") or [] if not _credited_at(row, float(d))]
  if row.get("closeTs") is not None:
    row["parts"] = pair_parts(row)
  return added


# ── one scan over the book of virtual pairs ─────────────────────────────────

def new_state(now: float) -> Dict[str, Any]:
  return {"version": 1, "since": float(now), "open": {}, "closed": [], "lastScan": {}}


def apply_scan(state: Dict[str, Any], quotes: Dict[str, Dict[str, Any]], now: float, *,
               payments_to_cover: float, notional: float, max_open: int, decide_window_sec: float,
               book_for: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None) -> Dict[str, Any]:
  """Mark every open pair, close the ones whose next payment would go against the short (at the last scan
  before that settlement) or that lost their quotes, then open new pairs, cheapest to cover first (fewest
  settlements to pay their own round trip), up to ``max_open``. ``book_for(fsym)`` reads a pair's depth-20
  books (None = unavailable): asked for each close and for at most ``_BOOK_WALKS_PER_SCAN`` candidates whose
  top level is too thin. Returns ``{"opened": [rows], "closed": [rows]}``. Pure apart from ``book_for``
  (mutates state)."""
  open_rows: Dict[str, Dict[str, Any]] = state.setdefault("open", {})
  closed_now: List[Dict[str, Any]] = []
  for fsym, row in list(open_rows.items()):
    q = quotes.get(fsym)
    if q is None:
      row["missingScans"] = int(row.get("missingScans") or 0) + 1
      if row["missingScans"] >= _UNPRICED_SCANS:
        closed_now.append(close_pair(open_rows.pop(fsym), now, "unpriced"))
      continue
    mark_pair(row, q, now)
    rate_now = q.get("rateNow")
    settles_in = float(q["nextSettleTs"]) - now
    if rate_now is not None and rate_now < 0 and settles_in <= decide_window_sec:
      book = book_for(fsym) if book_for is not None else None
      closed_now.append(close_pair(open_rows.pop(fsym), now, "funding_turned", book=book))

  skipped = {"lot": 0, "depth": 0, "depth_cost": 0, "cap": 0, "forming_negative": 0, "price_gap": 0}
  walks = 0
  opened: List[Dict[str, Any]] = []
  qualifying = 0
  just_closed = {r["symbol"] for r in closed_now}
  def _cover(q: Dict[str, Any]) -> float:
    rate = q.get("rateLast") or 0.0
    return round_trip_cost(q) / rate if rate > 0 else math.inf

  ranked = sorted(
    (q for fsym, q in quotes.items() if fsym not in open_rows and fsym not in just_closed), key=_cover,
  )
  for q in ranked:
    row, why = entry_check(q, now, payments_to_cover=payments_to_cover, notional=notional)
    if why in ("below", "no_rate"):
      continue
    qualifying += 1
    if why == "depth" and book_for is not None and walks < _BOOK_WALKS_PER_SCAN and len(open_rows) < max_open:
      walks += 1
      book = book_for(q["symbol"])
      if book:
        row, why = entry_check(q, now, payments_to_cover=payments_to_cover, notional=notional, book=book)
    if row is None:
      skipped[why] = skipped.get(why, 0) + 1
      continue
    if len(open_rows) >= max_open:
      skipped["cap"] += 1
      continue
    open_rows[row["symbol"]] = row
    opened.append(row)

  closed = state.setdefault("closed", [])
  closed.extend(closed_now)
  if len(closed) > CLOSED_CAP:
    del closed[: len(closed) - CLOSED_CAP]
  state["lastScan"] = {
    "ts": float(now), "priced": len(quotes), "qualifying": qualifying, "opened": len(opened),
    "closed": len(closed_now), "open": len(open_rows), "skipped": skipped,
    "nearest": nearest_pairs(quotes),
  }
  return {"opened": opened, "closed": closed_now}


def nearest_pairs(quotes: Dict[str, Dict[str, Any]], n: int = NEAREST_ROWS) -> List[Dict[str, Any]]:
  """The pairs whose settled rate comes closest to paying their own round trip: settlements to cover it
  (the entry bar is ``payments_to_cover``), the rate and the cost. On a quiet market this is what the shadow
  is waiting for; the extreme rates usually sit on thin books whose spreads cost many settlements. Pure."""
  rows = []
  for q in quotes.values():
    rate = q.get("rateLast")
    if rate is None or rate <= 0:
      continue
    gap = entry_gap((q["spotBid"] + q["spotAsk"]) / 2.0, (q["perpBid"] + q["perpAsk"]) / 2.0)
    if gap is None or abs(gap) > _MAX_ENTRY_GAP:
      continue                                         # never opened, so not what the shadow is waiting for
    cost = round_trip_cost(q)
    rows.append({
      "symbol": q.get("spot") or q.get("symbol"), "coverPayments": round(cost / rate, 2),
      "ratePct": round(rate * 100.0, 4), "intervalH": q.get("intervalH"), "costPct": round(cost * 100.0, 3),
    })
  rows.sort(key=lambda r: r["coverPayments"])
  return rows[:n]


def rows_needing_history(state: Dict[str, Any], now: float) -> List[Dict[str, Any]]:
  """Open or closed pairs with an expected settlement old enough to be in the settled history."""
  rows = list((state.get("open") or {}).values()) + list(state.get("closed") or [])
  return [r for r in rows if any(float(d) + _PUBLISH_LAG_SEC <= now for d in r.get("due") or [])]


def write_off_stale(state: Dict[str, Any], now: float) -> int:
  """An expected settlement the history still does not list after ``_GIVE_UP_SEC`` (an interval change
  that moved it, or a gap) is written off and counted on the pair, so a closed pair can be scored."""
  n = 0
  rows = list((state.get("open") or {}).values()) + list(state.get("closed") or [])
  for row in rows:
    keep = []
    for d in row.get("due") or []:
      if float(d) + _GIVE_UP_SEC <= now:
        row["unmatchedSettlements"] = int(row.get("unmatchedSettlements") or 0) + 1
        n += 1
      else:
        keep.append(d)
    if len(keep) != len(row.get("due") or []):
      row["due"] = keep
  return n


# ── the report (dashboard, Supervisor, hourly log): ratios and counts only ──

def _public_pair(row: Dict[str, Any], now: float) -> Dict[str, Any]:
  closed = row.get("closeTs") is not None
  end = float(row["closeTs"]) if closed else float(now)
  parts = row.get("parts") if closed else pair_parts(row)
  out = {
    "symbol": row.get("spot") or row.get("symbol"),
    "openTs": int(float(row.get("openTs") or 0)),
    "holdH": round((end - float(row.get("openTs") or end)) / 3600.0, 2),
    "settlements": len(row.get("credited") or []),
    "entryRatePct": _r((_f(row.get("entryRate")) or 0.0) * 100.0, 4),
    "coverPayments": _f(row.get("coverPayments")),
    "intervalH": _f(row.get("intervalH")),
    "peakAdversePct": _f(row.get("peakAdversePct")),
  }
  for key in _PART_KEYS:
    out[key] = _f((parts or {}).get(key))
  if closed:
    out["closeTs"] = int(end)
    out["reason"] = str(row.get("reason") or "")
    out["final"] = not row.get("due")
  else:
    out["rateNowPct"] = _r((_f(row.get("markRateNow")) or 0.0) * 100.0, 4)
    out["nextSettleTs"] = int(float(row.get("nextSettleTs") or 0))
  return out


def report(state: Dict[str, Any], *, mode: str, payments_to_cover: float, live_min_n: int, live_min_t: float,
           now: Optional[float] = None) -> Dict[str, Any]:
  """The shadow record. Closed pairs are scored only once their funding is settled (``final``). Percent of
  each pair's own notional, counts, hours and ratios: never a size, a balance or a $ figure. Pure."""
  now = time.time() if now is None else float(now)
  out: Dict[str, Any] = {"mode": mode}
  if mode == "off":
    return out
  state = state or {}
  # Pairs opened before the price check existed stay in memory for audit, but they were never hedges, so no
  # number below reads them; ``notHedged`` says how many were set aside.
  closed_all = [r for r in state.get("closed") or [] if isinstance(r, dict) and isinstance(r.get("parts"), dict)]
  closed = [r for r in closed_all if not not_a_hedge(r)]
  final = [r for r in closed if not r.get("due")]
  nets = [float(r["parts"]["netPct"]) for r in final]
  mean, t = _mean_t(nets)
  hold_days = [max(0.0, (float(r["closeTs"]) - float(r["openTs"])) / 86400.0) for r in final]
  in_use = sum(hold_days)
  per_day = (sum(nets) / in_use) if in_use > 0 else None

  def _avg(key: str) -> Optional[float]:
    vals = [float(r["parts"].get(key) or 0.0) for r in final]
    return _r(statistics.fmean(vals)) if vals else None

  out["since"] = int(float(state.get("since") or now))
  out["rule"] = {
    "paymentsToCover": float(payments_to_cover),
    "entry": "the settled funding rate covers four taker fees plus both spreads within paymentsToCover "
             "settlements, the forming rate is not negative, and spot and perp are priced alike",
    "exit": "at the last scan before a settlement whose forming rate is negative",
  }
  out["closed"] = {
    "n": len(final), "pending": len(closed) - len(final), "notHedged": len(closed_all) - len(closed),
    "netPct": _r(mean), "t": _r(t, 2),
    "win": _r(sum(1 for v in nets if v > 0) / len(nets), 3) if nets else None,
    "fundingPct": _avg("fundingPct"), "feesPct": _avg("feesPct"), "spreadPct": _avg("spreadPct"),
    "basisPct": _avg("basisPct"),
    "worstPct": _r(min(nets)) if nets else None, "bestPct": _r(max(nets)) if nets else None,
    "medianHoldH": _r(statistics.median(d * 24.0 for d in hold_days), 2) if hold_days else None,
    "perDayInUsePct": _r(per_day),
    "annualizedInUsePct": _r(per_day * 365.0, 2) if per_day is not None else None,
    "reasons": {k: sum(1 for r in final if r.get("reason") == k) for k in sorted({str(r.get("reason")) for r in final})},
  }
  open_rows = [r for r in (state.get("open") or {}).values() if isinstance(r, dict) and not not_a_hedge(r)]
  open_pub = sorted((_public_pair(r, now) for r in open_rows), key=lambda p: p["openTs"])
  unreal = [p["netPct"] for p in open_pub if p.get("netPct") is not None]
  out["open"] = {"n": len(open_pub), "netPct": _r(statistics.fmean(unreal)) if unreal else None, "pairs": open_pub}
  # Would a higher entry bar have done better? Terciles of the closed record by entry rate vs cost.
  bands: List[Dict[str, Any]] = []
  if len(final) >= 9:
    ranked = sorted(final, key=lambda r: float(r.get("coverPayments") or 0.0))
    k = len(ranked) // 3
    for label, chunk in (("highest rate", ranked[:k]), ("middle", ranked[k:2 * k]), ("lowest rate", ranked[2 * k:])):
      vals = [float(r["parts"]["netPct"]) for r in chunk]
      m, tt = _mean_t(vals)
      bands.append({
        "label": label, "n": len(vals), "netPct": _r(m), "t": _r(tt, 2),
        "coverPaymentsMax": _r(max(float(r.get("coverPayments") or 0.0) for r in chunk), 3),
      })
  out["bands"] = bands
  # The hedge leg's survival: the worst perp move seen against a short, and the highest leverage on the
  # short leg that every pair so far would have survived (1 / (move + maintenance margin)).
  everything = final + open_rows
  adverse = [max(0.0, float(r.get("peakAdversePct") or 0.0)) for r in everything]
  levs = [1.0 / (a / 100.0 + float(r.get("mmr") or 0.0)) for a, r in zip(adverse, everything)
          if (a / 100.0 + float(r.get("mmr") or 0.0)) > 0]
  out["survival"] = {
    "maxAdversePerpPct": _r(max(adverse), 3) if adverse else None,
    "maxSafeLeverage": int(math.floor(min(levs))) if levs else None,
    "note": "sampled every scan, so a wick between scans is missed: treat the leverage as an upper bound",
  }
  ready = bool(t is not None and len(final) >= int(live_min_n) and t >= float(live_min_t))
  out["liveReview"] = {
    "ready": ready, "n": len(final), "t": _r(t, 2), "minN": int(live_min_n), "minT": float(live_min_t),
    "note": "shadow only: going live needs its own code and the owner's yes",
  }
  out["recent"] = [_public_pair(r, now) for r in closed[-RECENT_ROWS:]][::-1]
  scan = state.get("lastScan") or {}
  out["lastScan"] = {
    "ts": int(float(scan.get("ts") or 0)) or None,
    "priced": scan.get("priced"), "qualifying": scan.get("qualifying"),
    "opened": scan.get("opened"), "closed": scan.get("closed"),
    "skipped": dict(scan.get("skipped") or {}),
    "nearest": [
      {k: r.get(k) for k in ("symbol", "coverPayments", "ratePct", "intervalH", "costPct")}
      for r in (scan.get("nearest") or []) if isinstance(r, dict)
    ],
  }
  return out


def report_from_store(memory: Any, cfg: Any, now: Optional[float] = None) -> Dict[str, Any]:
  """The report over the stored shadow state (dashboard and Supervisor read this). Never raises."""
  hc = getattr(cfg, "hedged_carry", None)
  mode = str(getattr(hc, "mode", "off") or "off")
  try:
    state = memory.hedged_carry_state() if mode != "off" else {}
    return report(
      state, mode=mode,
      payments_to_cover=float(getattr(hc, "payments_to_cover", 10.0)),
      live_min_n=int(getattr(hc, "live_min_n", 20)),
      live_min_t=float(getattr(hc, "live_min_t", 2.0)),
      now=now,
    )
  except Exception as exc:
    logger.debug("hedged carry report unavailable: %s", exc)
    return {"mode": mode}


def log_line(rep: Dict[str, Any]) -> str:
  """One plain line for the hourly log."""
  c, o, lr = rep.get("closed") or {}, rep.get("open") or {}, rep.get("liveReview") or {}

  def p(v: Any) -> str:
    return "n/a" if v is None else f"{float(v):+.3f}%"

  if c.get("n"):
    scored = (f"closed {c.get('n', 0)} net {p(c.get('netPct'))}/pair t {c.get('t')} "
              f"(funding {p(c.get('fundingPct'))}, fees -{abs(float(c.get('feesPct') or 0.0)):.3f}%, "
              f"spread -{abs(float(c.get('spreadPct') or 0.0)):.3f}%, basis {p(c.get('basisPct'))})")
  else:
    scored = "no closed pairs yet"
  pending = f", {c.get('pending')} waiting for funding" if c.get("pending") else ""
  if c.get("notHedged"):
    pending += f", {c['notHedged']} set aside (legs not priced alike)"
  review = "READY for the owner's review" if lr.get("ready") else f"not ready (needs n>={lr.get('minN')} and t>={lr.get('minT')})"
  near = ((rep.get("lastScan") or {}).get("nearest") or [None])[0]
  bar = (rep.get("rule") or {}).get("paymentsToCover")
  nearest = (f" | nearest: {near['symbol']} pays its round trip in {near['coverPayments']:g} settlements (bar {bar:g})"
             if near and bar is not None else "")
  return f"open {o.get('n', 0)} (unrealized {p(o.get('netPct'))}) | {scored}{pending} | live review: {review}{nearest}"


# ── the loop-owned tracker ──────────────────────────────────────────────────

class HedgedCarryShadow:
  """Runs the shadow from the poll loop's measurement step. ``step(budget)`` is the only entry point.

  Per call: settle funding for pairs whose expected settlement has passed (one history read per pair,
  budgeted and backed off), then, when a scan is due (every ``scan_min``), read the whole universe in three
  public calls, mark / close / open virtual pairs and save the state. Network only through the clients it
  was given (the loop passes short-timeout measurement clients). Never raises.
  """

  def __init__(self, cfg: Any, memory: Any, spot_client: Any, futures_client: Any, *,
               poll_interval_sec: float = 60.0,
               reachable: Optional[Callable[[str, set], Optional[bool]]] = None,
               time_fn: Callable[[], float] = time.time) -> None:
    self.cfg = cfg
    self._memory = memory
    self._spot = spot_client
    self._fut = futures_client
    self._reachable = reachable
    self._time = time_fn
    self._poll = max(1.0, float(poll_interval_sec or 60.0))
    self._state: Optional[Dict[str, Any]] = None
    self._last_scan = 0.0
    self._scan_retry_at = 0.0
    self._scan_failures = 0
    self._hist_retry: Dict[str, Tuple[float, int]] = {}
    self._warned: set = set()
    self._last_log = 0.0
    self._lock = threading.Lock()

  @property
  def enabled(self) -> bool:
    return str(getattr(self.cfg, "mode", "off")) == "shadow" and self._fut is not None and self._spot is not None

  @property
  def scan_sec(self) -> float:
    return max(60.0, float(getattr(self.cfg, "scan_min", 15.0)) * 60.0)

  def startup_line(self) -> str:
    if not self.enabled:
      return f"HEDGED CARRY: {getattr(self.cfg, 'mode', 'off')} (no virtual pairs are tracked)"
    return (f"HEDGED CARRY: shadow, paper only (no orders): scan every {self.scan_sec / 60:.0f}min, enter when the "
            f"settled rate covers the round trip in {float(self.cfg.payments_to_cover):g} settlements, "
            f"up to {int(self.cfg.max_open)} virtual pairs")

  # ── state ──

  def _load(self) -> Dict[str, Any]:
    if self._state is None:
      stored: Dict[str, Any] = {}
      try:
        stored = self._memory.hedged_carry_state() or {}
      except Exception as exc:
        logger.warning("HEDGED CARRY: stored state unreadable (%s), starting a fresh record", exc)
      if not isinstance(stored, dict) or not isinstance(stored.get("open"), dict):
        stored = new_state(self._time())
      stored.setdefault("closed", [])
      stored.setdefault("lastScan", {})
      self._state = stored
      self._last_scan = float((stored.get("lastScan") or {}).get("ts") or 0.0)
    return self._state

  def _save(self) -> None:
    try:
      self._memory.set_hedged_carry_state(self._state)
    except Exception as exc:
      self._warn("save", "HEDGED CARRY: state not saved (%s), it is kept in memory and retried", exc)

  def snapshot(self) -> Dict[str, Any]:
    with self._lock:
      return copy.deepcopy(self._load())

  def _warn(self, key: str, msg: str, *args: Any) -> None:
    if key not in self._warned:
      self._warned.add(key)
      logger.warning(msg, *args)

  # ── the step ──

  def step(self, budget: Any = None) -> Dict[str, Any]:
    if not self.enabled:
      return {}
    try:
      with self._lock:
        return self._step(budget)
    except Exception as exc:  # belt and braces: every part below is already total
      self._warn("step", "HEDGED CARRY: step failed (%s), the shadow record pauses while this repeats", exc)
      return {}

  def _step(self, budget: Any) -> Dict[str, Any]:
    now = float(self._time())
    state = self._load()
    changed = self._settle_funding(state, now, budget) > 0
    result: Dict[str, Any] = {}
    if now - self._last_scan >= self.scan_sec and now >= self._scan_retry_at:
      scanned = self._scan(state, now, budget)
      if scanned is not None:
        result = scanned
        changed = True
    if write_off_stale(state, now):
      changed = True
    if changed:
      self._save()
    self._log_hourly(state, now)
    return result

  def _settle_funding(self, state: Dict[str, Any], now: float, budget: Any) -> int:
    credited = 0
    for row in rows_needing_history(state, now):
      fsym = str(row.get("symbol") or "")
      retry = self._hist_retry.get(fsym)
      if retry is not None and now < retry[0]:
        continue
      if _spent(budget):
        break
      start = max(float(row.get("openTs") or 0.0),
                  max((float(c.get("ts") or 0.0) for c in row.get("credited") or []), default=0.0))
      end = float(row["closeTs"]) if row.get("closeTs") is not None else now
      try:
        history = self._fut.get_funding_rate_history(fsym, start_at=int((start + 1) * 1000), end_at=int(end * 1000))
      except Exception as exc:
        fails = (retry[1] if retry else 0) + 1
        self._hist_retry[fsym] = (now + min(_RETRY_MAX_SEC, _RETRY_SEC * 2 ** (fails - 1)), fails)
        if fails == 1:
          logger.warning("HEDGED CARRY: funding history for %s unavailable (%s), retried with backoff", fsym, exc)
        continue
      self._hist_retry.pop(fsym, None)
      got = credit_settlements(row, history)
      credited += got
      if got:
        logger.info("HEDGED CARRY: %s funding credited x%d, %+.4f%% so far (%s)", row.get("spot"), got,
                    float(row.get("fundingPct") or 0.0), "closed" if row.get("closeTs") else "open")
    return credited

  def _scan(self, state: Dict[str, Any], now: float, budget: Any) -> Optional[Dict[str, Any]]:
    try:
      if _spent(budget):
        return None
      contracts = self._fut.list_active_contracts()
      if _spent(budget):
        return None
      spot = self._spot.get_all_tickers()
      if _spent(budget):
        return None
      fut = self._fut.get_all_tickers()
      if not contracts or not spot or not fut:
        raise ValueError("an empty market list")
    except Exception as exc:
      self._scan_failures += 1
      self._scan_retry_at = now + min(_RETRY_MAX_SEC, _RETRY_SEC * 2 ** (self._scan_failures - 1))
      if self._scan_failures == 1:
        logger.warning("HEDGED CARRY: market scan failed (%s), open pairs keep their last marks; retried with backoff", exc)
      return None
    if self._scan_failures:
      logger.info("HEDGED CARRY: market scan back after %d failure(s)", self._scan_failures)
    self._scan_failures = 0
    self._last_scan = now
    quotes = parse_quotes(contracts, spot, fut, now, reachable=self._reachable)

    def _book(fsym: str) -> Optional[Dict[str, Any]]:
      q = quotes.get(fsym) or {}
      return self._read_book(q.get("spot"), fsym, budget)

    result = apply_scan(
      state, quotes, now,
      payments_to_cover=float(self.cfg.payments_to_cover), notional=float(self.cfg.notional_usdt),
      max_open=int(self.cfg.max_open), decide_window_sec=self.scan_sec + self._poll, book_for=_book,
    )
    for row in result["opened"]:
      logger.info("HEDGED CARRY: OPEN %s (virtual%s) settled rate %+.4f%% per %sh, round trip %.3f%%, covered in %.1f settlements",
                  row.get("spot"), ", filled from the book" if row.get("fromBook") else "",
                  float(row["entryRate"]) * 100.0, _hours(row.get("intervalH")),
                  float(row["estCostPct"]), float(row["coverPayments"]))
    for row in result["closed"]:
      parts = row.get("parts") or {}
      logger.info("HEDGED CARRY: CLOSE %s (virtual, %s) after %.1fh: net %+.3f%% (funding %+.3f%%, fees -%.3f%%, "
                  "spread -%.3f%%, basis %+.3f%%)%s", row.get("spot"), row.get("reason"),
                  (float(row["closeTs"]) - float(row["openTs"])) / 3600.0, float(parts.get("netPct") or 0.0),
                  float(parts.get("fundingPct") or 0.0), abs(float(parts.get("feesPct") or 0.0)),
                  abs(float(parts.get("spreadPct") or 0.0)), float(parts.get("basisPct") or 0.0),
                  ", funding still settling" if row.get("due") else "")
    return result

  def _read_book(self, spot_symbol: Optional[str], fsym: str, budget: Any) -> Optional[Dict[str, Any]]:
    """Both depth-20 books for one pair (two public calls inside the budget), or None. Never raises."""
    if not spot_symbol or _spent(budget):
      return None
    try:
      spot = self._spot.get_orderbook_levels(spot_symbol, 20) or {}
      if _spent(budget):
        return None
      perp = self._fut.get_orderbook(fsym, 20) or {}
    except Exception as exc:
      self._warn("book", "HEDGED CARRY: order book unavailable (%s); thin pairs are skipped and closes use the "
                 "top of book while this repeats", exc)
      return None
    return {"spotAsks": spot.get("asks"), "spotBids": spot.get("bids"),
            "perpBids": perp.get("bids"), "perpAsks": perp.get("asks")}

  def _log_hourly(self, state: Dict[str, Any], now: float) -> None:
    if now - self._last_log < _LOG_SEC:
      return
    self._last_log = now
    try:
      rep = report(state, mode="shadow", payments_to_cover=float(self.cfg.payments_to_cover),
                   live_min_n=int(self.cfg.live_min_n), live_min_t=float(self.cfg.live_min_t), now=now)
      logger.info("HEDGED CARRY (shadow, paper only): %s", log_line(rep))
    except Exception as exc:
      logger.warning("HEDGED CARRY: status line failed (%s)", exc)


def _hours(value: Any) -> str:
  v = _f(value)
  return "?" if v is None else f"{v:g}"
