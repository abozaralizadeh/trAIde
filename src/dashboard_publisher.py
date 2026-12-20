"""Publish a sanitized, public-safe view of the agents' activity to Azure Blob + Table.

This is the PRODUCER half of the public spectator dashboard. A read-only consumer lives in the
SandBox repo and renders whatever this writes. Hard guarantees:

  * Never raises into the trading loop (every public entry point is wrapped in try/except).
  * No-ops cleanly when disabled or unconfigured.
  * Throttles to `publish_interval_sec` even if called every poll.
  * Idempotent: deterministic RowKeys + upsert, so repeated publishes never duplicate.
  * Privacy by whitelist: only safe fields are ever serialized. Account IDs, balances, total
    equity, position $ size (notionalUsd/netSize/cost) and API keys are NEVER published. In the
    default "normalized" disclosure mode, NO dollar figure leaves the process at all — money is
    expressed only as an indexed return curve (starting at `index_base`) and percentages.

Azure is the durable system of record: the local MemoryStore is pruned to ~14 days, but these
rows are written before pruning and never deleted here, so daily/weekly/monthly/all-time history
accumulates indefinitely.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

from .analytics import flow_reading_max_age_sec
from .edge import (
  account_pct,
  annotate_family_stakes,
  probe_taker_fee,
  confidence_edge_stats,
  gate_scoreboard,
  exit_discipline_stats,
  family_scoring_horizons,
  safe_family_horizons,
  safe_family_horizon_weights,
  family_size_factor,
  infer_setup_family,
  measured_slippage_pct,
  signal_edge_stats,
  taker_flow_edge_stats,
)
from .regime import coherent_risk_fraction, macro_event_entry_block, macro_event_window
from .jev import dual_run_report, row_trader
from .judge import judge_report
from .hedged_carry import report_from_store as hedged_carry_report
from .memory import MAX_SIGNAL_PROBES, MemoryStore
from .utils import normalize_symbol as _normalize_symbol

logger = logging.getLogger(__name__)

# A trigger the agent hasn't refreshed within this window is stale intent, not something it's still
# "watching" — dropping it keeps the dashboard's Watching panel from fixating on an old level (a
# single Jul-10 SOL trigger kept showing for a week once retention was extended to 90 days).
_TRIGGER_FRESHNESS_SEC = 12 * 3600
# How many most-recent closed positions to publish with full open→close lifecycle detail. Kept
# generous so the dashboard's "recently closed" history persists for a while rather than vanishing
# after a couple of trades (decisions themselves are retained ~90d, so this is the real limiter).
_CLOSED_DETAIL_LIMIT = 12

# ── Equity-index sanity bounds ────────────────────────────────────────────────────
# The published index is a DAILY CHAIN: indexClose_today = prevDayClose * (1 + intradayReturn), and
# the Azure series is durable and never rewritten. That makes a single bad point permanent — every
# later day multiplies it forward. On 2026-08-31, after a two-week outage, the dashboard was showing
# an indexed return of +72,546,760% (index 72,546,860 against a base of 100 — a 725,468x blow-up).
#
# The way a bad point gets in: `update_limits` anchors each new day's baseline to whatever equity
# reading arrives first, and this account's log is full of KuCoin 504s / "futures event history is
# incomplete". A partial snapshot (spot only, futures timed out) sets a near-zero baseline, and the
# next honest reading then computes an intraday return of tens of thousands of percent.
#
# So: bound the daily STEP (no real trading day moves an account >50%), and bound the CHAIN (an index
# a thousandfold away from its base is corruption, not performance). The step guard stops new
# corruption entering; the chain guard heals a series that is already poisoned.
_MAX_DAILY_INDEX_STEP = 0.5      # |intraday return| beyond this is a data artifact, not a return
_INDEX_SANITY_FACTOR = 1000.0    # prevClose outside base/1000 .. base*1000 is unusable
# A chain longer than this many days between finalized closes is a GAP, not a trading day. The index
# compounds, so a gap booked as one day's return is permanent; days the bot was down earned nothing.
_MAX_CHAIN_GAP_DAYS = 1

try:
  from azure.data.tables import TableServiceClient, UpdateMode
  from azure.storage.blob import BlobServiceClient, ContentSettings
  _AZURE_AVAILABLE = True
except Exception:  # azure SDK not installed
  _AZURE_AVAILABLE = False

# The Azure SDK logs every HTTP request/response (status, headers, body markers) at INFO via its
# http_logging_policy, which floods the trading logs. Force the whole azure.* hierarchy — and the
# HTTP policy specifically — to WARNING so these never appear (real azure errors still surface).
for _azure_logger in (
  "azure",
  "azure.core.pipeline.policies.http_logging_policy",
  "azure.storage",
  "azure.data.tables",
  "azure.identity",
  "azure.core",
):
  logging.getLogger(_azure_logger).setLevel(logging.WARNING)

# Azure Table caps a single string property at 64 KiB / 32 K chars; stay comfortably under.
MAX_TABLE_PROPERTY_CHARS = 30000

PK_EQUITY = "equity"      # durable daily index series  (RowKey = {day:08d})
PK_DECISION = "decision"  # append-only decision feed   (RowKey = {ts:010d}-{symbol})
PK_TRADE = "trade"        # append-only closed outcomes (RowKey = {day:08d}-{ts}-{symbol}-{action})
PK_PLAN = "plan"          # durable research-plan log    (RowKey = {ts:010d}-{title})
PK_META = "meta"          # singleton state             (RowKey = "state")

_BAD_KEY_CHARS = re.compile(r"[\\/#?]")


def _safe_key(value: Any) -> str:
  """Strip characters Azure forbids in PartitionKey/RowKey."""
  return _BAD_KEY_CHARS.sub("_", str(value or ""))


def _f(value: Any) -> Optional[float]:
  try:
    return float(value) if value is not None else None
  except (TypeError, ValueError):
    return None


def _round(value: Any, ndigits: int = 6) -> Optional[float]:
  v = _f(value)
  return round(v, ndigits) if v is not None else None


def _normalize_ts_sec(value: Any) -> Optional[int]:
  """Coerce an epoch that may be in seconds, ms, or ns to whole seconds. None if unparseable."""
  v = _f(value)
  if v is None or v <= 0:
    return None
  while v > 1e12:  # ms (1e12) or ns (1e18) -> seconds
    v /= 1000.0
  return int(v)


def _month_key(day: int) -> str:
  t = time.gmtime(int(day) * 86400)
  return f"{t.tm_year:04d}-{t.tm_mon:02d}"


# Every publish runs on the poll-loop thread, the same thread as ProtectionManager, so its Azure I/O must be
# bounded like any other measurement I/O there. The SDK defaults are not: Tables waits 300 s to connect and
# 300 s per read and retries 10 times (about 1h40m for ONE request), Blob 20 s / 60 s x 4. The loop froze
# for 105 h on Nov 8-13 2026 right before a publish. A missed publish costs nothing (the next one, 5 min
# later, catches up), so fail fast: at most 3 tries of 10 s connect + 30 s read.
AZURE_CLIENT_KW = {"connection_timeout": 10, "read_timeout": 30, "retry_total": 2}


class DashboardPublisher:
  """Reads MemoryStore, sanitizes, and accumulates a public-safe projection to Azure."""

  def __init__(self, cfg) -> None:
    self.cfg = cfg.dashboard
    self._last_publish_ts: float = 0.0
    self._table_client = None
    self._last_hidden_points = -1
    self._last_unrenderable_closes = -1
    self._trade_rows_sent: Dict[str, str] = {}   # trade-table RowKey -> data last written
    self._container_client = None
    self._init_failed = False

  # ----- lifecycle ---------------------------------------------------------

  def disabled_reason(self) -> Optional[str]:
    """Human-readable reason the publisher won't run, or None when it is good to go."""
    c = self.cfg
    if not c.enabled:
      return "DASHBOARD_PUBLISH_ENABLED is not 'true'"
    if not _AZURE_AVAILABLE:
      return ("azure SDK not importable — run `pip install -r requirements.txt` "
              "(needs azure-data-tables + azure-storage-blob) in the deployed venv, then restart")
    if not c.connection_string:
      return "the `connection_string` env var is empty (set it in the deployed .env / service env)"
    if not c.table_name:
      return "TRAIDE_TABLE_NAME is empty"
    if not c.container_name:
      return "TRAIDE_BLOB_NAME is empty"
    return None

  @property
  def enabled(self) -> bool:
    return self.disabled_reason() is None

  def _ensure_clients(self) -> bool:
    """Lazily create the table + container clients (auto-create both). Never raises."""
    if not self.enabled or self._init_failed:
      return False
    if self._table_client is not None and self._container_client is not None:
      return True
    try:
      tsc = TableServiceClient.from_connection_string(conn_str=self.cfg.connection_string, **AZURE_CLIENT_KW)
      try:
        tsc.create_table(table_name=self.cfg.table_name)
      except Exception:
        pass  # already exists
      self._table_client = tsc.get_table_client(self.cfg.table_name)

      bsc = BlobServiceClient.from_connection_string(self.cfg.connection_string, **AZURE_CLIENT_KW)
      cc = bsc.get_container_client(self.cfg.container_name)
      try:
        cc.create_container()  # private by default — read server-side only
      except Exception:
        pass
      self._container_client = cc
      return True
    except Exception as exc:
      logger.debug("Dashboard Azure init failed, disabling publisher for this process: %s", exc)
      self._init_failed = True
      return False

  def publish(self, memory: MemoryStore, snapshot, last_prices: Dict[str, float], cfg) -> None:
    """Top-level entry point called from the trading loop. NEVER raises; silent at INFO level
    (failures log at DEBUG only, so steady-state logs stay clean).

    `snapshot` is the current TradingSnapshot — open positions are taken from it (the exchange's
    live truth) rather than from MemoryStore, which only synthesizes positions from recorded
    trades and would keep showing a position after a TP/SL trigger closes it on the exchange."""
    try:
      if not self.enabled:
        return
      now = time.time()
      if now - self._last_publish_ts < self.cfg.publish_interval_sec:
        return
      if not self._ensure_clients():
        return

      payload = self._build_payload(memory, snapshot, last_prices or {}, cfg)
      self._write_tables(payload)
      series = self._read_equity_series()
      # The equity table is the durable record, but a concurrent publisher (or read-after-write
      # skew) can leave today's row stale relative to the equityToday we just computed in this
      # payload. equityToday is the authoritative latest point, so splice it over today's slot to
      # keep the blob's equityPoints + rollups internally consistent with the headline drawdownPct.
      series = self._merge_today_point(series, payload.get("equityToday"))
      payload["equityPoints"] = series[-90:]
      self._write_blobs(payload, series)
      self._last_publish_ts = now
    except Exception as exc:
      logger.debug("Dashboard publish failed (continuing trading loop): %s", exc)

  # ----- payload build -----------------------------------------------------

  def _build_payload(self, memory: MemoryStore, snapshot, last_prices: Dict[str, float], cfg) -> Dict[str, Any]:
    perf = memory.performance_summary()
    decisions = memory.latest_items("decisions", limit=self.cfg.feed_limit).get("items", [])
    closed = self._closed_trades(memory)
    notes_all = memory.list_all_notes()
    perm = memory.get_permanent_notes()
    triggers = memory.latest_triggers()
    sentiments = memory.latest_items("sentiments", limit=10).get("items", [])
    plans = memory.latest_items("plans", limit=5).get("items", [])
    coins = memory.latest_items("coins", limit=30).get("items", [])
    raw_limits = self._read_limits(memory)
    today = int(time.time() // 86400)

    # Which playbook each row came from — built once and shared by the position panels.
    family_index = self._family_index(memory)
    # Open positions come from the live exchange snapshot (truth), not from MemoryStore.
    pos_list = self._build_positions(snapshot, memory, family_index)
    dd_total = round(_f((raw_limits.get("total") or {}).get("drawdownPct")) or 0.0, 3)

    return {
      "generatedTs": int(time.time()),
      "schema": 1,
      "paperTrading": bool(cfg.trading.paper_trading),
      "disclosure": self.cfg.disclosure,
      "kpis": self._sanitize_perf(perf),
      "strategyEdge": self._build_strategy_edge(memory, cfg),
      "takerFlow": self._build_taker_flow(memory, cfg),
      "macroEvents": self._build_macro_events(memory, cfg),
      "exitDiscipline": self._build_exit_discipline(memory),
      "dualRun": self._build_dual_run(memory, cfg),
      "judge": self._build_judge(memory, cfg),
      "hedgedCarry": self._build_hedged_carry(memory, cfg),
      "drawdownPct": dd_total,
      "openPositions": len(pos_list),
      "positions": pos_list,
      "leverage": self._build_leverage(snapshot, cfg),
      "pendingOrders": self._sanitize_pending_orders(snapshot, family_index, memory),
      "closedPositions": self._closed_position_lifecycles(memory),
      "coins": self._sanitize_coins(coins),
      "feed": [self._sanitize_decision(d) for d in decisions],
      "trades": [self._sanitize_decision(d) for d in closed],
      "equityToday": self._compute_today_equity(memory, raw_limits, today),
      "notes": {
        "permanent": self._sanitize_notes(perm),
        "temporary": self._sanitize_notes(notes_all.get("temporary", [])),
      },
      "research": {
        "plans": self._sanitize_plans(plans),
        "triggers": self._sanitize_triggers(triggers),
        "sentiments": self._sanitize_sentiments(sentiments),
        "handoffs": [
          self._sanitize_decision(d) for d in decisions
          if (d.get("action") or "").startswith("handoff")
        ],
      },
    }

  # ----- sanitizers (whitelist only) --------------------------------------

  def _family_index(self, memory: MemoryStore) -> Dict[str, Any]:
    """Map recorded entries to their setup family, so a POSITION can show which playbook it came from.

    The strategyEdge panel scores families in aggregate, but that only answers "which playbook is
    paying" — not "which trades were those". Tagging the individual rows closes the loop: you can see
    a losing family and immediately identify the trades behind the number, and spot a fade the moment
    one is taken rather than waiting for it to appear in a bucket.

    Two keys, because the panels have different identifiers available: `clientOid` (exact, used by
    resting orders) and the most recent entry per `symbol|side` (open/closed positions, which no
    longer carry the order id). Never raises — the dashboard must not be able to take the bot down.
    """
    by_oid: Dict[str, str] = {}
    by_symbol_side: Dict[str, str] = {}
    try:
      for row in memory.recent_fills(limit=200) + memory.signal_probes(limit=200, trader="all"):
        ctx = row.get("entryContext") if isinstance(row, dict) else None
        if not isinstance(ctx, dict):
          continue
        fam = ctx.get("setupFamily") or infer_setup_family(ctx)
        if not fam:
          continue
        oid = str(row.get("clientOid") or "").strip()
        if oid:
          by_oid[oid] = fam
        sym = _normalize_symbol(str(row.get("symbol") or ""))
        side = str(ctx.get("positionSide") or "").lower()
        if sym and side:
          by_symbol_side[f"{sym}|{side}"] = fam       # later rows win: most recent entry per symbol/side
    except Exception as exc:  # pragma: no cover - defensive
      logger.debug("family index unavailable: %s", exc)
    return {"byOid": by_oid, "bySymbolSide": by_symbol_side}

  @staticmethod
  def _family_for(index: Dict[str, Any], symbol: Any, side: Any = None, client_oid: Any = None) -> Optional[str]:
    """Look up a row's setup family — exact by clientOid where available, else by symbol+side."""
    oid = str(client_oid or "").strip()
    if oid:
      hit = (index or {}).get("byOid", {}).get(oid)
      if hit:
        return hit
    sym = _normalize_symbol(str(symbol or ""))
    s = str(side or "").lower()
    if sym and s:
      return (index or {}).get("bySymbolSide", {}).get(f"{sym}|{s}")
    return None

  def _cost_basis(self, memory: MemoryStore, cfg) -> Dict[str, Any]:
    """The round-trip cost every edge verdict has to clear, plus the measured slippage behind it.

    Shared by the edge panels so two of them can never publish contradicting verdicts computed off
    two different cost assumptions — and so the dashboard's bar is the same one the entry gates use.
    """
    prior = float(getattr(cfg.trading, "estimated_slippage_pct", 0.001) or 0.0)
    slip = measured_slippage_pct(
      memory.recent_fills(limit=100), prior,
      min_samples=int(getattr(cfg.trading, "slippage_autotune_min_samples", 8)),
    )
    # The taker is the recorded futures fee (edge.probe_taker_fee), the same one the Supervisor, the
    # gate scoreboard and the Trading Agent's edge state charge — one basis, no second constant.
    return {"slippage": slip, "cost": 2.0 * (probe_taker_fee(memory) + float(slip.get("value") or 0.0))}

  def _build_strategy_edge(self, memory: MemoryStore, cfg) -> Dict[str, Any]:
    """Does the direction call predict, and which playbook is currently paying?

    This is the honest headline for the whole system: outcomes (win rate, PnL) conflate the direction
    call with fill quality and exit management, so they cannot say *why* the bot is winning or losing.
    ``signalEdge`` measures the signal alone — forward return from the market price at signal time,
    signed by the traded direction — against the round-trip cost it has to clear.

    Everything published here is percentages, counts and verdicts. No balance, equity, position size
    or account identifier is involved, so it is safe under the default `normalized` disclosure policy
    and is published in every mode. Never raises: the dashboard must not be able to take the bot down.
    """
    out: Dict[str, Any] = {"verdict": "insufficient data", "n": 0}
    try:
      basis = self._cost_basis(memory, cfg)
      slip, cost = basis["slippage"], basis["cost"]
      # Same window the entry gates use, so the dashboard verdict cannot disagree with the bot's.
      # Same per-family horizons the entry gate uses, so the published verdict matches the bot's.
      probes = memory.signal_probes(limit=0)
      horizons = safe_family_horizons(memory)
      stats = signal_edge_stats(probes, cost_pct=cost, family_horizons=horizons,
                                family_horizon_weights=safe_family_horizon_weights(memory))
      explore = float(getattr(getattr(cfg, "edge", None), "explore_unproven_family_factor", 0.4) or 0.0)
      # The same standAside / stake marks the agent reads (edge.annotate_family_stakes), so the panel
      # cannot show a family as 'edge' while the order path holds it at zero stake. Stakes are
      # multipliers on the configured risk — unitless, no money figure.
      board = annotate_family_stakes(
        stats, explore_factor=explore,
        stand_aside_enabled=bool(getattr(getattr(cfg, "edge", None), "stand_aside_no_edge_family", True)),
      )
      out = {
        "verdict": stats.get("verdict", "insufficient data"),
        "n": int(stats.get("n") or 0),
        "costPct": _round(cost * 100, 4),
        "bestHorizon": stats.get("best_horizon"),
        "byHorizon": stats.get("by_horizon") or {},
        "byFamily": board.get("by_family") or {},
        # Each playbook split by side, at the family's own horizon. The stake path judges a side on
        # its own row once it has a real sample, so the panel shows which side is actually carrying it.
        "byFamilySide": board.get("by_family_side") or {},
        "slippagePctPerSide": _round(float(slip.get("value") or 0.0) * 100, 4),
        "slippageSource": slip.get("source"),
      }
      # Surface the risk multiplier each family is currently earning, so the dashboard explains WHY
      # capital is where it is rather than just reporting the outcome.
      out["familyRiskFactor"] = {
        fam: _round(family_size_factor(stats, fam), 3)
        for fam in (out["byFamily"] or {})
      }
      # ...and the stake an entry on each side would actually get (0 when stood aside; else the worse
      # of the measured and explore factors) — familyRiskFactor alone reads 1.0 for a stood-aside 'edge'
      # row. Per side, because the order path always judges the order's side: a pooled scalar is a
      # number no entry receives (2026-09-25 review).
      out["familyStake"] = {
        fam: dict(row.get("stakeBySide") or {})
        for fam, row in (out["byFamily"] or {}).items() if isinstance(row, dict)
      }
      # Does each model's stated confidence rank its own calls? Report-only; rank correlations,
      # percentiles of stated confidence and counts — nothing about the account.
      out["confidenceEdge"] = confidence_edge_stats(probes, cost_pct=cost, family_horizons=horizons)
      # What each directional gate BLOCKS vs what it ALLOWS (edge.gate_scoreboard) — report-only, never in
      # the trading prompt. Percent returns, SEs, t, day/row counts and verdicts only: nothing about the
      # account. Its own try, so a store without gate probes costs this panel and nothing else.
      try:
        if callable(getattr(memory, "gate_probes", None)):
          out["gateScoreboard"] = gate_scoreboard(
            memory.gate_probes(), cost_pct=cost, family_horizons=horizons,
            state_days=memory.gate_state_days(), admitted_probes=probes,
          )
      except Exception as exc:
        logger.warning("strategyEdge.gateScoreboard unavailable: %s", exc)
    except Exception as exc:  # pragma: no cover - defensive; publishing must never break the loop
      logger.debug("strategyEdge unavailable: %s", exc)
    return out

  def _build_taker_flow(self, memory: MemoryStore, cfg) -> Dict[str, Any]:
    """Who is hitting the tape right now, and has that ever predicted anything?

    Two halves, because they answer different questions. ``live`` is the current state of the market:
    the share of taker volume lifting the offer per symbol, sampled from KuCoin's public trade tape
    every poll and smoothed across polls (``buyShareEwma``). Until now the bot only ever saw closed
    candles at 15m and above — what price did, never who was pushing it — so this is genuinely new
    information on the panel, and it updates between agent runs.

    ``byHorizon`` is the experiment. It is the forward return of direction calls made WITH the flow
    minus those made AGAINST it, per horizon. The spread form matters: a raw "with-flow calls made
    +0.1%" proves nothing if every call made +0.1%, so subtracting the against-flow group cancels the
    book's own directional bias. ``coverage`` says what fraction of scored calls carried a reading —
    read the verdict against it, since a strong spread over a tenth of the book is a claim about a
    tenth of the book. Verdicts are staged deliberately: ``informative`` means the spread clears its
    own standard error, ``tradable`` means it also clears the round trip. Only the second one would
    be worth acting on, and at ~0.2% round trip it is expected to fail.

    Nothing in the trading path reads any of this — it is published so the experiment can be watched
    while it runs rather than being graded once in private. Shares, counts, ages and percentages
    only; no balance, size or account identifier is involved, so it is safe in every disclosure mode.
    Never raises: the dashboard must not be able to take the bot down.
    """
    out: Dict[str, Any] = {
      "enabled": bool(getattr(cfg.edge, "taker_flow_enabled", False)),
      "verdict": "insufficient data",
      "n": 0,
      "live": {},
    }
    try:
      stats = taker_flow_edge_stats(
        memory.signal_probes(limit=0), cost_pct=self._cost_basis(memory, cfg)["cost"],
      )
      out.update({
        "verdict": stats.get("verdict", "insufficient data"),
        "n": int(stats.get("n") or 0),
        "coverage": stats.get("coverage"),
        "costPct": _round(float(stats.get("cost_pct") or 0.0) * 100, 4),
        "neutralBand": stats.get("neutral_band"),
        "byHorizon": stats.get("by_horizon") or {},
      })
    except Exception as exc:  # pragma: no cover - defensive
      logger.debug("takerFlow stats unavailable: %s", exc)
    try:
      now = int(time.time())
      observations = (memory.get_agent_scheduler() or {}).get("flowObservations") or {}
      # Same shelf life the collector and the entry path use. The panel is labelled "live", and a
      # reading that outlived its usefulness is not a quiet tape — it is no tape at all. Applied
      # here too rather than trusting the collector's prune, because publishing runs on its own
      # schedule and must never be the one surface that still shows a reading from days ago.
      max_age = flow_reading_max_age_sec(getattr(cfg.trading, "poll_interval_sec", 0))
      live: Dict[str, Any] = {}
      for symbol in sorted(observations):
        row = observations[symbol]
        if not isinstance(row, dict) or row.get("buyShare") is None:
          continue
        updated = _f(row.get("updated")) or 0.0
        if updated <= 0 or now - updated > max_age:
          continue
        live[symbol] = {
          "buyShare": _round(_f(row.get("buyShare")), 4),
          "buyShareEwma": _round(_f(row.get("buyShareEwma")), 4),
          "buyTradeShare": _round(_f(row.get("buyTradeShare")), 4),
          "trades": int(_f(row.get("trades")) or 0),
          "spanSec": _round(_f(row.get("spanSec")), 1),
          # A tape reading is only news while it is fresh; without an age a stalled sampler looks
          # exactly like a calm market.
          "ageSec": max(0, now - int(updated)) if updated > 0 else None,
          "samples": int(_f(row.get("samples")) or 0),
        }
      out["live"] = live
    except Exception as exc:  # pragma: no cover - defensive
      logger.debug("takerFlow live readings unavailable: %s", exc)
    return out

  def _build_macro_events(self, memory: MemoryStore, cfg) -> Dict[str, Any]:
    """The scheduled-release calendar and whichever window is live right now.

    Entirely public information — release names and times, plus which window the bot is in. No
    balance, equity, position size or account identifier is involved, so it is safe in every
    disclosure mode. ``calendarAgeHours`` is published deliberately: a stale calendar means no
    blackout is in force, and that is exactly the state a reader needs to be able to see rather than
    infer from an empty list. Never raises — the dashboard must not be able to take the bot down.
    """
    out: Dict[str, Any] = {"enabled": False, "upcoming": [], "activeWindow": None,
                           "entriesBlockedNow": False, "calendarAgeHours": None}
    try:
      before = float(getattr(cfg.regime, "macro_event_before_min", 60.0))
      after = float(getattr(cfg.regime, "macro_event_after_min", 60.0))
      enabled = bool(getattr(cfg.regime, "macro_events_enabled", True))
      events = memory.macro_events()
      now = time.time()
      window = macro_event_window(events, now, before_min=before, after_min=after)
      active = None
      if isinstance(window, dict):
        ev = window.get("event") or {}
        active = {
          "phase": window.get("phase"),
          "name": ev.get("name"),
          "impact": ev.get("impact"),
          "minutesTo": window.get("minutesTo"),
          "minutesSince": window.get("minutesSince"),
        }
      out = {
        "enabled": enabled,
        "windowBeforeMin": _round(before, 0),
        "windowAfterMin": _round(after, 0),
        "calendarAgeHours": memory.macro_calendar_age_hours(),
        "activeWindow": active,
        "entriesBlockedNow": bool(macro_event_entry_block(window, enabled=enabled)),
        "upcoming": [
          {
            "name": str(e.get("name") or "")[:120],
            "ts": int(e.get("ts") or 0),
            "impact": str(e.get("impact") or "high"),
            "inMinutes": int(round((int(e.get("ts") or 0) - now) / 60.0)),
          }
          for e in events if int(e.get("ts") or 0) > now
        ][:8],
      }
    except Exception as exc:  # pragma: no cover - defensive; publishing must never break the loop
      logger.debug("macroEvents unavailable: %s", exc)
    return out

  def _build_exit_discipline(self, memory: MemoryStore) -> Dict[str, Any]:
    """Were the bot's discretionary closes better than the brackets they overrode?

    R-multiples, counts and a verdict only — R is a ratio to the trade's own risk, never a dollar
    amount — so this is safe under the default `normalized` disclosure policy. Never raises.
    """
    out: Dict[str, Any] = {"verdict": "insufficient data", "n": 0}
    try:
      stats = exit_discipline_stats(memory.exit_probes(limit=200))
      out = {
        "verdict": stats.get("verdict", "insufficient data"),
        "n": int(stats.get("n") or 0),
        "takenR": stats.get("takenR"),
        "bracketR": stats.get("bracketR"),
        # Since 2026-09-25 deltaR is taken minus benchmarkR: the live exit stack replayed on 1m futures
        # bars (stackR) — the only comparator in n and the verdict. Bracket-only closes
        # (legacyBracketScored / legacyDeltaR) and given-up replays (stackUnavailable) are shown for
        # audit and excluded from exitDiscipline. R and counts only — no $.
        "benchmarkR": stats.get("benchmarkR"),
        "stackR": stats.get("stackR"),
        "stackScored": stats.get("stackScored"),
        "legacyBracketScored": stats.get("legacyBracketScored"),
        "legacyDeltaR": stats.get("legacyDeltaR"),
        "stackPending": stats.get("stackPending"),
        "stackUnavailable": stats.get("stackUnavailable"),
        "deltaR": stats.get("deltaR"),
        "deltaRPerTrade": stats.get("deltaRPerTrade"),
        "beatBracket": stats.get("beatBracket"),
        "beatBenchmark": stats.get("beatBenchmark"),
        "byFamily": stats.get("byFamily") or {},
        "byCounterAtEntry": stats.get("byCounterAtEntry") or {},
        "byHtfAligned": stats.get("byHtfAligned") or {},
        # Exits made by the code (trailing stop / profit-lock), scored against the same bracket but
        # NOT counted in the model's verdict above — they were not the model's decision.
        "otherExits": stats.get("otherExits") or {},
        # The trail's record split by the entry's own regime — negative in a trend, expected positive
        # in chop. A regime-adaptive trail is only justified once both rows exist.
        "trailByRegime": stats.get("trailByRegime") or {},
        # ...and by the market the entry was taken in (breadth24 terciles, with the BTC daily ADX
        # terciles nested as byBtcDailyAdx — the chop marker; R and counts only).
        "trailByMarketState": stats.get("trailByMarketState") or {},
      }
    except Exception as exc:  # pragma: no cover - defensive
      logger.debug("exitDiscipline unavailable: %s", exc)
    return out

  def _build_dual_run(self, memory: MemoryStore, cfg) -> Dict[str, Any]:
    """The Jev dual run panel (``jev.dual_run_report``): both traders over the same window, on the same cost
    basis as strategyEdge. Percentages, ratios and counts only — no $ in any disclosure mode. Never raises."""
    try:
      cost = self._cost_basis(memory, cfg)["cost"]
    except Exception:
      cost = 0.0
    return dual_run_report(memory, cfg, cost_pct=cost)

  def _build_judge(self, memory: MemoryStore, cfg) -> Dict[str, Any]:
    """The judge panel (``judge.judge_report``): how its blind read ranks the LLM's calls next to the LLM's own
    confidence, and what run triage would save and miss. Shares, t-stats and counts only, never $. Never raises."""
    try:
      cost = self._cost_basis(memory, cfg)["cost"]
    except Exception:
      cost = 0.0
    try:
      return judge_report(memory, cfg, cost_pct=cost)
    except Exception as exc:  # pragma: no cover - defensive
      logger.debug("judge panel unavailable: %s", exc)
      return {"mode": getattr(getattr(cfg, "judge", None), "mode", "off")}

  def _build_hedged_carry(self, memory: MemoryStore, cfg) -> Dict[str, Any]:
    """The hedged-carry shadow panel (``hedged_carry.report``): virtual spot+perp pairs, % of each pair's own
    notional, counts, hours and ratios. Built field by field there, so the stored sizes never leave the bot,
    in any disclosure mode. Never raises."""
    try:
      return hedged_carry_report(memory, cfg)
    except Exception as exc:  # pragma: no cover - defensive
      logger.debug("hedged carry panel unavailable: %s", exc)
      return {"mode": getattr(getattr(cfg, "hedged_carry", None), "mode", "off")}

  def _allow_usd(self) -> bool:
    return self.cfg.disclosure in ("absolute", "both")

  def _sanitize_perf(self, perf: Dict[str, Any]) -> Dict[str, Any]:
    allow = self._allow_usd()

    def block(b: Any) -> Dict[str, Any]:
      if not isinstance(b, dict):
        return {}
      out = {k: b.get(k) for k in ("closedWithPnl", "wins", "losses", "breakeven", "winRate", "totalTrades") if k in b}
      if allow:
        for k in ("totalRealizedPnl", "avgWin", "avgLoss", "bestTrade", "worstTrade"):
          if k in b:
            out[k] = b.get(k)
      return out

    top = block(perf)
    for venue in ("spot", "futures"):
      vb = perf.get(venue) or {}
      top[venue] = {**block(vb), "live": block(vb.get("live", {})), "paper": block(vb.get("paper", {}))}

    # Reconcile the public headline counts with the spot+futures breakdown shown on the page. The
    # raw overall classifies closes by action prefix, so a venue-less advisory close (e.g.
    # "close/stand-aside") lands in the overall but in no venue block — leaving wins/closedWithPnl
    # that don't sum to spot+futures. Recompute the headline from the venues so the dashboard is
    # internally consistent. totalTrades stays the true overall count.
    sw = (top["spot"].get("wins") or 0) + (top["futures"].get("wins") or 0)
    sl = (top["spot"].get("losses") or 0) + (top["futures"].get("losses") or 0)
    sb = (top["spot"].get("breakeven") or 0) + (top["futures"].get("breakeven") or 0)
    top["wins"], top["losses"], top["breakeven"] = sw, sl, sb
    top["closedWithPnl"] = sw + sl + sb
    top["winRate"] = round(sw / (sw + sl), 3) if (sw + sl) else 0.0
    return top

  @staticmethod
  def _return_pct(avg_entry: Any, current_price: Any, net: float) -> Optional[float]:
    ae, cp = _f(avg_entry), _f(current_price)
    if not ae or not cp or not net:
      return None
    sign = 1.0 if net > 0 else -1.0
    return round((cp / ae - 1.0) * sign * 100.0, 4)

  @staticmethod
  def _futures_to_display(fsym: str) -> str:
    """Map a KuCoin futures contract symbol (e.g. XBTUSDTM) to a display symbol (BTC-USDT)."""
    s = (fsym or "").upper()
    if not s:
      return ""
    if s.endswith("M"):
      s = s[:-1]
    if s.endswith("USDT"):
      base, quote = s[:-4], "USDT"
    elif s.endswith("USDC"):
      base, quote = s[:-4], "USDC"
    elif s.endswith("USD"):
      base, quote = s[:-3], "USD"
    else:
      base, quote = s, "USDT"
    if base == "XBT":
      base = "BTC"
    return f"{base}-{quote}" if base else (fsym or "")

  @staticmethod
  def _position_leverage(p: Dict[str, Any]) -> tuple[Optional[float], Optional[str]]:
    """(leverage, 'cross'|'isolated') of one KuCoin futures position. A ratio — never a size.

    KuCoin reports the cross-margin setting in ``leverage`` and an isolated position's own leverage in
    ``realLeverage``; read the one that belongs to the position's margin mode, the other as fallback
    (protection.py reads the same two fields)."""
    mode_raw = str(p.get("marginMode") or "").strip().upper()
    if not mode_raw and p.get("crossMode") is not None:
      mode_raw = "CROSS" if p.get("crossMode") else "ISOLATED"
    mode = mode_raw.lower() if mode_raw in ("CROSS", "ISOLATED") else None
    keys = ("leverage", "realLeverage") if mode == "cross" else ("realLeverage", "leverage")
    for key in keys:
      val = _f(p.get(key))
      if val is not None and val > 0:
        return round(val, 2), mode
    return None, mode

  def _build_leverage(self, snapshot, cfg) -> Dict[str, Any]:
    """Leverage and the risk settings that actually size a trade — ratios and config only, no money.

    The dashboard showed no leverage anywhere (owner request, 2026-09-28). Two different things are
    published because they answer different questions:

    - ``exposureX``: open futures exposure as a multiple of the futures account's value (sum of |mark
      value| / account value). The real economic leverage of the book. A RATIO: neither side of it is
      published, so no balance or position size can be recovered from it. None when either side is
      unknown (a partial number would be worse than none).
    - the per-trade RISK settings. On this bot leverage does not set risk: size = risk budget / stop
      distance, and leverage only decides how much margin is posted for that size. So the number that
      says "how aggressive" is ``riskPerTradePct`` (the EFFECTIVE fraction, coherent with the daily
      drawdown stop — regime.coherent_risk_fraction, the same derivation the order path uses), with its
      configured ceiling and the circuit-breaker values it is derived from.
    Never raises; a broken part publishes as None.
    """
    out: Dict[str, Any] = {"exposureX": None}
    try:
      positions = [p for p in (getattr(snapshot, "futures_positions", None) or []) if isinstance(p, dict)]
      open_positions = [p for p in positions if _f(p.get("currentQty"))]
      account = getattr(snapshot, "futures_account", None) or {}
      value = _f(account.get("accountEquity")) if isinstance(account, dict) else None
      if not open_positions:
        out["exposureX"] = 0.0
      elif value and value > 0:
        marks = [_f(p.get("markValue")) if _f(p.get("markValue")) is not None else _f(p.get("posCost"))
                 for p in open_positions]
        if all(m is not None for m in marks):
          out["exposureX"] = round(sum(abs(m) for m in marks) / value, 2)
    except Exception as exc:
      logger.debug("dashboard leverage exposure unavailable: %s", exc)
    try:
      t, cb = cfg.trading, cfg.circuit_breaker
      risk = coherent_risk_fraction(t.risk_per_trade_pct, cb.max_daily_drawdown_pct, cb.max_consecutive_losses)
      caps = [c for c in (_f(t.max_leverage), _f(t.max_entry_leverage)) if c and c > 0]
      pos_cap = _f(getattr(t, "max_position_equity_pct", None))
      out.update({
        "maxEntryLeverage": round(min(caps), 2) if caps else None,
        "riskPerTradePct": round(float(risk.get("value") or 0.0) * 100.0, 3),
        "riskPerTradeCeilingPct": round(float(t.risk_per_trade_pct or 0.0) * 100.0, 3),
        "riskDerived": risk.get("source") == "derived",
        "dailyDrawdownStopPct": _round(cb.max_daily_drawdown_pct, 3),
        "maxConsecutiveLosses": int(cb.max_consecutive_losses),
        "portfolioHeatCapPct": _round(cb.max_portfolio_heat_pct, 3),
        "positionCapX": round(pos_cap, 2) if pos_cap and pos_cap > 0 else None,
      })
    except Exception as exc:
      logger.debug("dashboard risk settings unavailable: %s", exc)
    return out

  def _build_positions(self, snapshot, memory: MemoryStore, family_index: Optional[Dict[str, Any]] = None) -> list:
    """Open positions from the LIVE exchange snapshot (truth) — not MemoryStore, which only
    synthesizes positions from recorded trades and lingers after a TP/SL trigger closes one.
    Privacy-safe: symbol, side, venue, entry/mark price and return % only — never size,
    quantity, or notional."""
    out: list = []
    if snapshot is None:
      return out

    # --- Futures: signed currentQty straight from the exchange ---
    for p in (getattr(snapshot, "futures_positions", None) or []):
      qty = _f(p.get("currentQty")) or 0.0
      if not qty:
        continue  # closed positions report currentQty == 0
      entry = _f(p.get("avgEntryPrice"))
      mark = _f(p.get("markPrice"))
      disp = self._futures_to_display(p.get("symbol") or "")
      side = "long" if qty > 0 else "short"
      tp, sl = self._bracket_for(getattr(snapshot, "futures_stop_orders", None), disp, side, mark)
      lev, margin_mode = self._position_leverage(p)
      rec: Dict[str, Any] = {
        "symbol": disp,
        "side": side,
        "venue": "futures",
        "leverage": lev,
        "marginMode": margin_mode,
        "avgEntry": _round(entry),
        "currentPrice": _round(mark),
        "returnPct": self._return_pct(entry, mark, qty),
        "tpPrice": _round(tp),
        "slPrice": _round(sl),
        "peakPnlPct": None,
        "troughPnlPct": None,
        "setupFamily": self._family_for(family_index, disp, side),
        "lastTs": int(time.time()),
      }
      trader = self._position_trader(memory, disp, p, side)
      if trader:
        rec["trader"] = trader
      if self._allow_usd():
        upnl = p.get("unrealisedPnl")
        if upnl is None:
          upnl = p.get("unrealizedPnl")
        rec["unrealizedPnl"] = _round(upnl)
      out.append(rec)

    # --- Spot: actual coin balances above a dust threshold, priced via tickers ---
    try:
      spot_mem = memory.positions(venue="spot")
    except Exception:
      spot_mem = {}
    tickers = getattr(snapshot, "tickers", None) or {}
    seen: set = set()
    for acct in (getattr(snapshot, "spot_accounts", None) or []):
      cur = (getattr(acct, "currency", "") or "").upper()
      if not cur or cur in ("USDT", "USDC", "USD", "DAI"):
        continue
      sym = f"{cur}-USDT"
      if sym in seen:
        continue
      try:
        bal = float(getattr(acct, "balance", 0) or 0)
      except (TypeError, ValueError):
        bal = 0.0
      if bal <= 0:
        continue
      tk = tickers.get(sym)
      price = _f(getattr(tk, "price", None)) if tk is not None else None
      if not price or bal * price < 1.0:
        continue  # skip dust (< $1) — value used only to filter, never published
      seen.add(sym)
      entry = _f((spot_mem.get(sym) or {}).get("avgEntry"))
      tp, sl = self._bracket_for(getattr(snapshot, "spot_stop_orders", None), sym, "long", price)
      out.append({
        "symbol": sym,
        "side": "long",
        "venue": "spot",
        "leverage": 1.0,          # spot holdings are unleveraged
        "marginMode": None,
        "avgEntry": _round(entry),
        "currentPrice": _round(price),
        "returnPct": self._return_pct(entry, price, 1.0),
        "tpPrice": _round(tp),
        "slPrice": _round(sl),
        "peakPnlPct": None,
        "troughPnlPct": None,
        "setupFamily": self._family_for(family_index, disp, side),
        "lastTs": int(time.time()),
      })

    return out

  def _sanitize_pending_orders(self, snapshot, family_index: Optional[Dict[str, Any]] = None,
                               memory: Optional[MemoryStore] = None) -> List[Dict[str, Any]]:
    """Resting (unfilled) limit/entry orders waiting to trigger — public-safe: symbol, side, type,
    limit price, venue, entry-vs-reduce, and age only. Never size/quantity (privacy). Entries the bot
    placed are tagged (`traide-entry-`) so the dashboard can show what it's waiting to open."""
    out: List[Dict[str, Any]] = []
    if snapshot is None:
      return out
    groups = (
      ("spot", getattr(snapshot, "spot_pending_orders", None) or []),
      ("futures", getattr(snapshot, "futures_pending_orders", None) or []),
    )
    for venue, orders in groups:
      for o in orders:
        if not isinstance(o, dict):
          continue
        raw_sym = str(o.get("symbol") or "")
        disp = self._futures_to_display(raw_sym) if venue == "futures" else _normalize_symbol(raw_sym)
        if not disp:
          continue
        reduce_only = bool(o.get("reduceOnly")) or bool(o.get("closeOrder"))
        trader = None
        if memory is not None and venue == "futures" and not reduce_only:
          try:
            trader = memory.trader_for_order(o.get("id") or o.get("orderId"), o.get("clientOid"))
          except Exception:
            trader = None
        out.append({
          "symbol": disp,
          "side": (str(o.get("side") or "")).lower(),
          "type": (str(o.get("type") or "limit")).lower(),
          "venue": venue,
          "price": _round(o.get("price")),
          # The leverage the order was submitted at (futures only; KuCoin echoes it on the order).
          "leverage": (round(_f(o.get("leverage")), 2) if venue == "futures" and _f(o.get("leverage")) else None),
          "kind": "reduce" if reduce_only else "entry",
          "botEntry": str(o.get("clientOid") or "").startswith("traide-entry-"),
          "setupFamily": self._family_for(family_index, disp, o.get("side"), o.get("clientOid")),
          "ts": _normalize_ts_sec(o.get("createdAt") or o.get("orderTime") or o.get("ts")),
          **({"trader": trader} if trader and trader != "llm" else {}),
        })
    out.sort(key=lambda r: r.get("ts") or 0, reverse=True)
    return out

  def _bracket_for(self, stop_orders, display_symbol, side, mark):
    """Pick the nearest take-profit and stop-loss trigger prices for one position from its active
    reduce-only stop orders on the exchange. Returns (tp_price, sl_price); either may be None.

    KuCoin futures stops carry a `stop` direction ('up'/'down'); for a long, an up-trigger is the
    take-profit and a down-trigger the stop-loss (reversed for a short). When the direction is
    absent (e.g. spot), fall back to classifying by where the trigger sits relative to mark. Only
    prices are exposed — never size — so this stays within the normalized disclosure policy."""
    m = _f(mark)
    tps: List[float] = []
    sls: List[float] = []
    for s in (stop_orders or []):
      if not isinstance(s, dict):
        continue
      raw = s.get("symbol") or ""
      # Futures stops use a contract symbol (XBTUSDTM -> BTC-USDT); spot stops already use the
      # display form (SOL-USDT). Accept either so both venues match their position.
      if raw != display_symbol and self._futures_to_display(raw) != display_symbol:
        continue
      sp = _f(s.get("stopPrice"))
      if sp is None or sp <= 0:
        continue
      direction = str(s.get("stop") or "").lower()
      if direction in ("up", "down"):
        is_tp = (direction == "up") if side == "long" else (direction == "down")
      elif m:
        above = sp >= m
        is_tp = above if side == "long" else (not above)
      else:
        continue
      (tps if is_tp else sls).append(sp)

    def nearest(vals: List[float]) -> Optional[float]:
      if not vals:
        return None
      return min(vals, key=lambda v: abs(v - m)) if m else vals[0]

    return nearest(tps), nearest(sls)

  def _sanitize_decision(self, d: Dict[str, Any]) -> Dict[str, Any]:
    action = d.get("action") or ""
    out: Dict[str, Any] = {
      "symbol": d.get("symbol"),
      "action": action,
      "confidence": _round(d.get("confidence"), 4),
      "reason": (d.get("reason") or "")[:500],
      "paper": bool(d.get("paper")),
      "ts": d.get("ts"),
      "day": d.get("day"),
    }
    # Attribute each feed item to an agent and flag handoffs so the dashboard can show when the
    # baton passed to the Research Agent instead of rendering only Trading Agent decisions.
    if action.startswith("handoff"):
      out["isHandoff"] = True
      out["agent"] = "research" if "research" in action else "trading"
      out["handoffTo"] = "research" if "research" in action else "trading"
    else:
      out["agent"] = "trading"
    pnl = d.get("pnl")
    if pnl is not None:
      # The WIN/LOSS outcome is safe to reveal (win rate is already public); the $ amount is not.
      out["win"] = bool(_f(pnl) and _f(pnl) > 0)
      if self._allow_usd():
        out["pnl"] = _round(pnl, 4)
    # Closed futures positions report a return-on-equity % in the reason string (e.g.
    # "TP/SL triggered (CLOSE_LONG, ROE -1.81%)"). ROE is a percentage — safe under the normalized
    # policy — and gives the trade-outcome chart a real magnitude instead of the always-0 confidence.
    if d.get("closeType"):
      out["closeType"] = str(d.get("closeType"))
    m = re.search(r"ROE\s*(-?\d+(?:\.\d+)?)\s*%", d.get("reason") or "")
    if m:
      out["roePct"] = round(float(m.group(1)), 4)
    acct = self._account_pct(d)
    if acct is not None:
      out["accountPct"] = acct
    # Entries (futures_*_limit, logged with the applied leverage) and closes (the exchange's record) carry
    # leverage; ROE on a close is price return x leverage, so the outcome chart needs it to be read at all.
    lev = self._close_leverage(d)
    if lev is not None:
      out["leverage"] = lev
    trader = self._row_trader(d)
    if trader:
      out["trader"] = trader
    return out

  @staticmethod
  def _account_pct(d: Dict[str, Any]) -> Optional[float]:
    """A close's effect on the ACCOUNT (% of equity at entry) — ``edge.account_pct``, the one rule. ROE is margin
    return (price move x leverage): +35% ROE was +0.24% of the account on 2026-10-07."""
    return account_pct(d)

  @staticmethod
  def _row_trader(d: Dict[str, Any]) -> Optional[str]:
    """'jev' when a decision / close row came from the dual run's second trader, else None (the LLM —
    rows are only tagged when they are NOT the default, so the pre-dual-run feed renders unchanged)."""
    return row_trader(d)

  @staticmethod
  def _position_trader(memory: Any, disp: str, p: Dict[str, Any], side: str) -> Optional[str]:
    try:
      t = memory.trader_for_position(disp, p.get("openingTimestamp") or p.get("openTime"), side)
    except Exception:
      return None
    return t if t and t != "llm" else None

  @staticmethod
  def _close_leverage(d: Dict[str, Any]) -> Optional[float]:
    """Leverage on a decision row: the row's own ``leverage`` (a close: the exchange's history record,
    captured and backfilled since 2026-09-28; an entry: what the order path applied), else what the order
    path applied at entry (``entryContext.leverage``). None when neither exists. A ratio — never a size."""
    for value in (d.get("leverage"), (d.get("entryContext") or {}).get("leverage") if isinstance(d.get("entryContext"), dict) else None):
      val = _f(value)
      if val is not None and val > 0:
        return round(val, 2)
    return None

  def _sanitize_notes(self, notes: Any) -> List[Dict[str, Any]]:
    return [
      {"content": (n.get("content") or "")[:1000], "author": n.get("author"), "ts": n.get("ts")}
      for n in (notes or []) if isinstance(n, dict)
    ]

  def _sanitize_plans(self, plans: Any) -> List[Dict[str, Any]]:
    return [
      {
        "title": (p.get("title") or "")[:200],
        "summary": (p.get("summary") or "")[:1000],
        "actions": [str(a)[:200] for a in (p.get("actions") or [])][:10],
        "author": p.get("author"),
        "ts": p.get("ts"),
      }
      for p in (plans or []) if isinstance(p, dict)
    ]

  def _sanitize_triggers(self, triggers: Any) -> List[Dict[str, Any]]:
    now = time.time()
    return [
      {
        "symbol": t.get("symbol"),
        "direction": t.get("direction"),
        "rationale": (t.get("rationale") or "")[:500],
        "targetPrice": _round(t.get("targetPrice")),
        "stopPrice": _round(t.get("stopPrice")),
        "ts": t.get("ts"),
      }
      for t in (triggers or []) if isinstance(t, dict)
      # Only surface triggers the agent set/refreshed recently — an old level it moved on from is
      # not something it is still watching.
      and t.get("ts") and (now - float(t.get("ts") or 0)) <= _TRIGGER_FRESHNESS_SEC
    ]

  def _sanitize_coins(self, coins: Any) -> List[Dict[str, Any]]:
    """The curated coin universe (public-safe: symbols + status + rationale, no money).

    Active coins first, then most-recently-touched, so the dashboard can show what the bot is
    currently watching and why. Removed coins are kept (with their reason) for recent context.
    """
    rows = [
      {
        "symbol": c.get("symbol"),
        "status": c.get("status", "active"),
        "reason": (c.get("reason") or "")[:500],
        "ts": c.get("ts"),
      }
      for c in (coins or []) if isinstance(c, dict) and c.get("symbol")
    ]
    rows.sort(key=lambda r: (0 if r["status"] == "active" else 1, -(r["ts"] or 0)))
    return rows

  def _sanitize_sentiments(self, sentiments: Any) -> List[Dict[str, Any]]:
    return [
      {
        "symbol": s.get("symbol"),
        "score": _round(s.get("score"), 4),
        "rationale": (s.get("rationale") or "")[:500],
        "source": (s.get("source") or "")[:120],
        "ts": s.get("ts"),
      }
      for s in (sentiments or []) if isinstance(s, dict)
    ]

  # ----- equity index ------------------------------------------------------

  def _read_limits(self, memory: MemoryStore) -> Dict[str, Any]:
    try:
      with memory._lock:  # same access pattern the circuit breaker in main.py uses
        return dict(memory._read().get("limits", {}) or {})
    except Exception:
      return {}

  def _closed_trades(self, memory: MemoryStore, limit: int = 60) -> List[Dict[str, Any]]:
    """Closed outcomes for the bar chart — counted the same way every other panel counts them.

    This read the raw decisions feed and filtered it itself, so it was the one closed-trade surface
    that never went through the estimate/echo dedupe. On 2026-09-01 that showed: NEAR-USDT was
    reported twice (bracket at +0.00335, the agent's own narration of the same close at +0.00666),
    and the dashboard drew three bars for two trades — one win, two losses — beside a "recently
    closed" panel that correctly showed one win and one loss. Two panels disagreeing about how many
    trades happened destroys trust in both, so both now ask the same question of the same filter.
    """
    items = list(memory.latest_items("decisions", limit=50).get("items", []))
    # ...plus the dedicated realized-close bucket: the 50 newest decisions are mostly declines, so a close
    # older than that was never written again and its table row could never gain a field added later
    # (Oct 7: rows from before `accountPct` existed drew as placeholders). Same row -> same table RowKey,
    # so re-sending it MERGES the new field into the existing row instead of adding a second bar.
    try:
      items += list(memory.realized_closes(limit=limit)) if callable(getattr(memory, "realized_closes", None)) else []
    except Exception:
      pass
    seen, unique = set(), []
    for d in items:
      key = (d.get("ts"), d.get("symbol"), d.get("action"))
      if key not in seen:
        seen.add(key)
        unique.append(d)
    closed = MemoryStore._authoritative_realized_rows(unique)
    closed.sort(key=lambda d: d.get("ts") or 0, reverse=True)   # newest first, as the feed is
    return closed[:limit]

  def _closed_position_lifecycles(self, memory: MemoryStore, limit: int = _CLOSED_DETAIL_LIMIT) -> List[Dict[str, Any]]:
    """The most recent closed positions with open→close timing + entry/exit prices (public-safe).

    Lets the dashboard chart each finished trade against candles and mark where it opened, where it
    closed, and — visible from the candles between those points — whether a better exit was missed.
    Prices are already disclosed by the live position charts; no size/balance/identity is exposed.
    """
    # Read from the dedicated realized-close bucket (retained ~200 deep), NOT the 50-item decisions
    # feed — that feed is dominated by decline/hold snapshots, so closed trades scrolled out of it
    # within hours and the "recently closed" panel went empty. This keeps real history around.
    items = memory.realized_closes(limit=max(limit * 4, 60))
    rows: List[Dict[str, Any]] = []
    unrenderable = 0
    for d in items:
      if d.get("pnl") is None:
        continue
      close_ts = d.get("ts")
      if not close_ts:
        continue
      open_ts = _normalize_ts_sec(d.get("positionOpenTime"))
      close_type = str(d.get("closeType") or "")
      side = "long" if "LONG" in close_type.upper() else ("short" if "SHORT" in close_type.upper() else (d.get("positionSide") or ""))
      m = re.search(r"ROE\s*(-?\d+(?:\.\d+)?)\s*%", d.get("reason") or "")
      # Entry/exit-quality feedback, derived as unitless R-multiples + ATR extension (no dollars ever):
      #   realizedR       — outcome in units of the trade's own initial risk
      #   maeR / mfeR     — how far price went against / for the entry before close (|trough|,peak / risk)
      #   entryExtensionAtr — how stretched the entry was vs the 15m VWAP at fill (chase vs pullback)
      # These let the dashboard show WHY a trade worked or not and whether a better entry was available.
      ctx = d.get("entryContext") if isinstance(d.get("entryContext"), dict) else {}
      planned_risk = _f(ctx.get("plannedMaxLossUsd"))
      trough = _f(d.get("troughPnl"))
      peak = _f(d.get("peakPnl"))
      mae_r = round(max(0.0, -trough) / planned_risk, 2) if (planned_risk and planned_risk > 0 and trough is not None) else None
      mfe_r = round(max(0.0, peak) / planned_risk, 2) if (planned_risk and planned_risk > 0 and peak is not None) else None
      realized_r = _f(d.get("realizedR"))
      entry_ext = _f(ctx.get("entryExtensionAtr"))
      # A closed position needs a SIDE and at least one price to draw as a trade. Rows carrying only a
      # pnl are fragments — a pre-close estimate, a review note, or a partial record — and publishing
      # them renders an empty duplicate card next to the real trade (seen live on 2026-09-01: NEAR
      # appeared twice, once complete and once with no side, no prices and no family). The MemoryStore
      # dedup catches the upstream variants it knows by shape, but this bug class has now appeared under
      # four different action names, so the presentation layer refuses un-renderable rows outright
      # rather than waiting to learn the fifth.
      if not side or (_round(d.get("entryPrice")) is None and _round(d.get("exitPrice")) is None):
        unrenderable += 1
        continue
      rows.append({
        "symbol": d.get("symbol"),
        "side": side,
        "openTs": open_ts,
        "closeTs": int(close_ts),
        "entryPrice": _round(d.get("entryPrice")),
        "exitPrice": _round(d.get("exitPrice")),
        "win": bool(_f(d.get("pnl")) and _f(d.get("pnl")) > 0),
        "roePct": round(float(m.group(1)), 4) if m else None,
        "accountPct": self._account_pct(d),
        "closeType": close_type or None,
        "realizedR": round(realized_r, 2) if realized_r is not None else None,
        "maeR": mae_r,
        "mfeR": mfe_r,
        "entryExtensionAtr": round(entry_ext, 2) if entry_ext is not None else None,
        # The closed position's leverage — a ratio, not a size (_close_leverage).
        "leverage": self._close_leverage(d),
        "betterEntryAvailable": (mae_r is not None and mae_r >= 0.5),
        # Which playbook this trade belonged to, so a losing family in strategyEdge can be traced to
        # the individual trades behind the number.
        "setupFamily": ctx.get("setupFamily") or (infer_setup_family(ctx) if ctx else None),
        **({"trader": self._row_trader(d)} if self._row_trader(d) else {}),
      })
    rows.sort(key=lambda r: r["closeTs"], reverse=True)
    if unrenderable and unrenderable != self._last_unrenderable_closes:
      # Once per change, not once per publish. These are legacy rows recorded before positionSide and
      # entryPrice were captured; they are permanent (realized closes are never clock-pruned), so an
      # unchanged count is steady state rather than news. A rising count IS news and still logs.
      self._last_unrenderable_closes = unrenderable
      logger.warning(
        "CLOSED POSITIONS: dropped %d row(s) with no side or price — these render as empty duplicate "
        "cards beside the real trade. Check MemoryStore for a close recorded twice.", unrenderable,
      )
    return rows[:limit]

  def _prev_day_close(self, today: int) -> float:
    """The indexClose of the most recent finalized day before `today` (durable, from Azure)."""
    return self._prev_day_point(today)[0]

  def _prev_day_point(self, today: int) -> tuple[float, Optional[int]]:
    """As `_prev_day_close`, but also the DAY it came from, so the caller can see a chain gap.

    The index compounds each day onto the previous close, which is only meaningful when that close is
    actually yesterday's. Callers need the age to tell "yesterday" from "sixteen days ago".
    """
    try:
      rk = f"{int(today):08d}"
      rows = self._table_client.query_entities(
        query_filter=f"PartitionKey eq '{PK_EQUITY}' and RowKey lt '{rk}'",
        results_per_page=1000,
      )
      base = float(self.cfg.index_base)
      lo, hi = base / _INDEX_SANITY_FACTOR, base * _INDEX_SANITY_FACTOR
      # Collect every stored close, then pick the most recent SANE one. Taking the latest row
      # unconditionally and re-anchoring to base when it turned out to be corrupt is what destroyed
      # the live curve: days 20693-20695 held ~7.27e7, so the next publish reset the index to 100 and
      # threw away the real -15.8% the account had actually accumulated by day 20680. Corruption
      # should be SKIPPED, not made the reason to forget the history behind it — the last good close
      # is right there, and resuming from it keeps the curve continuous and honest.
      candidates: list[tuple[int, float]] = []
      for r in rows:
        try:
          d = int(r["RowKey"])
          c = _f(r.get("indexClose"))
        except Exception:
          continue
        if c is None:
          continue
        candidates.append((d, c))
      candidates.sort(key=lambda p: p[0], reverse=True)
      best_day: Optional[int] = None
      best_close: Optional[float] = None
      skipped = 0
      for d, c in candidates:
        if lo <= c <= hi:
          best_day, best_close = d, c
          break
        skipped += 1
      if skipped:
        logger.warning(
          "EQUITY INDEX: skipped %d corrupt close(s) newer than day %s (outside %.4g..%.4g) and "
          "resumed from the last sane close %.6g — the durable rows remain, but the chain is no "
          "longer re-anchored to base and the history behind them is preserved.",
          skipped, best_day, lo, hi, best_close if best_close is not None else base,
        )
      if best_close is None:
        return base, None
      return best_close, best_day
    except Exception:
      return float(self.cfg.index_base), None

  def _compute_today_equity(self, memory: MemoryStore, raw_limits: Dict[str, Any], today: int) -> Dict[str, Any]:
    """Build today's index point from intraday return ONLY (no absolute $ ever published).

    baseline_today == equity at the close of yesterday, so the index compounds:
      indexClose_today = prevDayClose * (1 + intradayReturn)
    Absolute USDT is read here purely to form the ratio, then divided out.
    """
    total = raw_limits.get("total") or {}
    baseline = _f(total.get("baselineUsdt"))
    current = _f(total.get("currentUsdt"))
    dd = _f(total.get("drawdownPct")) or 0.0
    prev_close, prev_day = self._prev_day_point(today)

    intraday_return = 0.0
    if baseline and baseline > 0 and current and current > 0:
      intraday_return = (current - baseline) / baseline

    # Chain-gap guard. `indexClose_today = prevDayClose * (1 + intradayReturn)` is only meaningful
    # when prevDayClose really is YESTERDAY's. After an outage the bot restarts against a baseline
    # from whenever it stopped, so the whole gap — including any deposit or unattended position — is
    # booked as a single day's return, and because the index compounds, that error is permanent.
    # Measured live: the bot was down 2026-08-15 -> 08-31 and the index stepped 84.17 -> 100.55,
    # a fabricated +19.5% that passed the 50% step guard and inflated every later point. Today's
    # curve reads ~flat since June when the account is actually down ~16.5%.
    # Days the system was not trading produced no trading performance, so hold the index flat across
    # the gap rather than attributing the gap to a day.
    if prev_day is not None and (int(today) - int(prev_day)) > _MAX_CHAIN_GAP_DAYS and intraday_return:
      logger.warning(
        "EQUITY INDEX: %d-day gap in the chain (last close day %s, today %s) — the daily baseline is "
        "stale, so the %.2f%% move it implies is not one day's return. Holding the index flat across "
        "the gap; performance resumes from the next daily close.",
        int(today) - int(prev_day), prev_day, today, intraday_return * 100,
      )
      intraday_return = 0.0

    # Step guard: stop new corruption entering the durable chain. No real trading day moves an account
    # by more than tens of percent; a five-figure "return" means the day's baseline was anchored to a
    # partial balance snapshot (this account's log is full of KuCoin 504s and incomplete futures
    # history). Carry the previous close rather than writing a point that can never be undone.
    if abs(intraday_return) > _MAX_DAILY_INDEX_STEP:
      logger.warning(
        "EQUITY INDEX: implausible intraday return %.2f%% (baseline %.4g -> current %.4g) — treating "
        "as a bad equity snapshot and holding the index flat for day %s.",
        intraday_return * 100, baseline, current, today,
      )
      intraday_return = 0.0

    index_close = prev_close * (1.0 + intraday_return)
    out: Dict[str, Any] = {"day": today, "indexClose": round(index_close, 6), "drawdownPct": round(dd, 3)}
    if self._allow_usd():
      out["dayRealizedPnl"] = round(self._today_realized_pnl(memory, today), 4)
    return out

  def _today_realized_pnl(self, memory: MemoryStore, today: int) -> float:
    total = 0.0
    for d in memory.latest_items("decisions", limit=50).get("items", []):
      if (d.get("day") or 0) != today:
        continue
      pnl = d.get("pnl")
      if pnl is not None and MemoryStore._is_realized_close(d.get("action") or ""):
        total += _f(pnl) or 0.0
    return total

  def _read_equity_series(self) -> List[Dict[str, Any]]:
    try:
      rows = self._table_client.query_entities(
        query_filter=f"PartitionKey eq '{PK_EQUITY}'",
        results_per_page=1000,
      )
      series: List[Dict[str, Any]] = []
      base = float(self.cfg.index_base)
      _lo, _hi = base / _INDEX_SANITY_FACTOR, base * _INDEX_SANITY_FACTOR
      dropped = 0
      for r in rows:
        try:
          day = int(r["RowKey"])
        except Exception:
          continue
        close = _f(r.get("indexClose"))
        # Drop points the chain guard would reject. The corrupt rows written before that guard existed
        # are still in the durable table (Azure history is never rewritten here), so without this the
        # curve keeps rendering the 725,468x spike even though today's value is healthy again.
        if close is not None and not (_lo <= close <= _hi):
          dropped += 1
          continue
        point = {"day": day, "indexClose": close, "drawdownPct": _f(r.get("drawdownPct"))}
        if "dayRealizedPnl" in r:
          point["dayRealizedPnl"] = _f(r.get("dayRealizedPnl"))
        series.append(point)
      series.sort(key=lambda p: p["day"])
      if dropped and dropped != self._last_hidden_points:
        # Once per change, not once per publish: these rows are permanent (Azure history is never
        # rewritten here), so an unchanged count is steady state, not news.
        self._last_hidden_points = dropped
        logger.warning(
          "EQUITY INDEX: hid %d corrupt point(s) outside %.4g..%.4g from the published curve — "
          "the underlying rows remain in the durable table.", dropped, _lo, _hi,
        )
      return series
    except Exception:
      return []

  @staticmethod
  def _merge_today_point(series: List[Dict[str, Any]], today_point: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return `series` (ascending by day) with today's slot replaced by the authoritative
    `today_point`. The durable table can lag the freshly-computed equityToday under concurrent
    publishes; this guarantees equityPoints[-1] == equityToday so the blob never contradicts the
    headline drawdown. No-op when today_point is missing or has no indexClose."""
    if not today_point or today_point.get("indexClose") is None or today_point.get("day") is None:
      return series
    day = int(today_point["day"])
    point: Dict[str, Any] = {
      "day": day,
      "indexClose": _f(today_point.get("indexClose")),
      "drawdownPct": _f(today_point.get("drawdownPct")) or 0.0,
    }
    if "dayRealizedPnl" in today_point:
      point["dayRealizedPnl"] = _f(today_point.get("dayRealizedPnl"))
    merged = [p for p in series if p.get("day") != day]
    merged.append(point)
    merged.sort(key=lambda p: p["day"])
    return merged

  # ----- writers -----------------------------------------------------------

  def _write_tables(self, payload: Dict[str, Any]) -> None:
    tc = self._table_client

    et = payload.get("equityToday") or {}
    if et.get("indexClose") is not None:
      entity = {
        "PartitionKey": PK_EQUITY,
        "RowKey": f"{int(et['day']):08d}",
        "indexClose": float(et["indexClose"]),
        "drawdownPct": float(et.get("drawdownPct") or 0.0),
      }
      if "dayRealizedPnl" in et:
        entity["dayRealizedPnl"] = float(et["dayRealizedPnl"])
      tc.upsert_entity(entity=entity, mode=UpdateMode.MERGE)

    for d in payload.get("feed", []):
      ts, sym = d.get("ts"), d.get("symbol")
      if ts is None or not sym:
        continue
      rk = f"{int(ts):010d}-{_safe_key(sym)}"
      tc.upsert_entity(
        entity={"PartitionKey": PK_DECISION, "RowKey": rk, "ts": int(ts),
                "data": json.dumps(d)[:MAX_TABLE_PROPERTY_CHARS]},
        mode=UpdateMode.MERGE,
      )

    for d in payload.get("trades", []):
      ts, sym = d.get("ts"), d.get("symbol")
      if ts is None or not sym:
        continue
      day = int(d.get("day") or (int(ts) // 86400))
      rk = f"{day:08d}-{int(ts)}-{_safe_key(sym)}-{_safe_key(d.get('action'))}"
      data = json.dumps(d)[:MAX_TABLE_PROPERTY_CHARS]
      # The trade list now reaches ~60 closes deep; resend a row only when it is new or changed, so a publish
      # costs one write per NEW close (the first publish after a deploy backfills the rest once).
      if self._trade_rows_sent.get(rk) == data:
        continue
      tc.upsert_entity(
        entity={"PartitionKey": PK_TRADE, "RowKey": rk, "ts": int(ts), "data": data},
        mode=UpdateMode.MERGE,
      )
      self._trade_rows_sent[rk] = data
    if len(self._trade_rows_sent) > 500:
      self._trade_rows_sent = dict(list(self._trade_rows_sent.items())[-300:])

    # Research plans: the local store hard-caps at MAX_PLANS (3), so without durable accumulation
    # the dashboard could only ever show the last three. Write each published plan to its own
    # partition (idempotent by ts+title) before the cap evicts it — the same way equity/trades
    # survive the local prune — so the dashboard can show several days of research history.
    for p in (payload.get("research") or {}).get("plans", []):
      ts = p.get("ts")
      if ts is None:
        continue
      day = int(int(ts) // 86400)
      rk = f"{int(ts):010d}-{_safe_key((p.get('title') or '')[:24])}"
      tc.upsert_entity(
        entity={"PartitionKey": PK_PLAN, "RowKey": rk, "ts": int(ts), "day": day,
                "data": json.dumps(p)[:MAX_TABLE_PROPERTY_CHARS]},
        mode=UpdateMode.MERGE,
      )

    tc.upsert_entity(
      entity={
        "PartitionKey": PK_META,
        "RowKey": "state",
        "generatedTs": payload["generatedTs"],
        "schema": 1,
        "disclosure": payload["disclosure"],
        "indexAnchor": float(self.cfg.index_base),
      },
      mode=UpdateMode.REPLACE,
    )

  def _write_blobs(self, payload: Dict[str, Any], series: List[Dict[str, Any]]) -> None:
    cc = self._container_client
    cs = ContentSettings(content_type="application/json")
    cc.get_blob_client("live.json").upload_blob(
      json.dumps(payload).encode("utf-8"), overwrite=True, content_settings=cs
    )
    for name, obj in self._build_rollups(series, payload).items():
      cc.get_blob_client(f"rollups/{name}.json").upload_blob(
        json.dumps(obj).encode("utf-8"), overwrite=True, content_settings=cs
      )

  @staticmethod
  def _bucket_last(series: List[Dict[str, Any]], key) -> List[Dict[str, Any]]:
    """Keep the last (highest-day) point per bucket. `series` must be ascending by day."""
    buckets: Dict[Any, Dict[str, Any]] = {}
    for p in series:
      buckets[key(p)] = p
    return sorted(buckets.values(), key=lambda p: p["day"])

  def _build_rollups(self, series: List[Dict[str, Any]], payload: Dict[str, Any]) -> Dict[str, Any]:
    kpis = payload.get("kpis", {})
    gen = payload["generatedTs"]
    return {
      "daily": {"points": series[-60:], "kpis": kpis, "generatedTs": gen},
      "weekly": {"points": self._bucket_last(series, lambda p: p["day"] // 7), "kpis": kpis, "generatedTs": gen},
      "monthly": {"points": self._bucket_last(series, lambda p: _month_key(p["day"])), "kpis": kpis, "generatedTs": gen},
      "alltime": {"points": series, "kpis": kpis, "generatedTs": gen},
    }
