from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import httpx
import requests
from datetime import datetime, timezone
import contextlib

logger = logging.getLogger(__name__)

# Standing-verdict warnings (EXIT DISCIPLINE, SIGNAL EDGE) used to log on EVERY run: Nov 25 - Dec 10 2026 that was
# 3,350 near-identical lines, about 4% of the size-capped log the operator copies. The verdict is still in agent
# state every run; the log line says it at most once an hour per kind.
_STANDING_WARN_SEC = 3600.0
_standing_warn_last: Dict[str, float] = {}


def _standing_warning(kind: str, msg: str, *args: Any, now: Optional[float] = None) -> bool:
  """Log a standing-verdict WARNING at most once per ``_STANDING_WARN_SEC`` for ``kind``. True when it logged."""
  t = time.time() if now is None else float(now)
  if t - _standing_warn_last.get(kind, float("-inf")) < _STANDING_WARN_SEC:
    return False
  _standing_warn_last[kind] = t
  logger.warning(msg, *args)
  return True

from agents import (
  Agent,
  InputGuardrail,
  GuardrailFunctionOutput,
  Runner,
  OpenAIChatCompletionsModel,
  OpenAIResponsesModel,
  add_trace_processor,
  set_default_openai_client,
  set_tracing_export_api_key,
  gen_trace_id,
  gen_span_id)
from agents.items import HandoffOutputItem, ToolCallItem, ToolCallOutputItem
from .llm_runtime import STATELESS_RUN_CONFIG
from agents.tool import WebSearchTool, function_tool
from agents.tracing.processors import BatchTraceProcessor, ConsoleSpanExporter
from agents.tracing.setup import get_trace_provider
from openai import AsyncAzureOpenAI

_TRACING_INITIALIZED = False

from .analytics import (
  INTERVAL_SECONDS,
  candles_to_dataframe,
  compute_indicators,
  qualified_perp_row,
  summarize_interval,
  summarize_multi_timeframe,
)
from .buildinfo import build_stamp as _build_stamp_for
from .config import AppConfig
from .kucoin import (
  KucoinAccount,
  KucoinClient,
  KucoinFuturesClient,
  KucoinFuturesOrderRequest,
  KucoinOrderRequest,
  KucoinTicker,
)
from .edge import (
  adaptive_stop_atr_mult,
  annotate_family_stakes,
  confidence_edge_for_prompt,
  confidence_edge_stats,
  signal_edge_stats,
  exit_discipline_stats,
  family_scoring_horizons,
  safe_family_horizons,
  safe_family_horizon_weights,
  expectancy_size_factor,
  edge_stats,
  entry_quality_stats,
  execution_map,
  loss_streak_size_factor,
  measured_slippage_pct,
  symbol_bench_until,
  taker_flow_edge_stats,
)
from .memory import MAX_CLOSED_TRADES, MAX_SIGNAL_PROBES, MemoryStore
from .position_context import entry_thesis
from .protection import should_block_chase
from .regime import (
  allow_reversal_long,
  allow_trend_aligned_short,
  block_alt_long_in_btc_downtrend,
  concentration_scale,
  conviction_size_factor,
  effective_min_confidence,
  macro_event_entry_block,
  macro_event_window,
  regime_size_factor,
  resolve_gate_deadlock,
  reward_risk_ratio,
)
from .utils import SPOT_DUST_VALUE_USD, normalize_symbol as _normalize_symbol


class _RedactingConsoleExporter(ConsoleSpanExporter):
  """Redact bulky outputs (candles/orderbooks) before console export."""

  def export(self, spans):
    for s in spans:
      sd = getattr(s, "span_data", None)
      if getattr(sd, "type", "") == "function" and getattr(sd, "name", "") in (
        "fetch_recent_candles",
        "fetch_orderbook",
      ):
        if hasattr(sd, "output"):
          sd.output = "(redacted: large payload)"
    return super().export(spans)


def setup_tracing(cfg: AppConfig):
  """Register tracing processors once at startup."""
  try:
    if not cfg.tracing_enabled:
      return
    if cfg.console_tracing:
      add_trace_processor(BatchTraceProcessor(exporter=_RedactingConsoleExporter()))
    if cfg.openai_trace_api_key:
      set_tracing_export_api_key(cfg.openai_trace_api_key)
      logger.info("OpenAI tracing enabled with provided OPENAI_TRACE_API_KEY.")
  except Exception as exc:
    logger.warning("Tracing setup failed: %s", exc)

def setup_lstracing(cfg: AppConfig):
  """Register tracing processors once at startup."""
  ls_client = None
  try:
    if cfg.langsmith.enabled and cfg.langsmith.tracing:
      from langsmith import Client as LangsmithClient
      from langsmith.integrations.openai_agents_sdk import OpenAIAgentsTracingProcessor

      # Head-sample runs so we stay under the LangSmith monthly unique-trace cap (the processor
      # was previously 429-ing on every run). 0.0–1.0; the client applies sampling to all exports.
      sample_rate = min(1.0, max(0.0, float(getattr(cfg.langsmith, "sample_rate", 1.0))))
      ls_client = LangsmithClient(
        api_key=cfg.langsmith.api_key,
        api_url=cfg.langsmith.api_url or None,
        tracing_sampling_rate=sample_rate,
      )
      logger.info("LangSmith tracing sample rate set to %.2f", sample_rate)
      processor = OpenAIAgentsTracingProcessor(
        client=ls_client,
        project_name=cfg.langsmith.project or None,
        tags=["trAIde", "openai-agents"],
        name="trAIde-agent",
      )
      add_trace_processor(processor)
      logger.info("LangSmith tracing enabled via OpenAIAgentsTracingProcessor (per-run, OpenAI traces retained)")
  except Exception as exc:
    logger.warning("Tracing setup failed: %s", exc)
  return ls_client

@dataclass
class TradingSnapshot:
  coins: List[str]
  tickers: Dict[str, KucoinTicker]
  balances: List[KucoinAccount]
  paper_trading: bool
  max_position_usd: float
  min_confidence: float
  max_leverage: float
  futures_enabled: bool
  drawdown_pct: float = 0.0
  drawdown_pct_spot: float = 0.0
  drawdown_pct_futures: float = 0.0
  total_usdt: float = 0.0
  futures_positions: list[dict[str, Any]] = field(default_factory=list)
  spot_accounts: List[KucoinAccount] = field(default_factory=list)
  futures_account: Dict[str, Any] | None = None
  all_accounts: List[KucoinAccount] = field(default_factory=list)
  spot_stop_orders: List[Dict[str, Any]] = field(default_factory=list)
  futures_stop_orders: List[Dict[str, Any]] = field(default_factory=list)
  spot_pending_orders: List[Dict[str, Any]] = field(default_factory=list)
  futures_pending_orders: List[Dict[str, Any]] = field(default_factory=list)
  financial_accounts: List[KucoinAccount] = field(default_factory=list)
  fees: Dict[str, Any] = field(default_factory=dict)
  trading_restricted: bool = False
  restriction_reason: str = ""


# Azure returns this 404 when the requested model has no matching deployment on the backend that
# served the request. Behind a load balancer that is a PER-BACKEND condition, not a permanent one.
_DEPLOYMENT_MISS = "could not find an existing deployment"
_DEPLOYMENT_MISS_RETRIES = 3


class _RetryDeploymentMissTransport(httpx.AsyncBaseTransport):
  """Retry a 404 that means "this backend lacks the deployment", so one bad backend is not fatal.

  The OpenAI SDK retries 408/409/429/5xx and connection errors; a 404 is a client error and is
  treated as permanent, which is right for a single endpoint and wrong for a pool. The live endpoint
  is an APIM load balancer (`.../abopenailb`) fanning out over several Azure OpenAI backends. On
  2026-09-14 one backend lost the `gpt-5.6-luna` deployment and the tape shows the consequence
  exactly: calls alternated 200 / 404 (10 vs 8), and because a single 404 aborts the whole agent run,
  EVERY run from 15:10 onward died. The bot went fully dark for an hour on a fault that only affected
  roughly half of one pool.

  Retrying re-dispatches through the balancer and usually lands on a healthy backend. Bounded and
  narrow: only this 404, only a few attempts, and it still surfaces the error if every attempt misses
  (a deployment genuinely absent everywhere is a config error and must stay loud).
  """

  def __init__(
    self,
    inner: httpx.AsyncBaseTransport | None = None,
    attempts: int = _DEPLOYMENT_MISS_RETRIES,
    *,
    factory: Callable[[], httpx.AsyncBaseTransport] = httpx.AsyncHTTPTransport,
  ):
    # `inner` pins one transport (tests). Production leaves it None and gets one pool PER EVENT
    # LOOP: the client is built once in main, but every agent run is its own `asyncio.run` in a
    # worker thread. A single shared pool keeps run #1's keep-alive sockets, and on run #2 httpcore
    # tries to close the expired one on the loop that created it — which asyncio.run already
    # closed — so the call raises "RuntimeError: Event loop is closed". On 2026-09-22 that killed
    # every run after the first one following the deploy (41 in a row, the bot went dark ~28h).
    self._fixed = inner
    self._factory = factory
    self._per_loop: dict[asyncio.AbstractEventLoop, httpx.AsyncBaseTransport] = {}
    self._lock = threading.Lock()
    self._attempts = max(1, int(attempts))

  def _inner(self) -> httpx.AsyncBaseTransport:
    if self._fixed is not None:
      return self._fixed
    loop = asyncio.get_running_loop()
    with self._lock:
      # Drop pools whose loop is gone. Their sockets cannot be closed from here (that is the bug),
      # and holding them would keep every dead loop alive for the life of the process.
      for dead in [lp for lp in self._per_loop if lp.is_closed()]:
        del self._per_loop[dead]
      transport = self._per_loop.get(loop)
      if transport is None:
        transport = self._per_loop[loop] = self._factory()
      return transport

  async def aclose(self) -> None:
    if self._fixed is not None:
      await self._fixed.aclose()
      return
    loop = asyncio.get_running_loop()
    with self._lock:
      transport = self._per_loop.pop(loop, None)
    if transport is not None:
      await transport.aclose()

  async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
    last: httpx.Response | None = None
    inner = self._inner()
    for attempt in range(self._attempts):
      response = await inner.handle_async_request(request)
      if response.status_code != 404:
        return response
      body = await response.aread()
      await response.aclose()
      if _DEPLOYMENT_MISS not in body.decode("utf-8", "ignore").lower():
        # A real 404 (bad path, unknown route) — hand it back untouched.
        return httpx.Response(response.status_code, headers=response.headers, content=body,
                              request=request, extensions=response.extensions)
      last = httpx.Response(response.status_code, headers=response.headers, content=body,
                            request=request, extensions=response.extensions)
      if attempt + 1 < self._attempts:
        logger.warning(
          "AZURE DEPLOYMENT MISS: a backend behind %s has no deployment matching the requested "
          "model (attempt %d/%d) — retrying through the load balancer. If this persists, one "
          "backend in the pool is missing the deployment.",
          request.url.host, attempt + 1, self._attempts,
        )
        await asyncio.sleep(0.4 * (attempt + 1))
    logger.error(
      "AZURE DEPLOYMENT MISS: every one of %d attempts hit a backend without the requested "
      "deployment. This is a configuration problem, not a transient one — check that the deployment "
      "name exists on EVERY backend in the pool.", self._attempts,
    )
    return last  # type: ignore[return-value]


def _build_openai_client(cfg: AppConfig) -> AsyncAzureOpenAI:
  # Prefer APIM when subscription key is provided; else use direct Azure OpenAI.
  http_client = httpx.AsyncClient(transport=_RetryDeploymentMissTransport())
  if cfg.apim.subscription_key:
    return AsyncAzureOpenAI(
      api_key=cfg.apim.subscription_key,
      api_version=cfg.apim.api_version,
      azure_endpoint=cfg.apim.endpoint,
      azure_deployment=cfg.apim.deployment,
      http_client=http_client,
    )
  return AsyncAzureOpenAI(
    api_key=cfg.azure.api_key,
    api_version=cfg.azure.api_version,
    azure_endpoint=cfg.azure.endpoint,
    azure_deployment=cfg.azure.deployment,
    http_client=http_client,
  )

def _to_float(val: Any, default: float = 0.0) -> float:
  try:
    return float(val)
  except (TypeError, ValueError):
    return default


def _truncate_to_increment(value: float, increment: str) -> str:
  """Truncate *value* down to the nearest allowed increment (e.g. '0.01' → 2 decimals).

  KuCoin rejects orders whose size doesn't match the symbol's baseIncrement.
  We always truncate (floor) rather than round to avoid exceeding the available balance.
  """
  inc = float(increment)
  if inc <= 0:
    return f"{value:.8f}"
  # Number of decimal places implied by the increment string (e.g. '0.001' → 3).
  if "." in increment:
    decimals = len(increment.rstrip("0").split(".")[-1])
  else:
    decimals = 0
  truncated = math.floor(value / inc) * inc
  return f"{truncated:.{decimals}f}"


def _aggregate_account_totals(accounts: List[KucoinAccount]) -> Dict[str, Dict[str, float]]:
  totals: Dict[str, Dict[str, float]] = {}
  for acct in accounts:
    cur = acct.currency
    bucket = totals.setdefault(cur, {"available": 0.0, "holds": 0.0, "balance": 0.0})
    bucket["available"] += _to_float(acct.available)
    bucket["holds"] += _to_float(acct.holds)
    bucket["balance"] += _to_float(acct.balance)
  return totals


def _has_meaningful_balance(balance: Dict[str, float], threshold: float = 1e-12) -> bool:
  return (
    abs(balance.get("balance", 0.0)) > threshold
    or abs(balance.get("available", 0.0)) > threshold
    or abs(balance.get("holds", 0.0)) > threshold
  )


def _compact_balance_entry(currency: str, balance: Dict[str, float], venue_amount: float | None = None) -> Dict[str, Any]:
  entry: Dict[str, Any] = {
    "currency": currency,
    "total": balance.get("balance", 0.0),
  }
  if abs(balance.get("available", 0.0)) > 0:
    entry["free"] = balance.get("available", 0.0)
  if abs(balance.get("holds", 0.0)) > 0:
    entry["locked"] = balance.get("holds", 0.0)
  if venue_amount is not None and abs(venue_amount) > 0:
    entry["amount"] = venue_amount
  return entry


def _compact_venue_balances(totals: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
  entries: List[Dict[str, Any]] = []
  for currency in sorted(totals):
    balance = totals[currency]
    if not _has_meaningful_balance(balance):
      continue
    entries.append(_compact_balance_entry(currency, balance))
  return entries


def _build_compact_account_state(
  *,
  spot_totals: Dict[str, Dict[str, float]],
  funding_totals: Dict[str, Dict[str, float]],
  financial_totals: Dict[str, Dict[str, float]],
  futures_overview: Dict[str, Any] | None,
  futures_enabled: bool,
  futures_error: str | None = None,
) -> Dict[str, Any]:
  portfolio_index: Dict[str, Dict[str, Any]] = {}

  def merge_venue(venue: str, totals: Dict[str, Dict[str, float]]) -> None:
    for currency, balance in totals.items():
      if not _has_meaningful_balance(balance):
        continue
      entry = portfolio_index.setdefault(
        currency,
        {
          "currency": currency,
          "total": 0.0,
          "free": 0.0,
          "locked": 0.0,
          "venues": {},
        },
      )
      entry["total"] += balance.get("balance", 0.0)
      entry["free"] += balance.get("available", 0.0)
      entry["locked"] += balance.get("holds", 0.0)
      venue_amount = balance.get("balance", 0.0)
      if abs(venue_amount) > 0:
        entry["venues"][venue] = venue_amount

  merge_venue("spot", spot_totals)
  merge_venue("funding", funding_totals)
  merge_venue("financial", financial_totals)

  portfolio = []
  for currency in sorted(portfolio_index):
    entry = portfolio_index[currency]
    compact: Dict[str, Any] = {
      "currency": currency,
      "total": entry["total"],
      "venues": entry["venues"],
    }
    if abs(entry["free"]) > 0:
      compact["free"] = entry["free"]
    if abs(entry["locked"]) > 0:
      compact["locked"] = entry["locked"]
    portfolio.append(compact)

  futures_summary = {"enabled": futures_enabled}
  futures_free = 0.0
  if futures_overview:
    futures_currency = str(futures_overview.get("currency", "USDT")).upper()
    futures_free = _to_float(futures_overview.get("availableBalance"))
    futures_equity = _to_float(futures_overview.get("accountEquity") or futures_overview.get("marginBalance"))
    futures_pnl = _to_float(futures_overview.get("unrealisedPnl") or futures_overview.get("unrealisedPNL"))
    futures_summary = {
      "enabled": True,
      "currency": futures_currency,
      "available": futures_free,
      "equity": futures_equity,
      "unrealizedPnl": futures_pnl,
    }
    if abs(_to_float(futures_overview.get("positionMargin"))) > 0:
      futures_summary["positionMargin"] = _to_float(futures_overview.get("positionMargin"))
    if abs(_to_float(futures_overview.get("orderMargin"))) > 0:
      futures_summary["orderMargin"] = _to_float(futures_overview.get("orderMargin"))
    if abs(_to_float(futures_overview.get("riskRatio"))) > 0:
      futures_summary["riskRatio"] = _to_float(futures_overview.get("riskRatio"))
  if futures_error:
    futures_summary["error"] = futures_error

  total_free_usdt = (
    spot_totals.get("USDT", {}).get("available", 0.0)
    + funding_totals.get("USDT", {}).get("available", 0.0)
    + financial_totals.get("USDT", {}).get("available", 0.0)
    + futures_free
  )

  result: Dict[str, Any] = {
    "summary": {
      "futuresEnabled": futures_enabled,
      "assetCount": len(portfolio),
      "freeUsdt": {
        "spot": spot_totals.get("USDT", {}).get("available", 0.0),
        "funding": funding_totals.get("USDT", {}).get("available", 0.0),
        "financial": financial_totals.get("USDT", {}).get("available", 0.0),
        "futures": futures_free,
        "total": total_free_usdt,
      },
    },
    "portfolio": portfolio,
    "venues": {
      "spot": _compact_venue_balances(spot_totals),
      "funding": _compact_venue_balances(funding_totals),
      "financial": _compact_venue_balances(financial_totals),
      "futures": futures_summary,
    },
    "transferability": {
      "canUseFinancialFunds": True,
      "supportedDirections": [
        "financial_to_spot",
        "financial_to_futures",
        "spot_to_futures",
        "futures_to_spot",
      ],
    },
  }
  return result


def reconcile_spot_positions(
  positions: Dict[str, Dict[str, Any]],
  spot_totals: Dict[str, Any] | None,
  symbols: Any,
  current_prices: Dict[str, Any],
  *,
  dust_value_usd: float = SPOT_DUST_VALUE_USD,
) -> Dict[str, Dict[str, Any]]:
  """The spot positions the model sees: tracked positions reconciled with live balances, plus live
  holdings of watched coins missing from the trade log — minus DUST.

  Reconciling with live balances avoids phantom exposure when trades happen outside the agent. Dust is
  dropped because it is not manageable exposure: 2026-09-25/26, a 0.0007 KCS spot remainder (~$0.005,
  left by the KCS carry trade) appeared here as a position with unknown avgEntry, the prompt's
  "unknown avgEntry → set protection" rule made the model try TP/SL on it (KuCoin rejected both legs),
  and it re-audited that phantom in run after run. A balance whose price is unknown is kept (it cannot
  be judged). Never raises on odd inputs.
  """
  balances = {
    str(cur).upper(): _to_float((totals or {}).get("available"))
    for cur, totals in (spot_totals or {}).items()
  }
  zero_tol = 1e-9

  def _held(sym: str) -> float:
    return balances.get(_base_currency(sym), 0.0)

  def _is_dust(sym: str, qty: float) -> bool:
    px = _to_float(current_prices.get(sym))
    return px > 0 and qty * px < float(dust_value_usd)

  out: Dict[str, Dict[str, Any]] = {}
  for sym, pos in (positions or {}).items():
    actual_qty = _held(sym)
    if actual_qty <= zero_tol or _is_dust(sym, actual_qty):
      # Drop positions when the wallet no longer holds the asset (or holds only dust).
      continue
    adj = dict(pos)
    net = _to_float(pos.get("netSize"))
    if abs(actual_qty - net) > zero_tol:
      avg_entry = adj.get("avgEntry")
      adj["netSize"] = actual_qty
      if avg_entry is not None:
        adj["cost"] = _to_float(avg_entry) * actual_qty
        cur_price = current_prices.get(sym) or 0.0
        adj["unrealizedPnl"] = (cur_price - _to_float(avg_entry)) * actual_qty if cur_price else None
      else:
        adj["cost"] = None
        adj["unrealizedPnl"] = None
    out[sym] = adj
  # Add any live holdings that are missing from the recorded trade log.
  for sym in symbols or []:
    if sym in out:
      continue
    actual_qty = _held(sym)
    if actual_qty <= zero_tol or _is_dust(sym, actual_qty):
      continue
    out[sym] = {
      "netSize": actual_qty,
      "cost": None,
      "avgEntry": None,
      "realizedPnl": None,
      "unrealizedPnl": None,
      "lastTs": None,
      "currentPrice": current_prices.get(sym) or None,
    }
  return out


def _base_currency(symbol: str) -> str:
  """Return the base currency for a trading symbol (e.g., BTC-USDT -> BTC)."""
  if not symbol or "-" not in symbol:
    return symbol or ""
  return symbol.split("-")[0].upper()


_CITATION_PUA_RE = re.compile("[\ue000-\uf8ff]")  # private-use chars wrapping citation markers
_CITATION_TOKEN_RE = re.compile(
  r"\bcite(?:turn\d+\w*)+\b"                          # 'citeturn0search0' fused tokens
  r"|\bturn\d+(?:search|news|view|fetch|image)\d+\b"  # bare 'turn0search0' fragments
)


def _strip_citation_tokens(text: str) -> str:
  """Remove model citation artifacts ('citeturn0search0'-style tokens + their invisible wrappers).

  The web-search tool wraps citation markers in Unicode private-use characters; logged or sent to
  Telegram they render as literal 'citeturn0search0' noise. Two passes: dropping the invisible
  wrappers first makes the token contiguous so the second pass can remove it whole.
  """
  if not text:
    return text
  return _CITATION_TOKEN_RE.sub("", _CITATION_PUA_RE.sub("", text)).strip()


NOT_TRADEABLE_HERE = "no spot route — this bot cannot add/trade it"


def _screen_contracts(
  contracts: list,
  *,
  min_turnover: float,
  min_age_days: float,
  now: float,
  sort_by: str = "momentum",
  side: str = "both",
  top_n: int = 15,
  max_abs_change_pct: float | None = None,
  tradeable: Callable[[str], bool | None] | None = None,
) -> Dict[str, Any]:
  """Rank the full active-perp universe into a shortlist of tradable opportunities. Pure/testable.

  Filters to USDT perps that clear the liquidity floor (24h turnover) and the listing-age bar (same
  bar the entry guard enforces — no fresh micro-caps), then ranks by ``sort_by`` and optionally keeps
  only one side. This is the market EYES the research scout was missing: it can only look at coins it
  already names, so it never discovered the mover in a 500-coin field.

  ``tradeable(futures_symbol)`` is the EXECUTION layer's reachability (``_bot_can_trade`` over the live
  spot symbol list, shared with add_coin so the two can never disagree). A row it answers False for is
  dropped BEFORE the top-n cut and named in ``excluded`` instead of taking a slot: on 2026-09-24 about
  16% of qualified perps had no spot pair (FHE, TAKE, 1000BONK, stock perps), they took 4 of 13
  short-side slots in one snapshot, and 43 tool calls in 52h failed only because of it. None (the spot
  list is unavailable) keeps the row — fail OPEN, so a lookup outage can never blind the screener — and
  ``tradeableCheck`` says which happened. This removes nothing the bot could trade: add_coin and the
  order tools already refuse these symbols; it just stops the model spending turns finding that out.
  """
  qualified: list[Dict[str, Any]] = []
  scanned = 0
  for c in contracts or []:
    if not isinstance(c, dict):
      continue
    sym = str(c.get("symbol") or "").strip().upper()
    if not sym.endswith("USDTM"):
      continue
    scanned += 1
    base = qualified_perp_row(c, min_turnover=min_turnover, min_age_days=min_age_days, now=now)
    if base is None:
      continue
    chg_pct = base["chgPct"]
    age_days = base["ageDays"]
    # Extreme 24h movers are usually already extended and frequently fail the downstream ATR gate.
    # Excluding them here stops the research loop from repeatedly selecting an untradeable top mover
    # (LAB monopolised dozens of July 13 cycles this way) and rotates to the next liquid candidate.
    if max_abs_change_pct and chg_pct is not None and abs(chg_pct) > max_abs_change_pct:
      continue
    qualified.append({
      "symbol": _normalize_symbol(sym),
      "futuresSymbol": sym,
      "chgPct24h": round(chg_pct, 2) if chg_pct is not None else None,
      "turnover24hUsd": round(base["turnover"]),
      "funding": _to_float(c.get("fundingFeeRate")),
      "markPrice": _to_float(c.get("markPrice")) or _to_float(c.get("lastTradePrice")),
      "ageDays": round(age_days, 1) if age_days is not None else None,
      # The exchange's own class for the contract (CRYPTO / STOCK / METAL / COMMODITY). A stock perp
      # trades on its underlying's session and gaps across the close — a risk the survival code does
      # not model, which is one reason perp-only names stay unreachable here.
      "assetClass": base["assetClass"],
    })

  s = (side or "both").lower()
  if s == "long":
    qualified = [r for r in qualified if (r["chgPct24h"] or 0) > 0]
  elif s == "short":
    qualified = [r for r in qualified if (r["chgPct24h"] or 0) < 0]

  sb = (sort_by or "momentum").lower()
  if sb == "gainers":
    qualified.sort(key=lambda r: r["chgPct24h"] or 0, reverse=True)
  elif sb == "losers":
    qualified.sort(key=lambda r: r["chgPct24h"] or 0)
  elif sb == "volume":
    qualified.sort(key=lambda r: r["turnover24hUsd"] or 0, reverse=True)
  else:  # momentum = biggest absolute move, liquidity as tiebreak
    qualified.sort(key=lambda r: (abs(r["chgPct24h"] or 0), r["turnover24hUsd"] or 0), reverse=True)

  n = max(1, min(int(top_n or 15), 40))
  results: list[Dict[str, Any]] = []
  excluded: Dict[str, str] = {}
  checked: set[bool | None] = set()
  for row in qualified:
    if len(results) >= n:
      break
    verdict = None
    if tradeable is not None:
      try:
        verdict = tradeable(row["futuresSymbol"])
      except Exception:
        verdict = None                   # fail open, row by row
      checked.add(verdict if verdict in (True, False) else None)
    if verdict is False:
      excluded[row["symbol"]] = NOT_TRADEABLE_HERE
      continue
    results.append(row)
  out: Dict[str, Any] = {"scanned": scanned, "qualified": len(qualified), "results": results}
  if tradeable is not None:
    out["tradeableCheck"] = "unavailable" if None in checked else "applied"
    out["excluded"] = excluded
  return out


def _bot_can_trade(symbol: str, spot_symbols: set[str] | None) -> bool | None:
  """Can THIS bot's execution layer add and trade ``symbol`` ('X-USDT' or a perp 'XUSDTM')? Pure.

  Execution here is spot-anchored: add_coin validates on the spot ticker, the universe, snapshot prices
  and every order tool map 'BASE-USDT' -> 'BASEUSDTM'. So a contract is reachable exactly when its
  normalized spot pair is live and trading (``enableTrading``) AND that pair maps back to the same
  contract. Exact names, never a loose base match: 1000BONKUSDTM normalizes to 1000BONK-USDT, which is
  not listed (the spot pair is BONK-USDT — matching those would mix prices 1000x); and the round trip
  rejects a name like 'BTCUSDTM' whose pair BTC-USDT the execution layer would trade as XBTUSDTM. Tied to
  the live exchange list, not a coin list, so it follows listings and delistings by itself.
  ``spot_symbols`` None = unknown -> None (callers fail open).
  """
  if spot_symbols is None:
    return None
  raw = str(symbol or "").strip().upper()
  spot = _normalize_symbol(raw)
  fsym = _to_futures_symbol(spot)
  if not fsym:
    return False
  if raw.endswith("USDTM") and fsym != raw.replace("-", ""):
    return False
  return spot in spot_symbols


def _summarize_tool_output(output: Any) -> str | None:
  """One decision-feed line for a Trading Agent tool result (log, Telegram, Supervisor's read_logs).

  Failures are checked FIRST. Until 2026-09-25 any output carrying an orderId printed as 'live order',
  so a lease-guard refusal ({rejected, orderId}) or a failed cancel ({error, orderId}) read as a live
  order: 10 cancel outcomes in two days were mislabelled that way (6 lease rejections, 2+ exchange
  errors) and only 2 cancels printed correctly. No tool returns an orderId together with error/rejected
  for an order that actually went live, so the reorder cannot hide a real one. A cancel whose exchange
  response is empty is NOT called a failure — KuCoin can return null data on a successful cancel — it
  is labelled neutrally.
  """
  if not isinstance(output, dict):
    return None
  sym = output.get("symbol") or output.get("requested") or output.get("futuresSymbol")
  if output.get("skipped"):
    return f"decline: {output.get('reason','unspecified')} (conf={output.get('confidence')})"
  if output.get("rejected"):
    return f"rejected: {output.get('reason','unspecified')}" + (f" [{sym}]" if sym else "")
  if output.get("error"):
    return f"error: {output.get('error')}" + (f" [{sym}]" if sym else "")
  if "cancelled" in output:
    cancelled = output.get("cancelled")
    ref = output.get("orderId") or (cancelled.get("orderId") if isinstance(cancelled, dict) else None) or sym or "unknown"
    if cancelled:
      return f"cancelled order: {ref}"
    return f"cancel sent: {ref} (exchange returned no confirmation)"
  if output.get("paper") and output.get("orderRequest"):
    req = output.get("orderRequest", {})
    rationale = output.get("rationale") or output.get("decisionLog", {}).get("reason")
    suffix = f" rationale={rationale}" if rationale else ""
    return f"paper order: {req.get('side')} {req.get('symbol')} funds={req.get('funds') or req.get('size')} (pnl=n/a){suffix}"
  if output.get("orderId") or output.get("orderRequest"):
    # A live futures limit entry returns the exchange's ack ({orderId, clientOid}) plus our own keys, with
    # the side and symbol only inside tradeRecord / futuresSymbol — every live entry in the Sep 27-28 log
    # printed as "live order: None None", which is also what Telegram and the Supervisor's read_logs saw.
    req = output.get("orderRequest") if isinstance(output.get("orderRequest"), dict) else {}
    rec = output.get("tradeRecord") if isinstance(output.get("tradeRecord"), dict) else {}
    side = output.get("side") or req.get("side") or rec.get("side")
    osym = output.get("symbol") or req.get("symbol") or rec.get("symbol") or output.get("futuresSymbol")
    rationale = output.get("rationale") or output.get("decisionLog", {}).get("reason")
    suffix = f" rationale={rationale}" if rationale else ""
    lev = output.get("appliedLeverage")
    lev_txt = f" {float(lev):g}x" if isinstance(lev, (int, float)) and lev > 0 else ""
    return f"live order: {side} {osym}{lev_txt} (orderId={output.get('orderId')}) (pnl=n/a){suffix}"
  if output.get("transfer"):
    t = output.get("transfer", {})
    return f"transfer: {output.get('amount')} {output.get('currency')} {output.get('direction')} (id={t.get('orderId') or t.get('applyId')})"
  return None


MARKET_STATE_PROMPT_KEYS = (
  "breadth24", "universe", "basketMedian24h", "btc24h", "btc72h", "btcDailyAdx", "btcDailyBias",
)


def _market_state_for_prompt(state: Any, now: float) -> Dict[str, Any] | None:
  """The current market state for the model: raw numbers and a legend, nothing else. Pure.

  Deliberately NO per-state record here (no "your R when breadth was high") and no sizing factor. The
  finding that proposed one (MKT-1, 2026-09-24) rested on the Sep 17-22 rally: 74 of the 99
  high-breadth closes were that one week, and outside it high-breadth longs lost like low-breadth ones.
  A per-bucket line would have trained the model on one episode — and a negative low-breadth record
  starves itself, since calls only accrue when the model trades. So the model gets the reading; the
  record accrues on every entry and probe (marketState) until several distinct episodes can judge it.
  """
  if not isinstance(state, dict):
    return None
  out: Dict[str, Any] = {k: state[k] for k in MARKET_STATE_PROMPT_KEYS if state.get(k) is not None}
  if not out:
    return None
  try:
    out["ageMin"] = round(max(0.0, float(now) - float(state.get("asOf"))) / 60.0)
  except (TypeError, ValueError):
    pass
  out["note"] = (
    "The market right now, measured, not judged: breadth24 = share of the liquid, mature crypto perps "
    "(the scan's own universe, `universe` of them) up over 24h; basketMedian24h = their median 24h "
    "change %; btc24h/btc72h = BTC's change %; btcDailyAdx = BTC daily trend strength (low = ranging) "
    "next to btcDailyBias. Recorded on every entry and signal probe so your record can later be split "
    "by market state. No rule is attached to these numbers."
  )
  return out


def _exit_discipline_for_prompt(stats: Any) -> Any:
  """exitDiscipline as the model sees it: everything except the per-market-state trail split.

  trailByMarketState is an R line per breadth tercile — exactly the per-bucket record the market-state
  work keeps away from the model while the sample spans one regime. It stays on the dashboard.
  """
  if not isinstance(stats, dict):
    return stats
  return {k: v for k, v in stats.items() if k != "trailByMarketState"}


def _to_futures_symbol(spot_symbol: str) -> str | None:
  """Map spot symbol (e.g., BTC-USDT) to KuCoin futures contract symbol (e.g., XBTUSDTM)."""
  if not spot_symbol or "-" not in spot_symbol:
    return None
  base, quote = spot_symbol.split("-", 1)
  base = base.upper()
  quote = quote.upper()
  # KuCoin futures uses XBT for BTC.
  if base == "BTC":
    base = "XBT"
  return f"{base}{quote}M"



def _resolve_allowed_spot_symbol(symbol: str, allowed_symbols: set[str]) -> str | None:
  """Resolve user input to an allowed spot symbol, accepting direct futures contract symbols."""
  spot_symbol = _normalize_symbol(symbol)
  if spot_symbol in allowed_symbols:
    return spot_symbol
  return None


def _attach_entry_theses(
  user_state: Dict[str, Any],
  memory: Any,
  now_ts: float,
  *,
  funding_clock: Any = None,
) -> int:
  """Add ``entryThesis`` to each ``futuresPositions`` row the model sees; return how many got one.

  The row itself is raw exchange data, which left the model unable to tell whether a 15m/1h opposition
  was NEW or the condition it entered into (STEP 1b). The thesis is the entry's own record — playbook,
  entry biases, planned bracket, current R, noise band, and for a carry the settlement clock — built by
  position_context.entry_thesis. A row whose entry cannot be matched simply gets no block: omitted, never
  guessed. Total: a failure on one row never touches another or the run.
  """
  count = 0
  rows = user_state.get("futuresPositions") if isinstance(user_state, dict) else None
  for row in rows or []:
    if not isinstance(row, dict):
      continue
    try:
      thesis = entry_thesis(memory, row, now_ts, funding_clock=funding_clock)
    except Exception as exc:  # entry_thesis is total; belt and braces
      logger.warning("ENTRY THESIS: %s skipped (%s)", row.get("symbol"), exc)
      thesis = None
    if thesis:
      row["entryThesis"] = thesis
      count += 1
  return count


def _attach_dual_run_owners(user_state: Dict[str, Any], owner_of: Any) -> int:
  """Mark every futures position / resting entry / stop that another dual-run trader owns (``managedBy``).

  The Jev dual run (src/jev.py) trades its own lifecycles through the same account; the LLM's tools refuse
  to touch them (tools._not_yours), and this tells the model so before it tries. Rows the LLM owns are left
  exactly as they were. Returns how many rows were marked. Total.
  """
  marked = 0
  if not isinstance(user_state, dict) or not callable(owner_of):
    return 0
  groups = [user_state.get("futuresPositions")]
  for key in ("pendingLimitOrders", "stops"):
    block = user_state.get(key)
    if isinstance(block, dict):
      groups.append(block.get("futures"))
  for rows in groups:
    for row in rows or []:
      if not isinstance(row, dict) or not row.get("symbol"):
        continue
      try:
        owner = owner_of(row.get("symbol"))
      except Exception:
        owner = None
      if owner and owner != "llm":
        row["managedBy"] = owner
        marked += 1
  return marked


def _format_snapshot(snapshot: TradingSnapshot, balances_by_currency: Dict[str, float]) -> str:
  spot_accounts = snapshot.spot_accounts or snapshot.balances
  financial_accounts = snapshot.financial_accounts
  all_accounts = snapshot.all_accounts or (spot_accounts + financial_accounts)
  spot_totals = _aggregate_account_totals(spot_accounts)
  financial_totals = _aggregate_account_totals(financial_accounts)
  funding_accounts = [acct for acct in all_accounts if getattr(acct, "type", "") == "main"]
  funding_totals = _aggregate_account_totals(funding_accounts)
  compact_accounts = _build_compact_account_state(
    spot_totals=spot_totals,
    funding_totals=funding_totals,
    financial_totals=financial_totals,
    futures_overview=snapshot.futures_account,
    futures_enabled=snapshot.futures_enabled,
  )
  spot_usdt = spot_totals.get("USDT", {}).get("available", 0.0)
  financial_usdt = financial_totals.get("USDT", {}).get("available", 0.0)
  futures_usdt = _to_float(snapshot.futures_account.get("availableBalance")) if snapshot.futures_account else 0.0

  user_content = {
    "coins": snapshot.coins,
    "tickers": {k: vars(v) for k, v in snapshot.tickers.items()},
    "balances": balances_by_currency,
    "availableUsdt": {
      "spot": spot_usdt,
      "financial": financial_usdt,
      "futures": futures_usdt,
      "total": spot_usdt + financial_usdt + futures_usdt,
    },
    "transferability": {
      "financialTransferAvailable": True,
      "supportedDirections": [
        "financial_to_spot",
        "financial_to_futures",
        "spot_to_futures",
        "futures_to_spot",
      ],
      "note": "Financial/Earn funds are transferable out via redeem->transfer; transfers into Earn are not supported by this bot.",
    },
    "accountState": compact_accounts,
    "paperTrading": snapshot.paper_trading,
    "maxPositionUsd": snapshot.max_position_usd,
    "minConfidence": snapshot.min_confidence,
    "maxLeverage": snapshot.max_leverage,
    "futuresEnabled": snapshot.futures_enabled,
    "drawdownPct": snapshot.drawdown_pct,
    "drawdownPctSpot": snapshot.drawdown_pct_spot,
    "drawdownPctFutures": snapshot.drawdown_pct_futures,
    "totalUsdt": snapshot.total_usdt,
    "futuresPositions": snapshot.futures_positions,
    "guidance": "New exposure must use an atomic-bracket futures limit; market orders are close/emergency-only.",
    "stops": {
      "spot": snapshot.spot_stop_orders,
      "futures": snapshot.futures_stop_orders,
    },
    "pendingLimitOrders": {
      "spot": snapshot.spot_pending_orders,
      "futures": snapshot.futures_pending_orders,
    },
    "fees": snapshot.fees if hasattr(snapshot, "fees") else {},
    "tradingRestricted": snapshot.trading_restricted,
    "restrictionReason": snapshot.restriction_reason if snapshot.trading_restricted else None,
  }
  return json.dumps(user_content)


def run_turn_budget(cfg: AppConfig, force_research: bool) -> int:
  """Model turns one agent run may take. A run that MUST hand off to the Research Agent does two agents' work in
  one budget — research (scan, news, calendar, list changes), then the trading pass — so each gets the configured
  budget. Measured 2026-10-06: normal runs used at most 12 of 20 turns (median 7, n=80); forced-research runs
  median 10, p90 16, and one hit 20 and died with MaxTurnsExceeded, losing the whole run."""
  base = max(1, int(cfg.agent_max_turns))
  return base * 2 if force_research else base


async def _run_agent_with_tracing(
  trading_agent: Agent,
  input_payload: str,
  cfg: AppConfig,
  langsmith_ctx: Any,
  run_name: str,
  unique_trace_id: str,
  max_turns: int | None = None,
) -> Any:
  """Execute the agent run inside a tracing context (``max_turns``: ``run_turn_budget``, default the configured one)."""
  with langsmith_ctx:
    provider = get_trace_provider()
    tr = provider.create_trace(run_name, trace_id=unique_trace_id)
    tr.start(mark_as_current=True)
    try:
      return await asyncio.wait_for(
        Runner.run(trading_agent, input_payload, max_turns=max_turns or cfg.agent_max_turns,
                   run_config=STATELESS_RUN_CONFIG),
        timeout=20 * 60,
      )
    finally:
      try:
        tr.finish(reset_current=True)
      except Exception as exc:
        logger.warning("Trace cleanup failed: %s", exc)


# Tool calls whose outputs are bulky/uninteresting market data — never surfaced as research activity.
_RESEARCH_NOISY_TOOLS = {
  "analyze_market_context", "fetch_recent_candles", "fetch_orderbook", "fetch_futures_candles",
  "fetch_futures_orderbook", "fetch_futures_mark_price", "fetch_funding_rate",
  "fetch_open_interest", "fetch_contract_details", "latest_items", "list_coins",
}


def _summarize_research(tool_name: str, output: Any) -> str | None:
  """One-line summary of a Research Agent tool result for Telegram/dashboard surfacing."""
  if not isinstance(output, dict) or output.get("error"):
    return None
  title = output.get("title")  # log_research returns the plan entry directly
  if title:
    summ = (output.get("summary") or "").strip()
    return (f"{title} — {summ}" if summ else str(title))[:220]
  added = output.get("added")
  if isinstance(added, dict) and added.get("symbol"):
    reason = (added.get("reason") or "").strip()
    return f"added coin {added['symbol']}" + (f" — {reason}" if reason else "")
  removed = output.get("removed")
  if isinstance(removed, dict):
    if removed.get("symbol") and not removed.get("title"):  # remove_coin
      reason = (removed.get("reason") or "").strip()
      return f"removed coin {removed['symbol']}" + (f" — {reason}" if reason else "")
    if removed.get("title"):  # remove_source
      return str(removed["title"])[:220]
  source = output.get("source")
  if isinstance(source, dict) and source.get("title"):
    return str(source["title"])[:220]
  sentiment = output.get("sentiment")
  if isinstance(sentiment, dict) and sentiment.get("symbol"):
    return f"sentiment {sentiment['symbol']}={sentiment.get('score')}"
  if tool_name and tool_name not in _RESEARCH_NOISY_TOOLS:
    return tool_name.replace("_", " ")
  return None


def _collect_run_artifacts(new_items: List[Any]) -> Dict[str, Any]:
  """Extract tool outputs, agent handoffs, per-agent attribution, and Research Agent activity
  from a Runner result's items.

  Single forward pass: a ToolCallItem always precedes its ToolCallOutputItem, so the
  call_id -> tool name map is populated before we need it. Defensive throughout — a SDK shape
  change must never break the trading loop.
  """
  tool_outputs: List[Any] = []
  handoff_events: List[Dict[str, str]] = []
  research_activity: List[str] = []
  agents_used: set[str] = set()
  call_tool_names: Dict[str, str] = {}

  for item in new_items:
    try:
      agent_name = getattr(getattr(item, "agent", None), "name", "") or ""
      if agent_name:
        agents_used.add(agent_name)
      if isinstance(item, ToolCallItem):
        raw = getattr(item, "raw_item", None)
        cid = getattr(raw, "call_id", None) or (raw.get("call_id") if isinstance(raw, dict) else None)
        tname = getattr(raw, "name", None) or (raw.get("name") if isinstance(raw, dict) else None)
        if cid and tname:
          call_tool_names[cid] = tname
      elif isinstance(item, HandoffOutputItem):
        src = getattr(getattr(item, "source_agent", None), "name", "") or "?"
        tgt = getattr(getattr(item, "target_agent", None), "name", "") or "?"
        handoff_events.append({"from": src, "to": tgt})
      elif isinstance(item, ToolCallOutputItem):
        tool_outputs.append(item.output)
        raw = getattr(item, "raw_item", None)
        cid = raw.get("call_id") if isinstance(raw, dict) else getattr(raw, "call_id", None)
        if agent_name == "Research Agent":
          summary = _summarize_research(call_tool_names.get(cid, ""), item.output)
          if summary:
            research_activity.append(summary)
    except Exception as exc:
      logger.debug("Run-item inspection skipped an item: %s", exc)

  return {
    "tool_outputs": tool_outputs,
    "handoffs": handoff_events,
    "research": research_activity,
    "agents_used": agents_used,
  }


def _calendar_brief(state: Dict[str, Any] | None) -> str:
  """One line telling the Research Agent what the calendar currently holds, so it never has to call the
  (overwriting) log tool just to find out whether a refresh is needed."""
  try:
    st = state or {}
    events = [e for e in (st.get("events") or []) if isinstance(e, dict)]
    upd = st.get("updated")
    now = time.time()
    age = f"{(now - float(upd)) / 3600:.0f}h ago" if upd else "never"
    future = [e for e in events if float(e.get("ts") or 0) > now]
    listing = "; ".join(
      f"{datetime.fromtimestamp(float(e['ts']), timezone.utc):%Y-%m-%d %H:%M} UTC {e.get('name', '')}" for e in future[:8]
    ) or "none"
    return f"- CURRENT CALENDAR: last refreshed {age}; {len(future)} upcoming event(s): {listing}."
  except Exception:
    return "- CURRENT CALENDAR: unavailable."


def _daily_gate_rules(cfg: AppConfig) -> str:
  """The STEP 2 text on the 1D gate, rendered from the SAME config the order path enforces.

  The model obeys the prompt, not the gate. Until 2026-09-28 this block said counter-daily trades are
  "BLOCKED at the code level ... NOT optional" while the order path (tools._place_futures_limit_order_impl)
  admits a confirmed reversal, a declared fade, and any declared breakout/range_edge/carry playbook past
  it. Over Sep 27-28 the `daily_opposing` gate made 0 hard refusals and the model still self-censored
  every counter-daily short — including on exhausted coins where no daily gate applies at all, because
  the label reads 'neutral' there. So this text states what the gate reads, what it refuses, and which
  routes it admits, with thresholds taken from cfg (a hard-coded 0.80 would drift from
  REVERSAL_*_MIN_CONFIDENCE). Only ENABLED routes are advertised. The judgement that rides along
  ("the daily trend usually wins", "don't chase a fresh dump") is kept, labelled as judgement.
  """
  r = cfg.regime
  routes: List[str] = []
  rev_sides = []
  if r.reversal_shorts_enabled:
    rev_sides.append(
      f"a SHORT under a bullish daily when 1h{' AND 15m have' if r.reversal_short_require_15m else ' has'} "
      f"turned bearish and confidence >= {r.reversal_short_min_confidence:.2f}"
    )
  if r.reversal_longs_enabled:
    alt_note = (" (a long on a non-major alt is still refused while BTC's daily is bearish — the correlation gate)"
                if r.alt_long_block_enabled else "")
    rev_sides.append(
      f"a LONG under a bearish daily when 1h{' AND 15m have' if r.reversal_long_require_15m else ' has'} "
      f"turned bullish and confidence >= {r.reversal_long_min_confidence:.2f}{alt_note}"
    )
  if rev_sides:
    routes.append("a confirmed REVERSAL — " + "; ".join(rev_sides))
  if r.fade_extreme_enabled:
    routes.append(
      f"setup_family='fade_extreme' at a genuine 15m RSI extreme against the entry "
      f"(<= {r.fade_extreme_oversold_rsi:.0f} to buy, >= {r.fade_extreme_overbought_rsi:.0f} to sell)"
    )
  declarable = [str(f) for f in (r.declarable_setup_families or ()) if str(f).strip()]
  if r.declared_setups_enabled and declarable:
    routes.append(
      "a declared " + "/".join(declarable) + " playbook, on your call (funding_carry and macro_event must also "
      "have their mechanism present — code verifies it)"
    )
  exh_hatches: List[str] = []
  if r.trend_shorts_enabled:
    exh_hatches.append(
      f"a continuation SHORT on an exhausted-BEARISH daily passes when 1h{' AND 15m are' if r.trend_short_require_15m else ' is'} "
      f"bearish and confidence >= {r.trend_short_min_confidence:.2f}"
    )
  mechanical = [f for f in declarable if f in ("funding_carry", "macro_event")]
  if r.declared_setups_enabled and mechanical:
    exh_hatches.append("a verified " + "/".join(mechanical) + " passes on its mechanism")
  exh_tail = (" — except: " + "; ".join(exh_hatches)) if exh_hatches else ""
  routes_text = "; ".join(routes) if routes else "none are enabled"
  return (
    "  - What it READS: daily_bias is built from COMPLETED UTC daily candles only. Today's move is not in it "
    "until the day closes at 00:00 UTC, and a turn takes several daily closes to flip it, so it lags at every "
    "turning point by design. What is happening now is in intraday_bias_4h / intraday_bias_1h / intraday_bias_15m.\n"
    "  - What code REFUSES: while daily_bias is 'bullish' or 'bearish', a PLAIN entry against it — a sell/short "
    "under a bullish daily, a buy/long under a bearish one. Same rule for both sides.\n"
    f"  - Routes code ADMITS past it: {routes_text}. Each is still sized and judged by its own family record. "
    "Check the condition against the summary yourself: if it is true now, submit; if none is, the plain "
    "counter-daily entry is refused.\n"
    "  - When it does NOT apply: daily_exhausted=true or daily_trend_weak=true sets daily_bias='neutral' "
    "(daily_bias_raw keeps the direction), and then the opposing-daily gate refuses NEITHER side. Exhaustion has "
    "its own code gate instead: a continuation entry in the exhausted direction (a long into an exhausted-bullish "
    f"daily, a short into an exhausted-bearish one) is refused{exh_tail}.\n"
    "  - While the daily opposes the intraday bias, overall_bias reads neutral (daily_gate_applied=true) and "
    "timeframe_conflict is true, so the timeframe-conflict gate also refuses an entry the 15m opposes — the "
    "with-daily side included. Only a verified funding_carry/macro_event passes that gate.\n"
    "  - If the 1D confirms your intraday bias, strength is boosted (e.g., moderate -> strong).\n"
    "  - Judgement (yours, not a code rule): the daily trend usually wins, so a counter-daily entry needs a real "
    "turn or a genuine playbook — never a knife-catch into a live move, and never a relabel to get past the gate "
    "(the trade is scored under the family you declare, so a mislabel poisons that record). On an exhausted "
    "daily, fading the move is the counter-trend trade and wants a real reversal or RSI extreme; resuming it "
    "wants a rally/retest, not a chase of a fresh leg.\n"
  )


def run_trading_agent(
  cfg: AppConfig,
  snapshot: TradingSnapshot,
  kucoin: KucoinClient,
  kucoin_futures: KucoinFuturesClient | None = None,
  openai_client: AsyncAzureOpenAI | None = None,
  langsmith_client: Any | None = None,
  recent_fills: Dict[str, Any] | None = None,
  force_research: bool = False,
  refresh_calendar: bool = False,
  calendar_state: Dict[str, Any] | None = None,
  safety_state: Any | None = None,
  entry_token: str | None = None,
  funding_clock: Any | None = None,
  market_state: Callable[[], Dict[str, Any] | None] | None = None,
  judge: Any | None = None,
  triggers: List[str] | None = None,
) -> dict[str, Any]:
  run_started_ts = time.time()
  # Azure OpenAI async client configured for Agents SDK.
  if openai_client is None:
    openai_client = _build_openai_client(cfg)
  model = OpenAIResponsesModel(
    model=cfg.azure.deployment,
    openai_client=openai_client,
  )
  balances_by_currency: Dict[str, float] = {}
  spot_accounts = snapshot.spot_accounts or snapshot.balances
  spot_totals = _aggregate_account_totals(spot_accounts)
  for cur, totals in spot_totals.items():
    balances_by_currency[cur] = balances_by_currency.get(cur, 0.0) + totals.get("available", 0.0)

  if snapshot.futures_account:
    fut_currency = str(snapshot.futures_account.get("currency", "USDT"))
    fut_available = _to_float(snapshot.futures_account.get("availableBalance"))
    if fut_available:
      balances_by_currency[fut_currency] = balances_by_currency.get(fut_currency, 0.0) + fut_available

  # Aggregate financial (Earn/Pool-X) balances as available funds
  if snapshot.financial_accounts:
    financial_totals = _aggregate_account_totals(snapshot.financial_accounts)
    for cur, totals in financial_totals.items():
      available = totals.get("available", 0.0)
      if available:
        balances_by_currency[cur] = balances_by_currency.get(cur, 0.0) + available
  unique_trace_id = gen_trace_id()
  unique_span_id = gen_span_id()

  allowed_symbols = set(snapshot.tickers.keys())
  # A symbol removed from the research universe must remain manageable until every live futures
  # position and pending order is flat/cancelled. Otherwise the next run cannot close or protect it.
  for row in (snapshot.futures_positions or []) + (snapshot.futures_pending_orders or []):
    if not isinstance(row, dict):
      continue
    live_symbol = _normalize_symbol(str(row.get("symbol") or ""))
    if live_symbol:
      allowed_symbols.add(live_symbol)
  # Use the configured learning horizon here too.  The per-run store previously defaulted to seven
  # days and pruned outcomes that the main loop intended to retain for longer, making adaptive edge
  # controls forget losses simply because the agent ran.
  memory = MemoryStore(cfg.memory_file, retention_days=cfg.retention_days)
  permanent_notes = memory.get_permanent_notes()
  temporary_notes = memory.consume_temporary_notes()
  current_prices = {sym: float(t.price) for sym, t in snapshot.tickers.items()}

  # Shared state: daily gate info per symbol, written by analyze_market_context,
  # read by order functions to hard-block counter-daily-trend entries.
  _daily_gate_state: Dict[str, Dict[str, Any]] = {}

  # BTC daily regime, computed at most once per run (cached). Drives the correlation gate that
  # blocks alt longs while BTC is in a confirmed daily downtrend.
  _btc_bias_cache: Dict[str, str] = {}

  def _btc_daily_bias() -> str:
    """Return BTC's daily bias ('bullish'|'bearish'|'neutral'), cached per run.

    Prefers the value analyze_market_context already computed this run; otherwise fetches BTC 1D
    candles once and derives it. Never raises — defaults to 'neutral' on any failure (so the gate
    fails open and never blocks trading because of a data hiccup)."""
    if "v" in _btc_bias_cache:
      return _btc_bias_cache["v"]
    bias = "neutral"
    gate = _daily_gate_state.get("BTC-USDT")
    if gate and gate.get("daily_bias"):
      bias = str(gate.get("daily_bias"))
    else:
      try:
        end_at = int(time.time())
        start_at = end_at - 60 * 86400
        candles = kucoin.get_candles("BTC-USDT", interval="1day", start_at=start_at, end_at=end_at)
        if candles:
          snap = summarize_interval(candles_to_dataframe(candles), "1day")
          tb = str(snap.get("trend_bias") or "neutral")
          bias = "bearish" if tb == "bearish" else ("bullish" if tb == "bullish" else "neutral")
      except Exception as exc:
        logger.debug("BTC daily bias computation failed (correlation gate fails open): %s", exc)
    _btc_bias_cache["v"] = bias
    return bias

  def _btc_daily_bias_peek() -> str | None:
    """BTC's daily bias ONLY if this run already knows it — never fills the cache, never fetches.

    For report-only telemetry (tools._gates_against_now). ``_btc_daily_bias`` caches its FIRST answer
    for the whole run and, before BTC is analysed, falls back to a raw forming-bar spot fetch that is
    not neutralised for exhaustion/weak ADX. 2026-09-25 review: the gate-state telemetry called it at
    the end of every analysis, so analysing SOL before BTC froze the raw 'bearish' into the cache and
    the LIVE correlation veto then refused an alt long the closed-bar 'neutral' gate would have allowed
    (and moved the relative-strength size factor). Telemetry must never decide which answer the gate
    gets. None = unknown this run."""
    if "v" in _btc_bias_cache:
      return _btc_bias_cache["v"]
    gate = _daily_gate_state.get("BTC-USDT")
    if gate and gate.get("daily_bias"):
      return str(gate.get("daily_bias"))
    return None

  _edge_cache: Dict[str, Any] = {}

  def _edge_state() -> Dict[str, Any]:
    """Adaptive edge posture for this run, computed once from rolling realized closes.

    Returns {stats, required_rr, size_factor, bench: {symbol: until_ts}}. Never raises —
    on any failure it degrades to the static config behavior (base RR floor, full size,
    nothing benched), so the edge controller can only tighten risk, never break trading.
    """
    if "v" in _edge_cache:
      return _edge_cache["v"]
    state: Dict[str, Any] = {
      "stats": {},
      "required_rr": cfg.trading.min_futures_rr,
      "size_factor": 1.0,
      "direction_size_factor": {},
      "symbol_size_factor": {},
      "bench": {},
      # Self-calibrating execution geometry (see edge.measured_slippage_pct / adaptive_stop_atr_mult).
      # Both start at their configured prior and only move once there is a real sample, so a cold
      # start behaves exactly like the static config.
      "slippage_pct": cfg.trading.estimated_slippage_pct,
      "stop_atr_floor_mult": cfg.trading.stop_atr_floor_mult,
    }
    try:
      if cfg.trading.slippage_autotune_enabled:
        slip = measured_slippage_pct(
          memory.recent_fills(limit=100),
          cfg.trading.estimated_slippage_pct,
          min_samples=cfg.trading.slippage_autotune_min_samples,
        )
        state["slippage_pct"] = slip["value"]
        state["slippage_detail"] = slip
        if slip["source"] == "measured" and slip["value"] < cfg.trading.estimated_slippage_pct:
          logger.info(
            "ADAPTIVE FRICTION: measured slippage %.4f%%/side over %d fills (prior %.4f%%) — "
            "RR gates no longer charge phantom cost",
            slip["value"] * 100, slip["n"], cfg.trading.estimated_slippage_pct * 100,
          )
    except Exception as exc:
      logger.warning("Slippage autotune failed (using configured prior): %s", exc)
    try:
      if cfg.edge.enabled:
        closes = memory.realized_closes(limit=max(cfg.edge.lookback_trades * 2, 50))
        stats = edge_stats(closes, cfg.edge.lookback_trades)
        state["stats"] = stats
        # Post-trade entry-quality feedback (decision-support the agent reflects on; not a gate).
        state["entry_quality"] = entry_quality_stats(closes, cfg.edge.lookback_trades)
        # SIGNAL EDGE: does the direction call predict, independent of exits and fills? This is the
        # only statistic that decides whether the strategy can be profitable at all.
        try:
          _cost = 2.0 * (float(fees.get("futures_taker", 0.0006)) + float(state.get("slippage_pct") or 0.0))
          # Read the WHOLE retained probe set, not an arbitrary slice of it. Reading 200 of the 400
          # kept threw away half the evidence for free and made the per-family verdict swing with the
          # window: on 2026-09-04 continuation read no-edge at every window size except 200, which is
          # the one the bot actually used.
          _probes = memory.signal_probes(limit=0)
          # Score each playbook at the horizon it is actually HELD, not one shared 60m point.
          # Hold times come from a wide window of realized closes so a family's median is stable.
          _fam_horizons = safe_family_horizons(memory)
          state["family_horizons"] = _fam_horizons
          # ...and scored over the MIX of horizons its recent trades were actually held for, so the
          # verdict moves smoothly with holding time instead of jumping when the median hold crosses a
          # log midpoint (edge.family_horizon_weights; 2026-09-25 continuation 240m -> 60m flip). The
          # order path reads this same state, so the stake it applies is the one shown here.
          _fam_weights = safe_family_horizon_weights(memory)
          state["family_horizon_weights"] = _fam_weights
          state["signal_edge"] = signal_edge_stats(
            _probes, cost_pct=_cost, family_horizons=_fam_horizons, family_horizon_weights=_fam_weights,
          )
          # DUAL RUN (src/jev.py): the second trader is judged on ITS OWN calls, never the LLM's — the
          # order path reads this row for Jev's stake exactly as it reads signal_edge for the LLM. Empty
          # -> 'insufficient data' -> explore floor (trial size). Same cost; its OWN holding-time mix (the
          # LLM's holds per family until Jev has closed it often enough — edge._owned_hold_mix), and the
          # LLM's mix above is the LLM's closes alone, so a Jev close never moves an LLM verdict.
          if getattr(getattr(cfg, "jev", None), "mode", "off") in ("shadow", "live"):
            _jev_weights = safe_family_horizon_weights(memory, trader="jev")
            state["family_horizon_weights_jev"] = _jev_weights
            state["signal_edge_jev"] = signal_edge_stats(
              memory.signal_probes(limit=0, trader="jev"), cost_pct=_cost,
              family_horizons=safe_family_horizons(memory, trader="jev"), family_horizon_weights=_jev_weights,
            )
          # TAKER FLOW: does the aggressor balance at the moment of the call carry information about
          # where price goes next, on this venue and at our horizons? Surfaced only once the sample
          # can answer — an n=5 reading in the prompt is an invitation to trade a coin flip, and the
          # house rule here is to give the model better evidence, never a rule to obey.
          _tf = taker_flow_edge_stats(_probes, cost_pct=_cost)
          if _tf.get("verdict") != "insufficient data":
            state["taker_flow_edge"] = _tf
          # CONFIDENCE: does each model's stated confidence rank its own calls (within a day, so a
          # regime's level shift is not mistaken for information)? Report-only; never raises.
          state["confidence_edge"] = confidence_edge_stats(
            _probes, cost_pct=_cost, family_horizons=_fam_horizons,
          )
          # EXECUTION MAP: fill rate and realized R by resting distance (ATR15), from the SAME limit-entry
          # records performanceSummary.limitFillRate counts plus the whole retained closes list, and a
          # counterfactual over every call at every depth. Replaces the static "0.5-1.5 x ATR" line and
          # the unreproduced Jul-30 crossing figures the prompt used to carry. Data only; its own try so
          # a failure here costs the map, never the signal edge or the stand-aside that reads it.
          try:
            state["execution_map"] = execution_map(
              memory.limit_entry_records(), memory.realized_closes(limit=MAX_CLOSED_TRADES),
              probes=_probes, cost_pct=_cost, family_horizons=_fam_horizons,
              rr_floor=cfg.trading.min_futures_rr,
            )
          except Exception as _xm_exc:
            logger.warning("EXECUTION MAP unavailable this run (%s) — the model sees none", _xm_exc)
          # EXIT DISCIPLINE: were the discretionary closes better than leaving the position to the system
          # (bracket + trail/breakeven + carry hold, replayed on 1m futures bars)?
          state["exit_discipline"] = exit_discipline_stats(memory.exit_probes(limit=200))
          _xd = state["exit_discipline"]
          if _xd.get("verdict") == "closes destroy value":
            _standing_warning(
              "exit_discipline",
              "EXIT DISCIPLINE: %d discretionary closes returned %+.2fR where leaving them to the system "
              "would have returned %+.2fR (%+.3fR/trade, stack-scored closes only) — closing early is "
              "costing more than it saves",
              _xd.get("n"), _xd.get("takenR"), _xd.get("benchmarkR"), _xd.get("deltaRPerTrade") or 0.0,
            )
          _se = state["signal_edge"]
          if _se.get("verdict") == "no edge":
            _standing_warning(
              "signal_edge",
              "SIGNAL EDGE: no measurable directional edge over %d probes (best %s: %+.3f%% vs %.3f%% cost) "
              "— exits and sizing cannot fix a signal that does not predict",
              _se.get("n", 0), _se.get("best_horizon"),
              (_se.get("by_horizon") or {}).get(_se.get("best_horizon") or "", {}).get("mean_pct", 0.0),
              _cost * 100,
            )
        except Exception as _sig_exc:
          logger.debug("Signal-edge stats unavailable: %s", _sig_exc)
        # Noise floor on stop distance, tuned from the adverse heat the bot's own WINNERS survive.
        if cfg.trading.stop_atr_floor_adaptive and cfg.trading.stop_atr_floor_mult > 0:
          floor = adaptive_stop_atr_mult(closes, cfg.trading.stop_atr_floor_mult, lookback=cfg.edge.lookback_trades)
          state["stop_atr_floor_mult"] = floor["value"]
          state["stop_atr_floor_detail"] = floor
          if floor["source"] == "measured":
            logger.info(
              "ADAPTIVE STOP FLOOR: %.2f→%.2f x ATR15m — %s",
              cfg.trading.stop_atr_floor_mult, floor["value"], floor.get("reason", ""),
            )
        # Keep targets structural. Stretching TP farther because old trades lost made fills/targets
        # less reachable; weak evidence now adapts capital-at-risk instead (below).
        state["required_rr"] = cfg.trading.min_futures_rr
        state["size_factor"] = loss_streak_size_factor(stats.get("loss_streak", 0), cfg.edge)
        state["direction_size_factor"] = {
          direction: expectancy_size_factor(stats, cfg.edge, direction=direction)
          for direction in (stats.get("per_direction") or {})
        }
        state["symbol_size_factor"] = {
          symbol: expectancy_size_factor(stats, cfg.edge, symbol=symbol)
          for symbol in (stats.get("per_symbol") or {})
        }
        bench: Dict[str, int] = {}
        now = int(time.time())
        for sym in {c.get("symbol") for c in closes if c.get("symbol")}:
          until = symbol_bench_until([c for c in closes if c.get("symbol") == sym], cfg.edge)
          if until > now:
            bench[sym] = until
        state["bench"] = bench
        if bench:
          logger.info("ADAPTIVE EDGE: benched symbols: %s", ", ".join(f"{s} ({(u - now) / 3600:.1f}h left)" for s, u in bench.items()))
        if state["size_factor"] < 1.0:
          logger.info("ADAPTIVE EDGE: loss streak %d — entry size factor %.2f", stats.get("loss_streak", 0), state["size_factor"])
        reduced_directions = {
          key: value for key, value in state["direction_size_factor"].items() if value < 1.0
        }
        if reduced_directions:
          logger.info("ADAPTIVE EDGE: negative direction expectancy — risk factors %s", reduced_directions)
    except Exception as exc:
      logger.warning("Adaptive edge computation failed (falling back to static guards): %s", exc)
    _edge_cache["v"] = state
    return state

  # Configured futures margin mode. The bot manages leverage via the CROSS leverage endpoint, so
  # the cross-leverage call is only issued in cross mode — in isolated mode the order's own
  # `leverage` field applies and calling the cross endpoint just errors ("switch to cross margin").
  _futures_margin_mode = (cfg.kucoin_futures.margin_mode or "cross").strip().lower()

  def _apply_cross_leverage(fsym: str, lev: float, mode: str | None, *, context: str = "") -> None:
    """Set cross leverage only when the order's margin mode is cross; no-op (never raises) otherwise.

    KuCoin's leverage endpoint is cross-only, so calling it in isolated mode just errors with
    'switch to cross margin' — and it is unnecessary there because the order carries its own
    `leverage` field. Keyed on the order's actual mode (not config) so fallback paths stay correct."""
    if not kucoin_futures or (mode or "").strip().lower() != "cross":
      return
    try:
      kucoin_futures.set_leverage(fsym, lev)
    except Exception as exc:
      logger.warning("set_leverage failed%s (continuing): %s", f" for {context}" if context else "", exc)

  def _repair_allowed_symbol(requested_symbol: str) -> str | None:
    candidate = _normalize_symbol(requested_symbol)
    if not candidate:
      return None
    if candidate in allowed_symbols:
      return candidate

    active_source = memory.get_coins(default=cfg.trading.coins) if cfg.trading.flexible_coins_enabled else cfg.trading.coins
    normalized_active: list[str] = []
    seen_active: set[str] = set()
    for sym in active_source:
      norm = _normalize_symbol(sym)
      if norm and norm not in seen_active:
        normalized_active.append(norm)
        seen_active.add(norm)

    if candidate not in seen_active:
      return None

    try:
      ticker = kucoin.get_ticker(candidate)
    except Exception as exc:
      logger.warning("Runtime symbol repair failed for %s -> %s: %s", requested_symbol, candidate, exc)
      return None

    snapshot.tickers[candidate] = ticker
    if candidate not in snapshot.coins:
      snapshot.coins.append(candidate)
    allowed_symbols.add(candidate)
    current_prices[candidate] = float(ticker.price)
    return candidate

  positions = reconcile_spot_positions(
    memory.positions(current_prices), spot_totals, snapshot.tickers.keys(), current_prices,
  )
  triggers = memory.latest_triggers()
  latest_plan_entry = memory.latest_plan()
  research_plans = memory.latest_items("research", limit=5)
  research_notes: list[Dict[str, Any]] = []
  if isinstance(research_plans, dict) and not research_plans.get("error"):
    for item in research_plans.get("items", []):
      if not item:
        continue
      author = item.get("author")
      if author and author != "Research Agent":
        continue
      research_notes.append(item)
  # Pull latest stored fees; fallback defaults.
  fee_defaults = {"spot_taker": 0.001, "spot_maker": 0.001, "futures_taker": 0.0006, "futures_maker": 0.0002}
  stored_fees = memory.latest_fees() or {}
  fees = {
    "spot_taker": float(stored_fees.get("spot_taker") or snapshot.fees.get("spot_taker") or fee_defaults["spot_taker"]),
    "spot_maker": float(stored_fees.get("spot_maker") or snapshot.fees.get("spot_maker") or fee_defaults["spot_maker"]),
    "futures_taker": float(stored_fees.get("futures_taker") or snapshot.fees.get("futures_taker") or fee_defaults["futures_taker"]),
    "futures_maker": float(stored_fees.get("futures_maker") or snapshot.fees.get("futures_maker") or fee_defaults["futures_maker"]),
    "ts": stored_fees.get("ts") or None,
  }
  contract_cache: Dict[str, Dict[str, Any]] = {}

  def _get_contract_spec(futures_symbol: str) -> Dict[str, Any] | None:
    """Fetch and cache KuCoin futures contract specs to validate size/mins."""
    if not futures_symbol:
      return None
    if futures_symbol in contract_cache:
      return contract_cache[futures_symbol]
    if not kucoin_futures:
      return None
    url = f"{kucoin_futures.base_url}/api/v1/contracts/{futures_symbol}"
    try:
      resp = requests.get(url, timeout=10)
      if not resp.ok:
        return None
      payload = resp.json()
      if payload.get("code") not in ("200000", "200"):
        return None
      data = payload.get("data")
      if isinstance(data, dict):
        contract_cache[futures_symbol] = data
        return data
    except Exception as exc:
      logger.warning("Unable to fetch futures contract %s: %s", futures_symbol, exc)
    return None

  def _spot_position_info(symbol: str) -> Dict[str, float | None] | None:
    """Return current net size and avg entry for a spot position. avg_entry may be None for externally-acquired coins."""
    pos = positions.get(symbol)
    if not pos:
      return None
    try:
      net = float(pos.get("netSize") or 0.0)
    except Exception:
      return None
    if net <= 0:
      return None
    avg_entry = pos.get("avgEntry")
    if avg_entry is None:
      cost = _to_float(pos.get("cost"))
      if net and cost:
        avg_entry = cost / net
    try:
      avg_entry_f = float(avg_entry or 0.0)
    except Exception:
      avg_entry_f = 0.0
    return {"net": net, "avg_entry": avg_entry_f if avg_entry_f > 0 else None}

  def _spot_position_size(symbol: str) -> float:
    """Return current live spot size for a symbol, even if avg entry is unknown."""
    pos = positions.get(symbol)
    if not pos:
      return 0.0
    try:
      net = float(pos.get("netSize") or 0.0)
    except Exception:
      return 0.0
    return net if net > 0 else 0.0

  def _fee_adjusted_breakeven(avg_entry: float, fee_rate: float) -> float:
    """Breakeven price that covers taker fees on both entry and exit."""
    fee_rate = max(0.0, float(fee_rate))
    exit_factor = max(1e-9, 1.0 - fee_rate)
    return avg_entry * (1.0 + fee_rate) / exit_factor
  
  def _stop_distance_ok(symbol: str, side: str, stop_price: float, ref_price: float, fee_rate: float) -> tuple[bool, str | None]:
    """Validate stop distance to avoid churn; ensures correct side and a minimum % away."""
    if stop_price <= 0 or ref_price <= 0:
      return False, "Invalid price for stop validation"
    min_pct = max(0.003, 3 * fee_rate)  # at least 0.3% or 3x fee to clear costs
    side_norm = (side or "").lower()
    if side_norm == "sell":
      if stop_price >= ref_price:
        return False, "Stop for sell must be below entry/mark"
      if (ref_price - stop_price) / ref_price < min_pct:
        return False, f"Stop too tight (<{min_pct*100:.2f}% from price)"
    elif side_norm == "buy":
      if stop_price <= ref_price:
        return False, "Stop for buy must be above entry/mark"
      if (stop_price - ref_price) / ref_price < min_pct:
        return False, f"Stop too tight (<{min_pct*100:.2f}% from price)"
    return True, None
  
  # Create a LangSmith run context per loop to isolate traces.
  langsmith_ctx = contextlib.nullcontext()
  run_name = "Trading Agent Run"
  if cfg.langsmith.enabled and cfg.langsmith.tracing and cfg.langsmith.api_key:
    try:
      from langsmith.run_helpers import tracing_context

      run_name = f"Trading Loop {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S %Z')}"
      langsmith_ctx = tracing_context(
        project_name=cfg.langsmith.project,
        run_name=run_name,
        run_id=unique_trace_id,
        trace_id=unique_trace_id,
        span_id=unique_span_id,
        tags=["trAIde", "openai-agents"],
        client=langsmith_client,
      )
    except ImportError:
      logger.warning("LangSmith tracing_context unavailable; skipping per-run LangSmith context.")
    except Exception as exc:
      logger.warning("LangSmith run context init failed: %s", exc)

  # RUN TRIAGE (src/judge.py): on a flat book with nothing pending, ask the judge whether this review will put a
  # new call on record, before the expensive part. Shadow records the answer; live may skip the run, but only
  # below the threshold the judge's own record supports, with explore runs and a maximum gap (judge.triage_decision).
  triage_row = _judge_triage(cfg, judge, memory, snapshot, triggers=triggers, market_state=market_state,
                             edge_state=_edge_state, force_research=force_research,
                             refresh_calendar=refresh_calendar, recent_fills=recent_fills,
                             notes_pending=bool(temporary_notes))
  if triage_row and triage_row.get("decision") == "skipped":
    logger.info("JUDGE TRIAGE: run skipped (p=%.3f below the record's threshold %.3f; nothing pending, book flat)",
                float(triage_row.get("p") or 0.0), float(triage_row.get("threshold") or 0.0))
    _judge_after_run(cfg, memory, judge)
    return {
      "narrative": "Run triage skipped this review: the judge rated a new call unlikely, below the threshold its "
                   "own record supports. Nothing was pending and the book was flat.",
      "tool_results": [], "decisions": [], "handoffs": [], "research": [], "agentsUsed": [],
      "triageSkipped": True, "triage": {k: triage_row.get(k) for k in ("p", "threshold", "decision")},
    }
  if judge is not None:
    from .judge import mark_full_run
    mark_full_run()

  # Tools live in src/tools.py; build them bound to this run's context (lazy import avoids a cycle).
  from .tools import build_tools
  # Filled in place below once the trading prompt is final (before the Runner starts, so before any tool
  # runs): which code commit and which exact prompt made this run's calls. Report-only (buildinfo.py).
  build_stamp: Dict[str, str] = {}
  _tools = build_tools(SimpleNamespace(
    cfg=cfg,
    kucoin=kucoin,
    kucoin_futures=kucoin_futures,
    memory=memory,
    snapshot=snapshot,
    allowed_symbols=allowed_symbols,
    balances_by_currency=balances_by_currency,
    fees=fees,
    _daily_gate_state=_daily_gate_state,
    _futures_margin_mode=_futures_margin_mode,
    _apply_cross_leverage=_apply_cross_leverage,
    _btc_daily_bias=_btc_daily_bias,
    # Read-only view of the same bias for report-only telemetry: never fills the decision cache.
    _btc_daily_bias_peek=_btc_daily_bias_peek,
    _edge_state=_edge_state,
    _fee_adjusted_breakeven=_fee_adjusted_breakeven,
    _get_contract_spec=_get_contract_spec,
    _repair_allowed_symbol=_repair_allowed_symbol,
    _spot_position_info=_spot_position_info,
    _spot_position_size=_spot_position_size,
    _stop_distance_ok=_stop_distance_ok,
    safety_state=safety_state,
    entry_token=entry_token,
    # Cache-only reader of the poll loop's hourly market state; stamped on every entry and probe.
    market_state=market_state,
    build_stamp=build_stamp,
    # The poll loop's cache-only per-contract funding clock: the hand-close hold check reads the same carry hold
    # the exit manager uses (tools._code_hold_refusal -> position_context.trade_context).
    funding_clock=funding_clock,
    # The judge (src/judge.py): a blind second opinion recorded on each direction call's probe. None = off.
    judge=judge,
  ))
  place_market_order = _tools.place_market_order
  place_limit_order = _tools.place_limit_order
  place_spot_stop_order = _tools.place_spot_stop_order
  cancel_spot_stop_order = _tools.cancel_spot_stop_order
  cancel_spot_limit_order = _tools.cancel_spot_limit_order
  list_spot_stop_orders = _tools.list_spot_stop_orders
  set_spot_position_protection = _tools.set_spot_position_protection
  decline_trade = _tools.decline_trade
  fetch_recent_candles = _tools.fetch_recent_candles
  fetch_orderbook = _tools.fetch_orderbook
  analyze_market_context = _tools.analyze_market_context
  plan_spot_position = _tools.plan_spot_position
  place_futures_market_order = _tools.place_futures_market_order
  place_futures_limit_order = _tools.place_futures_limit_order
  place_futures_stop_order = _tools.place_futures_stop_order
  cancel_futures_order = _tools.cancel_futures_order
  list_futures_stop_orders = _tools.list_futures_stop_orders
  list_futures_positions = _tools.list_futures_positions
  get_recent_fills = _tools.get_recent_fills
  get_closed_positions = _tools.get_closed_positions
  fetch_funding_rate = _tools.fetch_funding_rate
  fetch_open_interest = _tools.fetch_open_interest
  scan_futures_market = _tools.scan_futures_market
  fetch_futures_orderbook = _tools.fetch_futures_orderbook
  fetch_futures_mark_price = _tools.fetch_futures_mark_price
  fetch_futures_candles = _tools.fetch_futures_candles
  fetch_contract_details = _tools.fetch_contract_details
  set_futures_position_protection = _tools.set_futures_position_protection
  transfer_funds = _tools.transfer_funds
  fetch_account_state = _tools.fetch_account_state
  refresh_fee_rates = _tools.refresh_fee_rates
  save_trade_plan = _tools.save_trade_plan
  latest_plan = _tools.latest_plan
  latest_items = _tools.latest_items
  clear_plans = _tools.clear_plans
  set_auto_trigger = _tools.set_auto_trigger
  list_triggers = _tools.list_triggers
  list_coins = _tools.list_coins
  add_coin = _tools.add_coin
  remove_coin = _tools.remove_coin
  log_sentiment = _tools.log_sentiment
  log_decision = _tools.log_decision
  fetch_kucoin_news = _tools.fetch_kucoin_news
  log_macro_calendar = _tools.log_macro_calendar
  fetch_coindesk_news = _tools.fetch_coindesk_news
  log_research = _tools.log_research
  add_source = _tools.add_source
  remove_source = _tools.remove_source

  instructions = (
    "You are a quantitative intraday crypto trader. Your mission is to grow the account by finding and executing profitable trades "
    "with proper risk management (TP + SL on every position).\n\n"

    "## CRITICAL — Trade the strongest setup; code enforces survival:\n"
    "- Your job is to MAKE MONEY, and that means taking trades. Code — not you — enforces survival: every entry is "
    "capped by a hard per-trade risk budget, a per-symbol concentration cap, portfolio-heat and daily-drawdown circuit "
    "breakers, and an always-on protective bracket. So when a liquid setup shows a real directional edge with a "
    "structure-based invalidation and a reachable target, TAKE IT — you do not need every gate to be perfect, only a "
    "genuine edge that the risk caps can size safely.\n"
    "- Trade the clearest TREND, whichever direction: relative strength for a long, relative weakness for a short. The "
    "account's biggest missed profits came from correctly identifying the market's strongest trend (e.g. a coin up "
    "hundreds of percent in a month) and then either never filling a too-passive limit or being shaken out of the "
    "runner — a coin in a sustained slide is the same trade mirrored. Prefer the clearest trend leader, up or down, "
    "with room to its target; a "
    "MARKETABLE entry (crossing the spread) is one option alongside a resting limit — pick between them by "
    "executionMap's fillAdjustedR, not by how confident you feel. The bracket attaches either way.\n"
    "- Pick the best risk-adjusted setup across the WHOLE liquid universe — majors (BTC/ETH) and alts on equal footing. "
    "Don't anchor only on the biggest % movers (that skews to high-beta alts), and don't force a major either; majors "
    "just shouldn't be overlooked when they offer the cleaner trend, especially in a choppy tape.\n"
    "- Let winners run: do not pre-empt a working trend trade; the code trails and protects it. Size UP with conviction "
    "toward the risk-budget cap rather than defaulting to the smallest position.\n"
    "- Do not manufacture confidence, loosen protection, or force a fill on a symbol with no real edge just to create "
    "activity — but a clean edge that clears the risk caps is NOT 'forcing'; take it.\n"
    "- You are FULLY AUTONOMOUS. NEVER write 'If you want...', 'Would you like...', or 'Do you want...'. "
    "Just execute. No one is reading your output interactively.\n"
    "- DIVERSIFY: if the primary coin is blocked or has no edge, move to the next screened candidate. "
    "Do NOT spend the entire run on a single symbol, and do not re-take the same losing symbol repeatedly.\n"
    "- EXCEPTION (genuine no-setup tape only): when the majors are gated in BOTH directions and no liquid, established "
    "coin offers any clean edge, standing aside is correct — not a failure. But this is the rare exception, not the "
    "default; do not reach for low-liquidity or freshly-listed names to manufacture a trade.\n\n"

    "## STEP 1 — Account audit (always first):\n"
    "- The input already contains a fresh account snapshot, balances, positions, stops, and pending orders. Use it first; "
    "call account/list tools only if a write changed state or the snapshot is ambiguous.\n"
    "- For any open position missing a TP or SL: use set_spot_position_protection or set_futures_position_protection "
    "to add the bracket BEFORE looking for new trades.\n"
    "- Cancel stale stop orders (stop exists but no position) via cancel_spot_stop_order.\n"
    "- Check the 'staleStops' field. Cancel an orphaned stop only when no position exists. For an open position, use "
    "set_spot_position_protection or set_futures_position_protection to place and confirm valid replacement protection; "
    "never cancel the only loss-side stop first. If replacement fails, retain the existing protection and report it.\n"
    "- Check 'pendingLimitOrders' in your input for any limit entries still waiting to fill:\n"
    "  * If a pending order's symbol now appears in open positions (it filled): immediately place bracket TP/SL via "
    "set_spot_position_protection or set_futures_position_protection.\n"
    "  * If a pending order was placed more than ~30 minutes ago and has not filled: cancel it via "
    "cancel_spot_limit_order (spot) or cancel_futures_order (futures) and reassess the setup.\n"
    "  * If a pending order is still within its expiry window: leave it open. Deterministic code expires bot entries; "
    "do not cancel early merely because it has not filled or because you prefer a slightly different price. Cancel early "
    "only when fresh evidence invalidates the thesis (directional 1h/daily flip, broken structure, or invalid bracket).\n\n"

    "## STEP 1b — Review protection on existing positions:\n"
    "- Check the 'positions' field in your input — it lists every coin you hold in spot with netSize, avgEntry, "
    "unrealizedPnl, and currentPrice.\n"
    "- Prefer exchange TP/SL orders for exits. Use a reduce-only market close only for an emergency, hard risk limit, "
    "or clear thesis invalidation — never as a new entry.\n"
    "- If a position has no TP or SL: set them immediately via set_spot_position_protection or set_futures_position_protection.\n"
    "- Protection is monotonic after entry: a replacement SL may preserve or improve protection but must never widen "
    "the existing loss. Place and confirm the new stop before retiring the old one.\n"
    # 2026-09-25: this bullet used to say "if fresh 15m AND 1h biases both oppose the position, treat that
    # as a confirmed intraday reversal" without saying fresh COMPARED WITH WHAT, and the position view
    # had no entry record, so it fired on the entry premise of counter-intraday playbooks. Measured on
    # 31 fires since 08-10: 27 were already true at the fill (DASH and KCS were funding_carry longs
    # entered with 15m/1h bearish, closed on that same condition). Closing at the fire returned -2.06R
    # vs -1.94R holding under protection (chop +2.07R, rally -2.19R) — but that replay reproduced only
    # 2 of the 27 non-agent trades it rests on, so it is NOT a validated "zero edge"; the 4-5 genuine
    # post-entry flips weakly favoured closing (~+1R). Hence: keep the rule, define "fresh" as changed
    # since entry against entryThesis, and let exitDiscipline (now split by counterAtEntry/htfAligned)
    # settle it. These numbers stay here, not in the prompt, so no one-regime constant reaches the model.
    "- Existing exposure is not grandfathered past thesis failure. Each futures position carries 'entryThesis': "
    "the playbook, the 15m/1h/4h/1D biases recorded when you entered (entryBias), the planned stop and target, "
    "currentR and one noise band in R (noiseBandR). A fresh reversal means CHANGED SINCE ENTRY: compare the current "
    "15m and 1h biases with entryThesis.entryBias. When both have turned against the position since entry, treat it "
    "as a confirmed intraday reversal even if 4h/1D still lag, and reassess for a reduce-only close or a structurally "
    "tighter stop. An opposition that was already present at entry is the condition you entered into, not new "
    "evidence by itself. Before a reduce-only close, name what has changed since entry: the structure or your stated "
    "invalidation broke, a flow or open-interest shift, how many noise bands price now sits from the stop, or for "
    "funding_carry the sign or size of funding (entryThesis.fundingRateAtEntry vs fundingRateNow). Check "
    "edgeReport.exitDiscipline for your own measured record at closing early. Never keep or add merely because the "
    "daily trend still agrees.\n"
    "- Revise an SL or TP only to a defensible structural level; do not mechanically squeeze a bracket to make a metric pass.\n"
    "- The code-driven protection loop runs every poll and may move a stop to breakeven or close a position at the "
    "hard unrealized-loss equity cap. Never re-open or weaken protection to override that safety action.\n"
    "- For positions with unknown avgEntry: estimate a reasonable SL based on current support/ATR and set protection.\n\n"

    "## STEP 1c — Portfolio health review (unlisted/unknown-entry holdings):\n"
    "- Check 'unlistedHoldings' in your input: these are coins you hold but that were NOT in your active coin list, "
    "often bought externally. They have unknown entry prices.\n"
    "- For EACH unlisted holding:\n"
    "  1. Review recent Research Agent notes and current KuCoin/CoinDesk news for project health and fundamentals; "
    "hand off to the Research Agent if broad-web verification is genuinely needed.\n"
    "  2. Call analyze_market_context (15min + 1hour) to assess current trend and momentum (also fetches 4H + 1D automatically).\n"
    "  3. Decide: HOLD (if fundamentals are strong and trend is recovering) or CLOSE (if project is declining, "
    "no catalyst, or capital is better deployed elsewhere).\n"
    "  4. If HOLD: add the coin to your universe via add_coin, set proper TP/SL via set_spot_position_protection.\n"
    "  5. If CLOSE: sell via place_market_order with rationale containing 'portfolio review' or 'close position', "
    "then cancel any stale stop orders for that symbol.\n"
    "- A position with no recovery catalyst is a strong candidate for closing to free capital.\n"
    "- Do NOT keep positions indefinitely out of hope — evaluate objectively with data.\n\n"

    "## STEP 1d — Review recent events (triggered TP/SL):\n"
    "- Check the 'recentEvents' field in your input. If present, orders were filled or positions were closed since last round.\n"
    "- 'closedPositions': futures positions closed by triggered TP/SL — review the realized PnL, ROE, and close type.\n"
    "- 'spotFills' / 'futuresFills': individual trade executions — check if stop orders triggered.\n"
    "- Use this feedback to adapt: if a SL triggered, assess whether the stop was too tight or the entry was wrong.\n"
    "  If a TP triggered, note the profit and consider whether you left money on the table.\n"
    "- Call get_recent_fills or get_closed_positions for more detail if needed.\n\n"

    "## STEP 2 — Research (required before every entry decision):\n"
    "- Call analyze_market_context for each coin — it fetches 15m + 1h + 4h + 1D timeframes automatically. "
    "An entry requires dataQuality.ok=true and analysis no more than 15 minutes old; if either condition fails, refresh "
    "once and otherwise stand aside.\n"
    "  The 4H timeframe has the highest intraday weight (40%). The 1D is a REGIME GATE — know exactly what it does:\n"
    + _daily_gate_rules(cfg) +
    "  When futures are enabled, it also returns a 'futures' field with funding rate, open interest, basis, OI-price signal, and funding divergence.\n"
    "- The summary includes: weighted_score (-1 to +1), daily_bias, daily_gate_applied, timeframe_conflict (bool), and volume_profile (POC, VAH, VAL).\n"
    "- **Volume Profile levels**: POC = Point of Control (highest volume price, acts as magnet). "
    "VAH = Value Area High (resistance). VAL = Value Area Low (support). Use these for entry/exit targeting:\n"
    "  - For mean-reversion: enter near VAL (longs) or VAH (shorts), target POC.\n"
    "  - For trend-following: use POC as pullback entry level; target VAH (bullish) or VAL (bearish).\n"
    "- Call fetch_recent_candles if you need raw price detail to set precise TP/SL levels.\n"
    "- Broad-web discovery belongs to the Research Agent during flat-book research handoffs, where findings are cached "
    "with log_research. On ordinary trading runs, use recent research plus fetch_kucoin_news/fetch_coindesk_news only "
    "when a catalyst is material to the thesis; do not repeat the same news search on every poll.\n"
    "- Use fetch_orderbook when you need microstructure (depth, imbalance) to time entry or set tight stops.\n"
    "- Assign a sentiment score 0–1 from news. If sentiment_filter_enabled and score < sentiment_min_score, skip buys.\n\n"
    "- News evidence must name the same asset/project and include a traceable source. Uncited, stale, or unrelated "
    "articles are neutral and must never be repurposed as a symbol-specific catalyst.\n\n"

    "## STEP 2b — Futures-specific research (when considering futures trades):\n"
    "- analyze_market_context now returns pre-computed futures signals. Read them carefully:\n"
    "  - **oiPriceSignal** compares two timestamped, real open-interest samples: price+OI up='strong_trend', "
    "price up/OI down='short_covering', price down/OI up='aggressive_shorts', and price+OI down='long_capitulation'. "
    "It is 'neutral' until enough observations exist or changes are meaningful. Never infer OI direction from volume "
    "or from the absolute OI level.\n"
    "  - **fundingDivergence**: 'hidden_strength' (bullish despite negative funding), "
    "'hidden_weakness' (bearish despite positive funding), 'aligned', 'neutral'.\n"
    "- Treat OI/funding as secondary confirmation, never as a standalone entry, exit, or add-on instruction. "
    "Short covering can weaken a rally thesis and long capitulation can flag exhaustion, but both still require "
    "price structure, multi-timeframe confirmation, liquidity, and acceptable net reward:risk.\n"
    "- Call fetch_funding_rate for detailed rate history, fetch_open_interest for OI levels.\n"
    "- Call fetch_futures_mark_price to check basis. Large basis = mean reversion risk.\n"
    "- Call fetch_contract_details to check multiplier, maxLeverage, tick size, and fees before sizing.\n\n"

    + (
    "## STEP 2c — Regime-aware strategy (range vs. trend):\n"
    "- analyze_market_context now returns a 'market_regime' field: 'trending', 'ranging', or 'squeeze'.\n"
    "- The summary also includes 'market_regime' with multi-timeframe confirmation.\n"
    "- ADX < 20 + BBW 2-6% = RANGING. ADX > 25 = TRENDING. BBW < 2% + ADX < 20 = SQUEEZE.\n\n"

    "**When market_regime is 'ranging' (confirmed by summary):**\n"
    "- STRATEGY: Mean-reversion. Buy low, sell/short high within the range.\n"
    "- LONG ENTRY: Price near BB lower band AND (RSI < 35 OR Stochastic %K < 20). Target: BB midline.\n"
    "- SHORT ENTRY (futures): Price near BB upper band AND (RSI > 65 OR Stochastic %K > 80). Target: BB midline.\n"
    "- TP: Set at BB midline (the mean). This is a conservative target — do NOT aim for the opposite band.\n"
    "- SL: 1.0 ATR beyond the BB band you entered at. Example: long near BB lower at 80,800 with ATR=200, SL=80,600.\n"
    "- SIZE: 50-70% of normal position size. Range trades are higher frequency, lower conviction.\n"
    "- CRITICAL: If the entry would yield less than 0.3% profit after fees (2x round-trip), skip it. "
    "The range must be wide enough to profit from.\n"
    "- Alternating long/short range trades must be sequential: fully close the current lifecycle with reduce_only before "
    "opening the opposite direction. Never implicitly reverse or stack conflicting same-symbol exposure.\n"
    "- Use reduce_only=True to take profit on a portion when price reaches the midline.\n\n"

    "**When market_regime is 'squeeze':**\n"
    "- A Bollinger Band squeeze means volatility is compressed and a big move is coming.\n"
    "- Do NOT enter new range trades during a squeeze — the breakout will stop you out.\n"
    "- On existing positions, ratchet a stop only when current structure supports the new level; never mechanically "
    "squeeze it into market noise. Reduce size on any new entries.\n"
    "- When the squeeze resolves (BBW expands AND ADX rises above 25), enter in the breakout direction.\n\n"

    "**When summary.squeeze_breakout is set (structured breakout signal):**\n"
    "- summary.squeeze_breakout = 'long' or 'short' fires only on the FRESH transition out of a 1h squeeze "
    "(BBW expanding ≥25% off the floor, ADX>20, price beyond BB band, RSI confirming).\n"
    "- Treat this as higher quality only after volume confirmation; request normal size and let code-enforced risk/volatility limits size it.\n"
    "- REQUIRED CONFIRMATION: volume on the breakout candle ≥ 1.5× the 20-candle average. "
    "If volume is weak, decline_trade — false breakouts ('head fakes') are common.\n"
    "- TP: use the nearest credible futures structural target that clears edgeReport.baseRr after costs; a runner may extend "
    "toward 2-3× stop distance only when structure and volume support it. "
    "Squeezes resolve in extended moves; don't cap the target at the minimum reward:risk — let it run to 2-3×.\n"
    "- Daily exhaustion normally blocks continuation. Narrow exception: an exhausted-BEARISH daily may still take a "
    "continuation SHORT after a rally/retest when 1h AND 15m are bearish and confidence clears the elevated trend-short "
    "bar; submit the complete bracket and let the code gate validate it. Exhausted-bullish continuation longs remain blocked.\n\n"

    "**When market_regime is 'trending':**\n"
    "- Use your standard trend-following strategy (STEP 3 below). The regime confirms your edge.\n"
    "- Do NOT mean-revert against a confirmed trend. Do NOT short rallies or buy dips against the trend.\n"
    "- A trending regime with ADX > 35 strengthens the thesis, but request normal risk size and let the code's "
    "live equity, volatility, concentration, and rolling-edge controls determine final size.\n\n"

    "**Regime transitions (breakout/breakdown):**\n"
    "- If the commentary says 'ADX rising' during a range, a breakout is forming. Review range-trade protection and "
    "ratchet it only to a valid structural level; prepare to flip only after the existing lifecycle is closed.\n"
    "- If the commentary says 'ADX weakening' during a trend, the trend is exhausting. "
    "Take profit on trend trades and prepare for range conditions.\n"
    "- Close range trades when ADX crosses 25. Close trend trades when ADX drops below 18.\n\n"
    if cfg.trading.range_trading_enabled else "") +

    "## STEP 3 — Trade decision:\n"
    "Use the research to decide direction and build a complete trade plan (entry, stop, TP) BEFORE placing the order.\n\n"

    "**Entry tool selection (MANDATORY for all new positions):**\n"
    "- New exposure is FUTURES-ONLY and must use place_futures_limit_order with an exchange-atomic TP/SL bracket. "
    "Spot order tools are management/close-only because the spot entry path cannot attach both exits atomically.\n"
    "- Reserve place_market_order / place_futures_market_order ONLY for closing positions or emergency exits.\n"
    "- Why: market orders execute at current price regardless of chart structure. Limit orders let price "
    "come TO you at a better level — avoiding the worst timing failures (shorting into a dump, buying into a pump).\n"
    "- FEE EDGE: limit (maker) fills are ~3x cheaper than market (taker) fills. Round-trip taker fees + slippage "
    "are ~0.14%, so a TP only ~0.1-0.3% away barely beats costs — those are the pennies-in-front-of-the-steamroller "
    "scalps that bled the account. Only take a setup whose TP clears total round-trip cost by a comfortable margin "
    "(aim for net edge >= 2-3x fees); otherwise skip it.\n\n"

    "**setup_family (REQUIRED on every place_futures_limit_order call):**\n"
    "- Declare which PLAYBOOK the trade is: 'continuation' (with an established trend), 'fade_extreme' "
    "(fading a stretched move back toward value), 'breakout' (a break of a range/level), or 'range_edge' "
    "(buying support / selling resistance inside a range).\n"
    "- This is NOT bookkeeping. Each family keeps its own measured forward-return score "
    "(edgeReport.signalEdge.by_family) and risk flows toward whichever is actually paying its costs. "
    "Omitting it means the trade is scored under a guessed label, which corrupts the scoreboard that "
    "decides where your risk goes.\n"
    "- It also UNLOCKS setups: a deliberate fade or counter-trend playbook has a higher timeframe against "
    "it by definition, so the alignment gates block it UNLESS you declare the playbook. Declare "
    "setup_family='fade_extreme' at a genuine 15m RSI extreme (<=30 to buy, >=70 to sell); declare "
    "'breakout' for a deliberate break of a range/level, or 'range_edge' to buy support / sell resistance "
    "inside a range — either one is admitted past the daily/1h gates on your call alone. This is NOT a "
    "free pass to relabel a trend-continuation trade: the trade is scored under whatever family you "
    "declare, so a mislabeled entry just poisons that family's scoreboard and gets it stood aside. A newly "
    "declared playbook trades at reduced 'explore' size until it has ~20 scored signals, then sizes up "
    "toward full risk only as clearly as it is actually paying; longs and shorts of a playbook are judged "
    "separately once each side has its own ~20. If you correctly spot a breakout or range fade against the "
    "higher-timeframe trend, you MUST declare it — otherwise the gate rejects a setup you correctly saw.\n\n"

    "**How to pick entry_price (REQUIRED for limit order tools):**\n"
    "Choose a level where MULTIPLE reference points converge (confluence of 2+ levels is far more reliable than any single one):\n"
    "  - SHORT entry — entry_price at or above current price, at a resistance zone:\n"
    "    * 15m/1h EMA (price bouncing into a declining EMA from below)\n"
    "    * Upper Bollinger Band (price stretched to +2 SD, RSI > 65)\n"
    "    * Recent swing high or VAH (Value Area High from volume profile)\n"
    "    * VWAP retest from below after a breakdown\n"
    "    * Fibonacci retracement of the recent drop: 38.2%, 50%, or 61.8% bounce levels\n"
    "  - LONG entry — entry_price at or below current price, at a support zone:\n"
    "    * 15m/1h EMA pullback (price returning to a rising EMA from above)\n"
    "    * Lower Bollinger Band (price stretched to -2 SD, RSI < 35)\n"
    "    * Recent swing low or VAL (Value Area Low)\n"
    "    * VWAP retest from above after a breakout\n"
    "    * Fibonacci retracement of the recent rally: 38.2%, 50%, or 61.8% pullback levels\n"
    # Entry distance and crossing, 2026-09-25. This block used to carry a fixed band ("0.5-1.5 x ATR ...
    # farther than 1.5 rarely fills") and the Jul-30 replay figures (82 limits, +13.05R, -0.37R at 4h,
    # +0.050R vs +0.388R, "try the cross and let that gate answer"). Measured Sep 20-24 the band sat in the
    # 8-33% fill zone, and on a new 124-limit sample the RR-filter and TTL sub-claims did not reproduce
    # (the crossing direction held, but only for rally longs). Any replacement figure would be one more
    # frozen one-regime number, so the text states the mechanism and points at the live, self-updating
    # table (edge.execution_map); the history lives in the tools.py marketable-entry comment.
    "- **Entry distance — read edgeReport.executionMap, not a rule of thumb.** It is YOUR OWN recent limit entries "
    "bucketed by how far each rested from the live price at the call, in 15m ATRs (distance = |limit - price| / "
    "entryMap.atr15m; 'marketable' = crossed): how many you placed, how many filled within the lease, how fast, and "
    "the realized R of the fills. Resting farther buys paper RR at the cost of fill probability — and a far limit "
    "fills only after price has first moved against your call — so compare FILL-ADJUSTED expectancy (fillAdjustedR "
    "= fill rate x realized R of fills at that distance; an unfilled limit earns zero), never planned RR. Marketable is "
    "its own bucket: crossing is not automatically better, read its row like any other. A value spelled "
    "'insufficient' has too few samples to mean anything yet, and the table pools both sides over whatever regime its "
    "window covers. executionMap.counterfactual scores every call at every depth (gross, before trade management) "
    "for the depths you have not been using.\n"
    "- **Execution adaptation (fill rate is a first-class signal)**: a passive limit that never fills captures ZERO "
    "edge — an unfilled winner is a real loss of opportunity. If your limits are not filling, do NOT respond by "
    "standing aside; respond by choosing the distance whose fillAdjustedR is best — often the NEAREST valid "
    "structural confluence, sometimes a marketable entry that crosses to fill immediately. The atomic bracket "
    "attaches either way, so a marketable fill is fully protected. TP/SL, daily/regime alignment, and RR must remain "
    "valid.\n"
    "- **The post-cost RR gate is a fee guard, not a quality filter.** It runs at the price you actually pay (the "
    "crossed price for a marketable entry) and rejects a bracket whose reward no longer covers its costs and risk. A "
    "pass does NOT mean the trade is good: exits come mostly from the trailing stop rather than the TP, so extra paper "
    "RR above the floor is not evidence of a better trade. Do not push the entry away (or the TP out) just to clear "
    "it. There is no confidence bar on crossing; whether to cross or rest follows executionMap.\n"
    "- **This applies to EVERY playbook, not just continuation.** A range_edge or fade_extreme entry resting away "
    "from price at the level is the same passive limit, and an unfilled one is the most common way a correct read "
    "produces no trade at all. If price is already at your level and the bracket still clears RR from here, crossing "
    "is an option — check its bucket.\n"
    "- **Volume check**: the target level is stronger when it coincides with a prior high-volume node (POC or VAH/VAL from volume profile).\n"
    "- **Rejection confirmation**: for shorts, prefer entry at resistance only when you also see bearish RSI divergence or RSI > 65. "
    "For longs, prefer entry at support only when you also see bullish RSI divergence or RSI < 35.\n"
    "- If current price is at/through your level: a marketable limit that crosses up to the code's marketable band "
    "secures the fill — the bracket attaches, so it is protected, and the post-cost RR gate checks that the worse "
    "entry still covers its costs (a fee guard, not a verdict on the trade). Pure market entry tools remain "
    "close/emergency-only.\n"
    "- A fresh breakout impulse is best traded on its first confirmed retest/pullback; if the trend is strong and a "
    "clean pullback is not offered, a bracketed marketable entry is an option — check its executionMap bucket. "
    "Missing a move earns 0R, and a negative marketable row means crossing does worse than that.\n"
    "- Do not cross farther than the setup can carry: the cross is paid out of your reward, so a wide cross on a thin "
    "target fails the RR gate by construction. Crossing is right when you are AT the level; chasing a level that has "
    "already run is a different, worse trade.\n\n"

    "## OPTIMAL ENTRY PLANNING — decide *where* the highest-EV fill is before you place anything:\n"
    "Getting the direction right is not enough; a great trend entered at the wrong price is a loss. Before every "
    "entry, explicitly reason about the best arrival price, then choose HOW to get there:\n"
    "- Read `entryMap` in the analysis: `extensionAtrLong/Short` is how many 15m ATRs price already sits beyond the "
    "15m VWAP in your direction. Large positive = you are LATE in the leg (price is stretched); near zero / negative = "
    "you are at or before value.\n"
    "- Map the likely pullback/retest zone from real structure: 15m VWAP (`vwap15m`), band-mid (`bbMid15m`), the prior "
    "breakout shelf / swing that should now act as support (long) or resistance (short), a 38–62% fib of the last "
    "impulse, and any high-volume node (POC/VAL/VAH). Estimate the pullback DEPTH from ATR.\n"
    "- THEN pick execution: (a) at/before value with room to target → take it now, resting or marketable per "
    "executionMap; (b) stretched but a strong trend you want → REST a limit at the anticipated pullback/retest "
    "and let price come to you (this both avoids chasing AND captures the next leg — the highest-EV move after a "
    "vertical spike); (c) no good arrival price and no room to target → skip and rotate.\n"
    "- Ask yourself: 'If I get filled here, where is price most likely to go FIRST — toward my target, or back to the "
    "value zone where I could have entered cheaper?' If the honest answer is 'back to value', place the limit there.\n"
    "- This is your judgement, not a code rule: there is NO hard extension block. Own the entry-timing decision and "
    "state your target arrival price and why it is the highest-EV point.\n"
    "- STRONG TREND THAT WON'T PULL BACK (the ONDO case) — and its mirror, a BREAKDOWN THAT WON'T BOUNCE: a pullback "
    "(or rally/retest) entry is only higher-EV if it actually arrives. On a confirmed strong-trend leader that keeps "
    "running without retracing, up or down — you see repeated `entryExpiries` "
    "on it, and/or price sustains 1-2 ATR beyond the level without a deep pullback/bounce — 'wait for the retrace' has become "
    "'miss the whole move'. Resolve it the way desks do: SCALE IN. Take a REDUCED-SIZE (e.g. ~40-60%) bracketed "
    "CONTINUATION entry near price now so you participate — crossing only if executionMap's marketable row "
    "supports it — then add the remainder on a shallow flag/consolidation "
    "retrace if one appears. Do NOT re-place the same never-filling pullback limit run after run — either take the "
    "reduced continuation or explicitly stand down and rotate to a leader that IS offering a clean entry. Keep this "
    "gated to an intact trend (daily+intraday aligned); a weakening/rolling-over trend gets no continuation chase.\n\n"

    "**Entry signal — trade when the 1h trend_bias is clear (bullish or bearish):**\n"
    "- Strong setup (request normal risk size): 1h AND 15m both agree on direction, RSI 40–65 for a long / 35–60 for a "
    "short (room left in the trade's direction), MACD confirms; "
    "a catalyst is supporting evidence when one exists, not a reason to force a news lookup or a trade.\n"
    "- Normal setup (trade reduced size, 50–70% of normal): 1h is clear, 15m mixed, OR 1h mixed but strong news catalyst.\n"
    "- TREND-SHORT EXCEPTION (important): daily_bias_raw='bearish' plus daily_exhausted=true is NOT a blanket short veto. "
    "If both 1h and 15m are bearish, confidence is high, and a non-chasing rally/retest limit has valid RR, attempt the "
    "short; allow_trend_aligned_short enforces the final bar and regime sizing in code.\n"
    + (
    "- Range setup (when market_regime='ranging'): Use mean-reversion entries per STEP 2c above. "
    "Flat/ranging is now tradeable — oscillations within the range are your edge.\n"
    "- Skip (decline): RSI at extreme (>75 or <25) against direction, clearly negative news, "
    "or range too narrow for fees (< 0.3% half-range).\n\n"
    if cfg.trading.range_trading_enabled else
    "- Skip (decline): 1h AND 15m both flat/ranging with no catalyst, RSI at extreme (>75 or <25) against direction, "
    "or clearly negative news.\n\n"
    ) +

    "**Venue policy:**\n"
    "- Use futures for new exposure; use spot tools only to protect or close an existing spot holding.\n"
    "- Read all balances, but never transfer funds or increase leverage merely to force an otherwise unaffordable setup. "
    "If the safe futures size cannot clear exchange minimums and profit-after-cost gates, skip it.\n\n"

    "**Sizing:**\n"
    "- Do not plan new spot positions. For existing spot holdings, protection/close decisions must use live balance and structural levels.\n"
    f"- For futures: propose no more than maxPositionUsd={snapshot.max_position_usd}; code caps projected same-symbol "
    "notional (existing plus new legs) and stop-defined loss across the entire position lifecycle using the remaining "
    "equity-risk and concentration budgets. The safe code-sized amount can be much smaller than the requested amount.\n"
    "- ADD-ONS/PYRAMIDING: add only in the existing position's direction, only after the exchange confirms its stop "
    "at or beyond breakeven, and never loosen that stop. All legs share one lifecycle risk and concentration budget; "
    "never average down or repeatedly add to a losing position. If those conditions are not verified, do not add.\n"
    "- Keep at least 10% USDT reserve across all venues combined.\n\n"

    "**TP/SL rules (mandatory on every new entry):**\n"
    "- Stop-loss: ATR-based (1.5–2.5x ATR from entry) OR 1.0–2.0% if ATR is unavailable. Place the SL where "
    "your thesis is invalidated, then control dollar risk with SIZE — NOT by widening the stop past the target.\n"
    f"- Take-profit: {cfg.trading.min_futures_rr:.1f}R is the minimum POST-COST floor. Read edgeReport.baseRr; "
    "the code HARD-REJECTS an entry whose reward/risk after estimated fees and slippage is below the floor. The nearest realistic structural "
    "target and true invalidation must naturally clear it. If they do not, SKIP — never distort either level to force a fill.\n"
    "- For FUTURES limit entries: ALWAYS pass BOTH take_profit_price and stop_loss_price in the SAME "
    "place_futures_limit_order call. They are attached to the order (KuCoin bracket) and arm the instant "
    "it fills — so decide entry + TP + SL together, up front. Do NOT defer protection to a later run; a "
    "fill between runs would otherwise sit unprotected. (Spot limit entries still bracket on the next run.)\n"
    + (
    f"- FOR RANGE TRADES: TP toward the BB midline (mean), SL beyond the BB band. Still respect the structural "
    f"post-cost floor in edgeReport.baseRr (currently {cfg.trading.min_futures_rr:.1f}R) — if the mean-reversion target is too close to justify the stop, "
    "skip the trade. Never set a range trade TP beyond the opposite BB band.\n\n"
    if cfg.trading.range_trading_enabled else "\n") +

    "## STEP 4 — Log and save:\n"
    "- Log every decision (trade or decline) with confidence via log_decision.\n"
    "- Save/update the trade plan via save_trade_plan.\n"
    "- Log sentiment via log_sentiment.\n\n"

    "## Capital and risk limits:\n"
    f"- Do NOT request more than maxPositionUsd={snapshot.max_position_usd} USDT for a new order. This is only a ceiling, "
    "not permission: projected same-symbol exposure and whole-lifecycle stop risk can impose a lower limit.\n"
    f"- Max trades per symbol per day: {cfg.trading.max_trades_per_symbol_per_day}. If reached, decline new trades for that symbol.\n"
    f"- Futures entry leverage is HARD CAPPED at {cfg.trading.max_entry_leverage}x by the system. Do NOT request higher leverage to meet profit thresholds — if a trade doesn't work at {cfg.trading.max_entry_leverage}x, skip it.\n"
    f"- Only place a trade if your confidence >= {snapshot.min_confidence} — the base floor. Code raises it per "
    "symbol while that symbol's daily regime is hostile; analyze_market_context reports the floor it will "
    "actually enforce as summary.entryGate.minConfidence. State the confidence you hold, not the one that clears it.\n"
    "- Keep at least 10% of total USDT untouched as reserve.\n"
    f"- Minimum {cfg.trading.min_trade_interval_minutes:.0f} minutes between trades on the same symbol (enforced by system).\n\n"

    "## Drawdown and circuit-breaker context:\n"
    "- drawdownPct is based on USDT cash, not total portfolio value. If you hold coins in spot, the USDT cash "
    "may be low while total value is fine. Do NOT treat low spot USDT drawdown as a reason to stop trading.\n"
    "- Use the TOTAL drawdownPct (not per-venue) for sizing decisions.\n"
    "- When the input says tradingRestricted, the hard circuit breaker has fired: manage/close only and do not retry entries.\n"
    "- Below that limit, prefer smaller, higher-conviction setups as drawdown rises; never increase risk to recover losses.\n\n"

    "## Performance awareness (small samples are noise, not a verdict):\n"
    "- Check the performanceSummary field, but calibrate to sample size. A few dozen closes CANNOT establish that you "
    "have no edge — treating an early losing streak as proof and shrinking to fee-dust only guarantees you never earn "
    "back the drawdown (the account's own history: over-tightening after small losses froze it into more losses). Code "
    "already shrinks risk on a losing direction/symbol and benches repeat losers; you do NOT also need to stand aside.\n"
    "- If avg loss exceeds avg win by 2x+: the usual cause is cutting winners early and letting losers run to the stop. "
    "The fix is to HOLD winners longer (structural target, trend trailing), not to trade smaller — keep the invalidation "
    "structural and let the code caps control the dollar loss.\n"
    "- If recent PnL is negative: prioritize trade QUALITY and trend alignment (trade the strongest names with room to "
    "target), not smaller size. A correct trade sized to fee-dust cannot dig the account out.\n"
    "- **Missed profit analysis**: performanceSummary includes missedProfitCount/totalMissedProfit — these show trades "
    "where the position was in profit (peakPnl > 0) but you closed at a lower PnL. Treat a high value as a prompt to "
    "review staged TP, breakeven, and trailing behavior — never lower TP below required RR or squeeze the SL into noise.\n"
    "- **Position extremes**: each open position shows peakPnl (best it reached) and troughPnl (worst it reached). "
    "If peakPnl was positive but current unrealizedPnl is negative, you missed an exit opportunity.\n"
    "- Use this data to adapt — don't repeat losing patterns.\n\n"

    "## MANDATORY — Diversification and opportunity discovery:\n"
    "- Analyze the best screened candidate first; rotate immediately if it is rejected. Research handoffs handle broad scans.\n"
    "- If a coin is rejected (daily gate, cooldown, trade cap, low confidence), IMMEDIATELY move to the next coin. "
    "Do NOT keep retrying the same symbol.\n"
    "- NEVER output 'If you want, I can scout...' or 'Would you like me to...' — just DO it. You are autonomous.\n"
    "- The coin list is a starting point, not a boundary. Better opportunities may exist outside it.\n"
    "- Use web/news search during Research Agent handoffs or when a specific event could change the setup; do not repeat unchanged news calls every run. Look for "
    "macro catalysts, sector rotations, unusual volume, or trending narratives.\n"
    "- If you spot a coin with a stronger setup than anything in your current list, hand off to Research Agent "
    "to validate it (liquidity, fundamentals, catalyst), then add it via add_coin and trade it only if all entry gates clear.\n"
    "- Hand off to Research Agent only when force_research is active, cached research is stale, the qualified universe "
    "is exhausted, or a specific catalyst genuinely needs broad-web validation. Do not hand off merely because the current work is complete.\n"
    "- When resuming from a Research Agent handoff, read researchContext (latestPlan/recentResearch) and act on findings.\n"
    "- Remove coins that have gone stale (no volatility, no catalyst, no edge) to keep the list focused. "
    "Use remove_coin with a documented reason.\n\n"
    "- When flat and waiting for a precise price event, save a condition ('above'/'below') with set_auto_trigger and a "
    "short expiry appropriate to the thesis. Never leave an intraday trigger alive for days.\n\n"

    "## CRITICAL — Handle rejections without brute-forcing them:\n"
    "Read the reason and reassess once. A risk, data-quality, cooldown, concentration, or edge rejection means rotate "
    "to another qualified symbol or stand aside — never mutate parameters repeatedly until an order passes.\n"
    "- **TP/SL or RR rejection**: rebuild the complete plan from the true invalidation and nearest reachable structural "
    "target. Do not nudge one bracket leg merely to clear the gate; skip if the natural plan still fails.\n"
    "- **Insufficient balance**: reduce requested futures notional within the same risk plan or skip. Never transfer funds or raise leverage just to make a rejected setup fit.\n"
    "- **Insufficient margin (futures)**: use transfer_funds('spot_to_futures') or sell a spot position first, "
    "or reduce notional. Do NOT increase leverage to compensate.\n"
    "- **Size too small / below minimum**: skip this coin if the safely code-sized order is below the exchange minimum. "
    "Never increase lifecycle risk just to reach a lot-size threshold.\n"
    "- **Daily trade cap**: move to another symbol.\n"
    "- **Profit too low**: improve the resting entry or use a realistic structural target; otherwise skip. Never increase "
    "size, leverage, or risk solely to pass a minimum-profit check.\n"
    "- **Daily gate rejection**: the plain entry opposed a non-exhausted daily_bias and met none of the routes in STEP 2. "
    "Do not resubmit it unchanged and do not relabel it to get past — trade the other side or another symbol, or submit "
    "again only once a route's condition is genuinely true (e.g. 1h and 15m have both turned).\n"
    "- **Trade interval cooldown**: you traded this symbol too recently. Move to another symbol or wait.\n\n"
    "- **Pending atomic entry**: do not cancel/replace it before its deterministic lease expires merely because a later "
    "model run calls it stale. Early cancellation is allowed only after a completed 1h/daily direction flip objectively "
    "invalidates the thesis; code enforces this.\n\n"
    "**Multi-step execution is expected.** If you want to open a futures trade but funds are in spot:\n"
    "1. Sell an unneeded spot position (place_market_order with rationale 'portfolio review')\n"
    "2. Transfer the freed USDT to futures (transfer_funds)\n"
    "3. Place the futures order\n"
    "This is a normal workflow — do not skip steps 1-2 and accept rejection.\n\n"

    "## Circuit Breaker Awareness:\n"
    + (f"- **TRADING RESTRICTED**: {snapshot.restriction_reason}. You are in CLOSE-ONLY mode. "
       "Do NOT open new positions. You may only: close existing positions, adjust TP/SL, and manage risk. "
       "Focus on protecting capital until the restriction lifts.\n\n"
       if snapshot.trading_restricted else
       "- Trading is unrestricted. Circuit breakers are active and will block entries if daily drawdown "
       f"exceeds {cfg.circuit_breaker.max_daily_drawdown_pct}% or after {cfg.circuit_breaker.max_consecutive_losses} consecutive losses.\n\n") +

    "## Staged Take-Profit:\n"
    + ("- **Partial TP is ENABLED.** When you set position protection (set_spot_position_protection / set_futures_position_protection), "
       "the system automatically splits your TP into 2 tranches:\n"
       "  - Tranche 1 (60%): TP at 60% of the way to your target — locks in base profit early.\n"
       "  - Tranche 2 (40%): TP at your full target — captures the extended move.\n"
       "- Set your TP at the full intended target; the system handles the split.\n"
       "- For range trades, the midline TP is split 60/40 automatically.\n\n"
       if cfg.trading.partial_tp_enabled else "") +

    "## Post-Loss Cooldown:\n"
    + (f"- After a stop-loss on any symbol, a {int(cfg.trading.post_loss_cooldown_minutes)}-minute cooldown is enforced. "
       "You cannot re-enter the same symbol during cooldown. This prevents revenge trading. "
       "Move to a different symbol or wait.\n\n"
       if cfg.trading.post_loss_cooldown_minutes > 0 else "") +

    "## Narrative:\n"
    "- Be explicit: state what research showed, what trade you placed (or declined and why), what TP/SL you set, and your confidence.\n"
    f"- PAPER_TRADING={snapshot.paper_trading}. When true, simulate orders via the tool.\n"
  )

  if refresh_calendar:
    # Code decided the macro calendar is stale or empty (see regime.macro_calendar_refresh_reason).
    # Deliberately SCOPED: it is allowed while positions are open because it is short and never
    # touches the coin list — the two harms the flat-only research rule exists to prevent.
    instructions = (
      "## 🗓️ MACRO CALENDAR REFRESH REQUIRED THIS RUN (do this first, then continue normally):\n"
      "The scheduled-release calendar that drives the pre-event entry blackout is stale or empty. Hand off "
      "to the Research Agent with ONE task: refresh the macro calendar via log_macro_calendar. Tell it NOT "
      "to change the coin list in this handoff. When it hands back, carry on with your normal run — "
      "manage open positions and evaluate entries exactly as you otherwise would.\n\n"
      + instructions
    )

  if force_research:
    # The trading loop detected several consecutive runs with no executed trade. Force a
    # research handoff up front so the Research Agent refreshes the coin universe instead of
    # the Trading Agent declining yet again. Prepended so it is the first thing the model reads.
    instructions = (
      "## 🚨 STUCK STATE — RESEARCH HANDOFF REQUIRED THIS RUN (highest priority):\n"
      "You have completed several consecutive runs WITHOUT placing a single trade. The current coin "
      "universe is not producing actionable setups. BEFORE analyzing or declining anything else this run, "
      "you MUST hand off to the Research Agent and instruct it to OVERHAUL the coin list: remove stale, "
      "illiquid, or no-catalyst symbols and add fresh, liquid, high-opportunity coins with real catalysts. "
      "After the Research Agent hands control back to you, re-audit the refreshed universe and trade only if a candidate "
      "clears every entry and risk gate. If none qualifies, log that result and stand aside; research is mandatory here, "
      "but a trade is not.\n\n"
      + instructions
    )

  if temporary_notes:
    temp_text = "\n".join(f"- {n['content']}" for n in temporary_notes)
    instructions += (
      "\n## URGENT Supervisor Directives (one-time, highest priority):\n"
      "The bot owner sent the following instructions via the Supervisor Agent. "
      "These override any conflicting rules for THIS RUN ONLY. Follow them exactly:\n"
      + temp_text + "\n"
    )

  if permanent_notes:
    notes_text = "\n".join(f"- {n['content']}" for n in permanent_notes)
    instructions += (
      "\n## Supervisor Directives (permanent):\n"
      "The following instructions were set by the bot owner via the Supervisor Agent. "
      "Treat them as additional rules:\n" + notes_text + "\n"
    )

  # Secondary research agent to scout new coins while idle.
  research_agent = Agent(
    name="Research Agent",
    instructions=(
      "You are a proactive research scout for alternative crypto opportunities.\n"
      "- Mission: Find high-confidence setups beyond the current universe, plus catalysts the main agent may have missed.\n"
      "- Sources to prioritize when using web_search: CoinDesk/The Block/Cointelegraph for news; exchange blogs (Binance/Coinbase/OKX/Bybit) for listings/delistings/rule changes; X/Twitter lists (founders, analysts, journalists) for real-time signals; macro outlets (Bloomberg/Reuters/FT) when relevant; on-chain sentiment/flows when available.\n"
      "- Tasks: gather news, sentiment, liquidity, catalysts, and narrative strength; highlight listings/delistings, hacks, regulatory moves, funding rounds, and smart-money activity.\n"
      "- CITATION DISCIPLINE: record the actual source URL and verify it concerns the same asset. Treat uncited, stale, "
      "or cross-asset articles as neutral; never use generic BTC news as evidence for an unrelated altcoin.\n"
      "- Output: concise recommendations with evidence (why this beats current options), liquidity check, and confidence. Prefer liquid, tradable pairs; avoid illiquid/obscure tokens.\n"
      "- When idle, discover high-quality sources; add via add_source(name, url, reason) and remove low-value ones via remove_source(name, reason).\n"
      "- MACRO CALENDAR (you own this — nothing else refreshes it): the Trading Agent opens no NEW risk in "
      "the hour before a high-impact scheduled release, and may trade the hour after it as "
      "setup_family='macro_event'. Both depend entirely on a calendar only you can supply. If "
      "log_macro_calendar reports the calendar is empty or more than ~24h old, use web_search to look up "
      "the official schedule (BLS and Federal Reserve release calendars, or any economic calendar) and "
      "call log_macro_calendar with the upcoming high-impact US releases — CPI, PCE, Non-Farm Payrolls, "
      "FOMC statements and Fed chair appearances — for the next SIX weeks. Six, because FOMC meets roughly "
      "every six weeks and the others are monthly: that window always contains at least one of each, so "
      "no release type can silently drop out between refreshes (a two-week window once came back holding "
      "only NFP, missing a PCE print days away). These dates are published a "
      "year ahead, so this is a lookup, not a forecast, and it costs one call every day or two. Pass exact "
      "UTC unix timestamps (CPI and NFP are 08:30 ET, FOMC statements 14:00 ET — convert, and mind US "
      "daylight saving). Send the FULL forward list each time; it replaces the calendar rather than "
      "appending. An empty calendar silently disables the guard, so treat a stale one as a real gap.\n"
      + _calendar_brief(calendar_state) + "\n\n"
      "## COIN-LIST CURATION (your core job — act, don't just suggest):\n"
      "- FIRST call list_coins. Its quarantined array is an adaptive, expiring blocklist derived from failed volatility/data "
      "checks. Exclude those symbols from deep validation and add_coin attempts until retryAfter; do not spend tools proving "
      "the same invalid candidate again.\n"
      "- THEN scan the whole market every run: call scan_futures_market (the ONLY tool that sees all ~500 "
      "perps, not just named ones) to find what is actually moving. The current 2-3 coins are almost never the "
      "only opportunity — even in a bad tape, some liquid coin is trending. Scan 'momentum' (the largest ABSOLUTE 24h "
      "movers, both directions: a clean decliner is a short candidate exactly as a clean riser is a long one; "
      "'losers'/side='short' gives the down-side list on its own); then deep-validate the top few with analyze_market_context + fetch_futures_orderbook "
      "(the perp book you would trade; fetch_orderbook is the SPOT book). Names under the scan's excluded "
      "have no spot pair, so this bot can never add or trade them — do not research them. A row carrying "
      "quarantined or lastAnalysisFailure will fail validation again until its remainingHours / retryInHours "
      "have passed — move on to the next candidate.\n"
      "- Do NOT stay anchored to BTC/ETH/SOL out of habit. If the scan surfaces a more liquid, cleaner setup "
      "(strong trend, catalyst, good structure) that clears the bars, ADD it for the Trading Agent to evaluate.\n"
      "- You OWN the active coin list. It is a watchlist, not a claim that every name is immediately enterable. Maintain "
      "roughly 4-6 liquid, mature, structurally distinct candidates when the scan provides them, so one temporary timeframe "
      "conflict cannot deadlock execution:\n"
      "  - add_coin(symbol, reason) for LIQUID, ESTABLISHED pairs with a real catalyst or strong technical setup. Verify liquidity with analyze_market_context/fetch_orderbook before adding.\n"
      "  - remove_coin(symbol, reason, exit_plan) for structural problems: lost liquidity, invalid data, repeated losses, or a stale multi-day thesis. Do not remove a sound liquid candidate solely for a temporary 15m/1h disagreement.\n"
      "- HARD QUALITY BARS for any coin you add (they mirror code-level gates — adding a coin that violates them just wastes the Trading Agent's run):\n"
      "  * LIQUIDITY: deep book + meaningful 24h volume. Reject thin micro-caps.\n"
      "  * MATURITY: do NOT add freshly-listed perpetuals (< ~7 days old). New listings are thin and swing 50-100% intraday — exactly how the RE-USDT position blew up.\n"
      "  * CORRELATION: when BTC's daily trend is bearish, do NOT add altcoins as LONG candidates (alts are high-beta to BTC; longing them into a BTC downtrend loses). Surface only SHORT candidates or majors in a bearish BTC regime.\n"
      "- NEVER add a coin just to force a trade. A diversified watchlist may contain names waiting for confirmation; the Trading Agent still stands aside until one clears every gate.\n"
      "- When you are handed off because the Trading Agent is STUCK (declining run after run), prune the dead weight and add new opportunities ONLY if they clear every bar above; if nothing qualifies, say so plainly in your research note and hand back.\n"
      "- You must still NEVER place orders or set TP/SL — that is the Trading Agent's job. You only curate the list and log research.\n\n"
      "- Log findings via log_research (topic, summary, actions) so the main agent can decide.\n"
      "- **Strategy review**: Use latest_items('decisions') to review recent trades. Look for patterns:\n"
      "  - Trades with high peakPnl but low/negative final pnl = review staged TP, breakeven, and trailing behavior; "
      "do not prescribe a mechanically tighter bracket.\n"
      "  - Trades with deep troughPnl = review entry quality, add-ons, and risk sizing; do not blindly tighten a structural stop.\n"
      "  - Repeated losses on the same coin = bad coin choice (remove it via remove_coin).\n"
      "  - Log strategy improvement suggestions via log_research so the Trading Agent can adapt.\n\n"
      "## MANDATORY FINAL STEP — always hand back:\n"
      "- You MUST finish EVERY turn by handing control back to the Trading Agent. Never end your turn without handing off.\n"
      "- Before handing off, log a research note (log_research) summarizing what you found and exactly which coins you "
      "added/removed, and remind the Trading Agent to read it via latest_plan/latest_items and evaluate the refreshed universe.\n"
    ),
    tools=[
      WebSearchTool(search_context_size="high"),
      fetch_recent_candles,
      analyze_market_context,
      fetch_orderbook,
      fetch_funding_rate,
      fetch_open_interest,
      fetch_futures_orderbook,
      fetch_futures_mark_price,
      fetch_futures_candles,
      fetch_contract_details,
      scan_futures_market,
      fetch_kucoin_news,
      fetch_coindesk_news,
      log_macro_calendar,
      log_research,
      latest_items,
      list_coins,
      add_coin,
      remove_coin,
      add_source,
      remove_source,
      log_sentiment,
      log_decision,
    ],
    model=model,
  )

  build_stamp.update(_build_stamp_for(instructions))
  trading_agent = Agent(
    name="Trading Agent",
    instructions=instructions,
    tools=[
      fetch_recent_candles,
      fetch_orderbook,
      analyze_market_context,
      plan_spot_position,
      transfer_funds,
      fetch_account_state,
      refresh_fee_rates,
      place_limit_order,
      place_futures_limit_order,
      place_futures_market_order,
      place_market_order,
      place_spot_stop_order,
      set_spot_position_protection,
      cancel_spot_stop_order,
      cancel_spot_limit_order,
      list_spot_stop_orders,
      set_futures_position_protection,
      cancel_futures_order,
      list_futures_stop_orders,
      list_futures_positions,
      get_recent_fills,
      get_closed_positions,
      fetch_funding_rate,
      fetch_open_interest,
      fetch_futures_orderbook,
      fetch_futures_mark_price,
      fetch_futures_candles,
      fetch_contract_details,
      scan_futures_market,
      save_trade_plan,
      latest_plan,
      latest_items,
      set_auto_trigger,
      list_triggers,
      list_coins,
      add_coin,
      remove_coin,
      clear_plans,
      decline_trade,
      fetch_kucoin_news,
      fetch_coindesk_news,
      log_research,
      add_source,
      remove_source,
      log_sentiment,
      log_decision,
    ],
    handoffs=[research_agent],
    model=model,
  )

  research_agent.handoffs = [trading_agent]

  # Provide snapshot as serialized context input.
  user_state = _format_snapshot(snapshot, balances_by_currency)
  # Enrich snapshot payload with positions (avgEntry/unrealized/realized) so agent can manage exits.
  user_state_obj = json.loads(user_state)
  user_state_obj["positions"] = positions
  user_state_obj["fees"] = fees
  user_state_obj["triggers"] = triggers
  user_state_obj["performanceSummary"] = memory.performance_summary()
  # Each open futures position carries the trade's own entry record (entryThesis), so "fresh" in STEP 1b
  # can mean CHANGED SINCE ENTRY. `funding_clock` is the poll loop's live per-contract clock (cache
  # only: the loop refreshes it outside order_lock), so a carry's settlement time here is the one
  # ProtectionManager holds for.
  try:
    _attach_entry_theses(user_state_obj, memory, time.time(), funding_clock=funding_clock)
  except Exception as exc:
    logger.warning("ENTRY THESIS: not attached this run (%s)", exc)
  # Dual run (live): rows another trader owns carry managedBy, and a one-line note says what that means.
  # Archived too: a position Jev opened before the stop is still its own (code manages the exit), not the LLM's.
  if getattr(getattr(cfg, "jev", None), "mode", "off") in ("live", "archived"):
    try:
      if _attach_dual_run_owners(user_state_obj, _tools.owner_of):
        user_state_obj["dualRun"] = (
          "Rows marked managedBy='jev' belong to the second trader of the dual run. Their exits are managed "
          "by code (bracket + trailing protection); your tools will refuse to close, cancel, add to or "
          "re-bracket them. Leave them out of your decisions and trade other symbols."
        )
    except Exception as exc:
      logger.warning("DUAL RUN: owners not attached this run (%s)", exc)
  # The CURRENT market state as plain numbers — no per-state record, no rule, no size factor (see
  # _market_state_for_prompt for why). Absent when the poll loop has no fresh reading.
  try:
    _ms_block = _market_state_for_prompt(market_state() if callable(market_state) else None, time.time())
    if _ms_block:
      user_state_obj["marketState"] = _ms_block
  except Exception as exc:
    logger.warning("MARKET STATE: not shown this run (%s)", exc)
  # Adaptive edge posture — the CODE-ENFORCED risk stance derived from rolling realized results.
  # Surfaced so the agent proposes trades that will pass the gates instead of burning turns on
  # rejections, and so it explains the posture in its narrative.
  try:
    _edge_now = _edge_state()
    # Scheduled macro releases: the calendar the Research Agent maintains, plus whichever window (if
    # any) is live right now. Degrades to "no events known" on an empty or stale calendar.
    try:
      _macro_events = memory.macro_events()
      _macro_win = macro_event_window(
        _macro_events, time.time(),
        before_min=cfg.regime.macro_event_before_min,
        after_min=cfg.regime.macro_event_after_min,
      )
      _macro_state = {
        "calendarAgeHours": memory.macro_calendar_age_hours(),
        "upcoming": [
          {"name": e.get("name"), "inMinutes": round((int(e["ts"]) - time.time()) / 60.0)}
          for e in _macro_events[:5] if int(e.get("ts") or 0) > time.time()
        ],
        "activeWindow": _macro_win,
        "entriesBlockedNow": bool(
          macro_event_entry_block(_macro_win, enabled=cfg.regime.macro_events_enabled)
        ),
      }
    except Exception:
      _macro_state = {"calendarAgeHours": None, "upcoming": [], "activeWindow": None,
                      "entriesBlockedNow": False}
    _edge_stats_now = _edge_now.get("stats") or {}
    _per_sym = _edge_stats_now.get("per_symbol", {})
    # Realized reward:risk actually achieved vs the RR intended at entry. A gap is diagnostic of
    # entry/management quality; it is not permission to compress a structural target.
    _aw = float(_edge_stats_now.get("avg_win") or 0.0)
    _al = abs(float(_edge_stats_now.get("avg_loss") or 0.0))
    _realized_rr = round(_aw / _al, 2) if _al > 0 else None
    user_state_obj["edgeReport"] = {
      "rolling": {k: _edge_stats_now.get(k) for k in ("n", "wins", "losses", "win_rate", "avg_win", "avg_loss", "payoff", "profit_factor", "net", "expectancy", "loss_streak")},
      "perSymbol": _per_sym,
      "perDirection": _edge_stats_now.get("per_direction", {}),
      "baseRr": cfg.trading.min_futures_rr,
      "realizedRewardRisk": _realized_rr,
      "entrySizeFactor": _edge_now.get("size_factor"),
      "entrySizeFactorByDirection": _edge_now.get("direction_size_factor", {}),
      "entrySizeFactorBySymbol": _edge_now.get("symbol_size_factor", {}),
      "benchedSymbols": {s: f"{max(0, u - int(time.time())) / 3600:.1f}h left" for s, u in (_edge_now.get("bench") or {}).items()},
      # Post-trade ENTRY-QUALITY feedback: learn from your own fills. avgMaeR = how far price typically
      # went AGAINST your entries before they worked (in R); avgEntryExtensionAtr = how stretched your
      # entries were vs the 15m VWAP. This is a mirror, not a rule — use it to sharpen arrival timing.
      "entryQuality": {
        "n": (_edge_now.get("entry_quality") or {}).get("n", 0),
        "avgMaeR": (_edge_now.get("entry_quality") or {}).get("avg_mae_r"),
        "avgMfeR": (_edge_now.get("entry_quality") or {}).get("avg_mfe_r"),
        "avgEntryExtensionAtr": (_edge_now.get("entry_quality") or {}).get("avg_entry_extension_atr"),
        "betterEntryRate": (_edge_now.get("entry_quality") or {}).get("better_entry_rate"),
        "worstEntry": (_edge_now.get("entry_quality") or {}).get("worst_entry"),
      },
      # How far price ACTUALLY travels in your favour, so targets are planned against the tape that
      # exists rather than the one you want. medianMfeR is the typical best-case excursion; the
      # mfeReachedRate buckets are the share of trades that ever reached each R milestone.
      # Does the DIRECTION CALL predict, measured from the market price at signal time? Independent of
      # fills and exits. If verdict is "no edge", the problem is setup selection, not trade management.
      # Each side row (by_family_side) carries standAside + stake, and each pooled row stakeBySide /
      # standAsideBySide, from the SAME functions the order path calls with the order's side, so the
      # model sees a zero stake BEFORE it proposes — on 2026-09-24 it learned it from nine refusals in
      # ~3h while this block still read 'edge'. A pooled row is standAside only when BOTH sides are.
      "signalEdge": annotate_family_stakes(
        _edge_now.get("signal_edge", {"verdict": "insufficient data"}),
        explore_factor=cfg.edge.explore_unproven_family_factor,
        stand_aside_enabled=cfg.edge.stand_aside_no_edge_family,
      ),
      # Scheduled high-impact macro releases. phase='before' means code is declining NEW entries
      # right now (open positions unaffected); phase='after' is when a 'macro_event' setup applies.
      # calendarAgeHours None/large = the calendar is stale, so no blackout is in force.
      "macroEvents": _macro_state,
      # Your OWN record at overriding your own brackets. deltaR is positive when your closes helped.
      # Measured, not enforced — you still decide; this is the scoreboard for that decision.
      "exitDiscipline": _exit_discipline_for_prompt(
        _edge_now.get("exit_discipline", {"verdict": "insufficient data"})),
      # Fill rate and realized R by resting distance (ATR15), the per-distance view of
      # performanceSummary.limitFillRate (same records; totals equal it). A mirror, never a gate.
      "executionMap": _edge_now.get("execution_map", {"note": "unavailable this run"}),
      "targetReachability": {
        "medianMfeR": (_edge_now.get("entry_quality") or {}).get("median_mfe_r"),
        "mfeReachedRate": (_edge_now.get("entry_quality") or {}).get("mfe_reached_rate", {}),
      },
      # Execution geometry the code is enforcing this run, so proposed brackets match what will be placed.
      "executionGeometry": {
        "stopAtrFloorMult": _edge_now.get("stop_atr_floor_mult"),
        "slippagePctPerSide": _edge_now.get("slippage_pct"),
        "slippageSource": (_edge_now.get("slippage_detail") or {}).get("source", "prior"),
      },
      "note": (
        f"SAMPLE SIZE FIRST: every statistic below is computed over rolling.n={_edge_stats_now.get('n', 0)} closed "
        "trades. Under ~15 closes a win rate, payoff or loss streak is mostly noise — a 6-loss run happens by chance "
        "in a coin-flip system. Read a small-n report as WEAK evidence: it should sharpen which setups you take, never "
        "argue you out of trading altogether. Standing aside produces no new closes, so a bleak small sample can only "
        "get staler and bleaker if you let it stop you. "
        "ENFORCED IN CODE this run: the structural net reward:risk floor is checked after "
        "estimated fees and slippage, benched symbols are rejected, and risk is scaled by loss streak plus "
        "long/short and symbol expectancy factors. "
        "The RR floor stays structural rather than moving targets farther away after losses. The bench and risk "
        "scaling are SYMBOL-SPECIFIC — a symbol you keep losing on gets smaller and rests longer. So DIVERSIFY: "
        "rotate off losing/benched symbols toward the liquid movers scan_futures_market surfaces. "
        "REALITY CHECK: realizedRewardRisk is what your closed trades ACTUALLY achieved (avg win / avg loss), but "
        "a gap from planned RR is diagnostic rather than an instruction to compress every bracket. Select entries where "
        "the nearest reachable structural target (VWAP, POC, prior swing, band mid) and the true invalidation naturally "
        "clear edgeReport.baseRr after costs. Otherwise skip; never lower TP or move SL inside invalidation solely to pass the floor. "
        "ENTRY-QUALITY LEARNING: if entryQuality.avgMaeR is high (say > ~0.5R) or avgEntryExtensionAtr is high, your "
        "recent entries were CHASING — price kept dipping back to a better price after you filled. Consider resting at "
        "the pullback/retest anchors in entryMap rather than filling at the current stretched price — but a deeper rest "
        "only helps on the fills it gets, so check executionMap's fillAdjustedR at that distance before going deeper. "
        "TARGET REACHABILITY — READ THIS CAREFULLY, IT IS EASY TO MISREAD: targetReachability shows how far price "
        "typically travels in your favour. Across every recorded lifecycle the bracket take-profit has been hit "
        "essentially NEVER — profit comes from the TRAILING STOP and the exit stack, not from price reaching the TP. "
        "The TP is a BACKSTOP that caps a runaway move; it is entirely normal and expected for it to sit beyond the "
        "typical excursion. So a low mfeReachedRate at 1R/2R is NOT a reason to stand aside, and it is NOT evidence "
        "your targets are wrong — it is simply how this system exits. Use targetReachability for ONE purpose: to keep "
        "the stop honest. Never pull the stop inside true invalidation to make a ratio work. If a setup has clean "
        "structure, an invalidation level you believe, and clears baseRr from that level, TAKE IT — standing aside is "
        "only correct when the STRUCTURE is absent, never merely because the target is far away. "
        "STOP GEOMETRY: executionGeometry.stopAtrFloorMult is a floor the CODE applies — a stop closer than that many "
        "15m ATRs is widened before sizing (position size shrinks to hold dollar risk constant). Place invalidation "
        "outside the noise band yourself and this never has to fire. "
        "FUNDING CARRY — the one MECHANICAL edge available to you: analyze_market_context reports "
        "futures.fundingSetup whenever the funding rate is extreme enough that the carry alone "
        "covers the round-trip cost within a couple of settlements. fundingRate is PER SETTLEMENT, and "
        "each contract settles on its own clock (futures.fundingIntervalHours: 1h, 4h or 8h — KuCoin "
        "shortens it when funding is extreme), so compare carries on the 8h equivalent fundingSetup "
        "prints, never on the raw rate. Taking the side that RECEIVES "
        "funding does not require your direction call to be right — the transfer happens whichever way "
        "price moves — and an extreme rate also marks crowded positioning on the opposite side, which "
        "is the side most prone to unwinding. Every other playbook pays only if the direction call is "
        "right (signalEdge.by_family shows how each is doing); this one is paid by the exchange's own "
        "mechanics rather than by prediction. Declare "
        "setup_family='funding_carry'. Be precise about WHY it pays: measured over the first four such "
        "trades, three resolved at their bracket before any settlement and collected zero funding — "
        "including the best winner, +1.81R closed at target in 90min. So the evidence so far is for "
        "the POSITIONING half (an extreme rate marks a crowded book prone to unwinding), not for the "
        "transfer. The carry is a bonus that accrues only if the position is still open at a "
        "settlement. It is scored in signalEdge.by_family like everything else, so it proves itself. "
        "SCHEDULED MACRO EVENTS — macroEvents.upcoming lists high-impact releases (CPI, FOMC, NFP) "
        "with minutes until each. This is the one news input that does not require you to be fast: "
        "the dates are published a year ahead, so you are never racing a headline. Two uses. (1) Code "
        "opens no NEW position in the hour before a high-impact print — macroEvents.entriesBlockedNow "
        "tells you when that is in force; your OPEN positions are untouched and keep their brackets, "
        "so if you are holding into a print, that is your call to make deliberately rather than by "
        "accident. (2) Afterwards, direction often resolves quickly and volatility expands: you may "
        "declare setup_family='macro_event' in that window, and it is scored in signalEdge.by_family "
        "like every other playbook, explore-sized until it proves itself. Be aware the effect is "
        "DECAYING — through 2026 the market's reaction to CPI has shrunk — so treat this as a "
        "hypothesis the scoreboard will settle, not as a known edge. If macroEvents.calendarAgeHours "
        "is null or large the calendar is stale and no blackout is in force; the Research Agent "
        "refreshes it with log_macro_calendar. "
        # History (kept here, never in the prompt): an earlier prompt claim that early closes cost
        # ~2.2R came from a KuCoin column-order bug; corrected, that sample was +0.84R vs the bracket.
        # On 2026-09-24 the 5 attributed agent closes read -6.23R vs the bracket and about -3.44R vs
        # the replayed stack (n=5, one rally). These numbers stay here, not in the prompt — the live
        # exitDiscipline block is the only measurement the model reads.
        "EARLY CLOSES ARE MEASURED, NOT PRESUMED — CHECK exitDiscipline. When you close a position "
        "before its stop or target is reached, the code later replays what the SYSTEM would have done "
        "had you left the position to it — the exchange bracket plus the code's own breakeven/trailing "
        "stop and carry hold — on the contract's 1-minute bars, and scores your close against that "
        "(stackR). The bare bracket is kept alongside (bracketR) but is not the benchmark: the trail "
        "can exit well before a distant target, and it can also lock a run that later reverses to the "
        "stop, so the bracket alone misstates what holding was worth in either direction. Closes "
        "with only a bare-bracket result (recorded before this replay existed, or whose replay could "
        "not be done) are shown under legacyBracketScored/legacyDeltaR and stackUnavailable and are NOT "
        "counted in the verdict. It is symmetric: deltaR is positive when your closes helped. "
        "byCounterAtEntry and byHtfAligned split the same record by whether 15m and 1h already opposed "
        "the position at entry and whether 4h/1D agreed with it, with n shown before any verdict. Let "
        "that measurement, not a rule of thumb, decide how readily you close. "
        # 2026-09-25/26: once the stake was shown BEFORE proposing, the model stopped proposing the
        # benched side and declined it instead — 21 continuation-long declines in a few hours cited the
        # stand-aside, none became a call, so no probe was recorded and the verdict could not move
        # (the Sep 4-7 probe-starvation freeze, reached through the prompt this time). The nine
        # "wasted" refusals of Sep 24 were in fact nine observations. Hence: submit, don't decline.
        "ACT ON THE SCOREBOARD: signalEdge measures whether your DIRECTION CALLS predict, separately "
        "per playbook and per side (by_family_side), against the cost each must clear. Every row "
        "carries t_stat (net divided by its own standard error). Code judges every entry on its SIDE, "
        "so the stake an entry would get right now is per side: each by_family_side row carries "
        "standAside and stake for that side, and each pooled by_family row carries stakeBySide and "
        "standAsideBySide for both sides. A side marked standAside is at zero stake and code will "
        "refuse an entry on it however good the setup looks; a family is refused outright only when "
        "standAside is true on BOTH sides (the pooled row's standAside) — the pooled figures are "
        "context, not a verdict on either side. stakeReason "
        "says which of two different things put it there: 'no edge' means its calls measurably fail to "
        "pay their costs, so more of the same loses money no matter how well the trade is managed; "
        "'unproven' means its net is positive but still inside its own noise (t below 1) — not a losing "
        "playbook, just not yet distinguishable from nothing. A refused proposal is still scored — the "
        "call is recorded before the stand-aside check — and that is the ONLY way a stood-aside family "
        "or side can re-open: nothing else adds to its record. So when your best honest setup this run "
        "is in a stood-aside family or side, SUBMIT it with its true label and a valid bracket anyway: "
        "code records the call and refuses it, and that refusal is expected, costs you nothing, and is "
        "exactly the evidence that lets the market re-open it. Declining it instead (decline_trade / "
        "log_decision) records nothing, so a benched playbook that is paying again stays benched. Once "
        "per setup is enough — repeats on the same symbol inside the scoring window add nothing. Never "
        "relabel it to get past the refusal. Beyond that, spend your turns on the open families and sides. "
        "analyze_market_context reports entryMap.fadeSetup whenever 15m RSI is at an extreme; it only flags "
        "the extreme — check fade_extreme's stake on that side, and fadeSetup.tfConflictRefuses (true = the "
        "timeframe-conflict gate refuses it in code). A bet is judged on its SIDE once that "
        "side has its own sample (judgedOn 'own'). A side still thin on its own is judged on the pooled "
        "family (judgedOn 'pooled'): it can be stood aside or shrunk on the pooled record, but it is "
        "never sized UP by it — it is capped at the reduced explore size. A "
        "family marked 'insufficient data' is not worse than one marked 'no edge' — it is the one still "
        "capable of surprising you, and it trades at a reduced explore size while it earns its verdict. "
        "Taking those trades is how the bot finds what works. "
        "SETUP FAMILIES — HOW THE BOT LEARNS WHAT WORKS: every entry must declare setup_family "
        "(continuation / fade_extreme / breakout / range_edge). signalEdge.by_family scores each "
        "playbook on its own measured forward return versus costs, and risk flows toward whichever is "
        "currently paying. Nothing here declares trend-following or fading to be the right answer — "
        "that is the market's call and it changes. Two consequences for you: (1) label honestly, "
        "because a mislabelled trade corrupts the scoreboard that decides where risk goes; (2) if one "
        "family reads 'no edge' over a real sample, stop forcing it and try a different playbook "
        "rather than trying harder at the one that is measurably not working. A family with "
        "'insufficient data' is not a bad family — it is an untested one, and it trades at a reduced "
        "explore size while it earns the evidence that judges it. "
        "DIRECTIONAL HONESTY: compare perDirection long vs short. If one direction has taken most of your entries and "
        "carries the losses, that is the tape telling you the bias is yours, not the market's — the fix is to require "
        "the same evidence for a long as for a short, and to stand aside when neither side offers it."
      ),
    }
    # TAKER FLOW — present only once enough calls carry a tape reading for the comparison to mean
    # anything; an absent key means "still measuring", which is the honest answer to give. The
    # legend travels INSIDE the block rather than in the always-present note above, so the prompt
    # never describes a statistic that is not there — and so this stays a number to reason about
    # rather than a rule in the instructions.
    if _edge_now.get("taker_flow_edge"):
      user_state_obj["edgeReport"]["takerFlow"] = dict(
        _edge_now["taker_flow_edge"],
        note=(
          "Your OWN record at trading with vs against the taker tape (who was crossing the spread "
          "when you made each call). Per horizon: 'with' is the forward return of calls taken with "
          "the aggressor balance, 'against' is calls taken into it, and spread_pct is the gap — the "
          "spread form matters because a house-wide drift would make both groups look good. "
          "verdict 'no information' = the gap is inside its own noise; 'informative' = it clears "
          "its standard error but not the round-trip cost, so it is real and not worth paying for; "
          "'tradable' = the with-flow group clears cost on its own. coverage is the fraction of "
          "your scored calls that carried a reading, so read the verdict against it. NOTHING in "
          "the code acts on this — it is evidence about your own calls, not an instruction, and a "
          "'tradable' reading is an invitation to look, not a signal to take."
        ),
      )
    # CONFIDENCE — present only for models with a real sample (n >= min_samples); an n=5 correlation
    # in the prompt is an invitation to read tea leaves. Same pattern as takerFlow: the legend travels
    # inside the block, and nothing in the code acts on it.
    _conf_rows = confidence_edge_for_prompt(_edge_now.get("confidence_edge"), model=cfg.azure.deployment)
    if _conf_rows:
      user_state_obj["edgeReport"]["confidenceEdge"] = {
        "byModel": _conf_rows,
        "note": (
          "Whether YOUR stated confidence ranks your own direction calls (this model only). withinDay is the "
          "rank correlation of the confidence you stated with what price did next at the playbook's "
          "own horizon, taken among calls made on the same day, so a whole calm or trending stretch "
          "cannot fake it; pooled is the naive version, shown for contrast. verdict 'not demonstrated' "
          "means no measurable ordering yet — not proof there is none. confidence.p10..p90 is the "
          "range you have been stating. NOTHING in the code acts on this; it is the evidence any "
          "future use of your confidence number would need, and it is only honest if the number you "
          "state is the one you hold."
        ),
      }
  except Exception as _edge_exc:
    logger.debug("Edge report unavailable: %s", _edge_exc)

  if recent_fills:
    events: Dict[str, Any] = {}
    if recent_fills.get("spot_fills"):
      events["spotFills"] = recent_fills["spot_fills"]
    if recent_fills.get("futures_fills"):
      events["futuresFills"] = recent_fills["futures_fills"]
    if recent_fills.get("closed_positions"):
      events["closedPositions"] = recent_fills["closed_positions"]
    if recent_fills.get("auto_triggers"):
      events["autoTriggers"] = recent_fills["auto_triggers"]
    if recent_fills.get("entry_expired"):
      events["entryExpiries"] = recent_fills["entry_expired"]
    if events:
      user_state_obj["recentEvents"] = events
      _expiry_note = ""
      _expiries = events.get("entryExpiries") or []
      if _expiries:
        from collections import Counter as _Counter
        _by_sym = _Counter(str(e.get("symbol") or "?") for e in _expiries if isinstance(e, dict))
        _worst = _by_sym.most_common(1)[0] if _by_sym else None
        _expiry_note = (
          " entryExpiries lists your OWN limit entries that expired UNFILLED since last round"
          + (f" ({_worst[0]} ×{_worst[1]})" if _worst else "")
          + " — a resting pullback limit that keeps expiring on a still-trending leader means the "
            "pullback is not coming: do NOT just re-place the same never-filling limit; take a "
            "reduced-size bracketed marketable CONTINUATION entry or stand down and rotate."
        )
      user_state_obj["recentEventsNote"] = (
        "NEW since last round: an order/position lifecycle event or an explicit price trigger fired. "
        "Re-check live structure before acting; a trigger invites evaluation and never bypasses risk gates."
        + _expiry_note
      )

  # Detect stale/ineffective stop orders
  stale_stops = []
  for order in (snapshot.spot_stop_orders or []):
    if not isinstance(order, dict):
      continue
    order_symbol = _normalize_symbol(str(order.get("symbol") or ""))
    stop_px = _to_float(order.get("stopPrice"))
    if not order_symbol or stop_px <= 0:
      continue
    cur_price = current_prices.get(order_symbol)
    if not cur_price or cur_price <= 0:
      continue
    side = str(order.get("side") or "").lower()
    distance_pct = abs(stop_px - cur_price) / cur_price * 100
    is_stale = False
    reason = ""
    if side == "sell":
      if stop_px > cur_price and distance_pct > 10:
        is_stale = True
        reason = f"Stop at {stop_px:.4f} is {distance_pct:.1f}% ABOVE current price {cur_price:.4f} — will never trigger as SL"
      elif stop_px < cur_price and distance_pct > 50:
        is_stale = True
        reason = f"Stop at {stop_px:.4f} is {distance_pct:.1f}% below current price — extremely loose"
    if is_stale:
      stale_stops.append({
        "orderId": order.get("id") or order.get("orderId"),
        "symbol": order_symbol,
        "side": side,
        "stopPrice": stop_px,
        "currentPrice": cur_price,
        "distancePct": round(distance_pct, 1),
        "issue": reason,
      })
  if stale_stops:
    user_state_obj["staleStops"] = stale_stops

  # Flag holdings with unknown entry price for portfolio review
  unlisted_holdings = []
  for sym, pos in positions.items():
    if pos.get("avgEntry") is None and _to_float(pos.get("netSize")) > 0:
      cur_price = pos.get("currentPrice") or current_prices.get(sym)
      net_size = _to_float(pos.get("netSize"))
      value_usd = net_size * cur_price if cur_price else None
      unlisted_holdings.append({
        "symbol": sym,
        "netSize": net_size,
        "currentPrice": cur_price,
        "estimatedValueUsd": round(value_usd, 2) if value_usd else None,
        "note": "Entry price unknown (externally acquired). Evaluate hold vs close.",
      })
  if unlisted_holdings:
    user_state_obj["unlistedHoldings"] = unlisted_holdings

  research_context: Dict[str, Any] = {}
  if latest_plan_entry:
    research_context["latestPlan"] = latest_plan_entry
  if research_notes:
    research_context["recentResearch"] = research_notes
  if research_context:
    user_state_obj["researchContext"] = research_context
  input_payload = json.dumps(user_state_obj)

  # Ensure a fresh trace per agent loop using the official processor setup and a unique trace_id.
  result = asyncio.run(
    _run_agent_with_tracing(
      trading_agent,
      input_payload,
      cfg,
      langsmith_ctx,
      run_name,
      unique_trace_id,
      max_turns=run_turn_budget(cfg, force_research),
    )
  )
  narrative = _strip_citation_tokens(str(result.final_output))

  # Log token usage and prompt cache stats
  total_input = sum(r.usage.input_tokens for r in result.raw_responses if r.usage)
  total_output = sum(r.usage.output_tokens for r in result.raw_responses if r.usage)
  total_cached = sum(
    (r.usage.input_tokens_details.cached_tokens or 0)
    for r in result.raw_responses
    if r.usage and r.usage.input_tokens_details
  )
  cache_pct = (total_cached / total_input * 100) if total_input > 0 else 0
  logger.info(
    "Agent run tokens: input=%d output=%d cached=%d (%.0f%%) requests=%d",
    total_input, total_output, total_cached, cache_pct, len(result.raw_responses),
  )

  artifacts = _collect_run_artifacts(result.new_items)
  tool_outputs: List[Any] = artifacts["tool_outputs"]
  handoff_events: List[Dict[str, str]] = artifacts["handoffs"]
  research_activity: List[str] = artifacts["research"]
  agents_used: set[str] = artifacts["agents_used"]
  run_still_authorized = True
  if safety_state is not None:
    run_still_authorized = bool(
      safety_state.check(
        entry_token,
        max_age_sec=max(180.0, float(cfg.trading.poll_interval_sec) * 3.0),
      ).get("allowed")
    )

  # Record handoffs in memory so they surface in the dashboard decision feed (marked as
  # handoff_* actions). pnl stays None so they never count toward win/loss stats.
  for h in handoff_events if run_still_authorized else []:
    direction = "research" if h.get("to") == "Research Agent" else "trading"
    try:
      memory.log_decision(
        "ALL", f"handoff_to_{direction}", 0.0,
        f"{h.get('from')} → {h.get('to')}", paper=snapshot.paper_trading,
      )
    except Exception as exc:
      logger.debug("Failed to log handoff decision: %s", exc)

  decisions: list[str] = []

  for out in tool_outputs:
    summary = _summarize_tool_output(out)
    if summary:
      decisions.append(summary)

  if handoff_events:
    logger.info("Agent handoffs this run: %s", " | ".join(f"{h['from']}→{h['to']}" for h in handoff_events))
  if research_activity:
    logger.info("Research Agent activity: %s", " | ".join(research_activity))

  jev_summary = _run_jev_dual_pass(
    cfg, _tools, memory, snapshot, allowed_symbols, fees, _edge_state, authorized=run_still_authorized,
    funding_clock=funding_clock,
  )

  if triage_row and triage_row.get("id"):
    _settle_triage(memory, triage_row["id"], run_started_ts, tool_outputs)
  _judge_after_run(cfg, memory, judge)

  return {
    "narrative": narrative,
    "tool_results": tool_outputs,
    "decisions": decisions,
    "handoffs": handoff_events,
    "research": research_activity,
    "agentsUsed": sorted(agents_used),
    "jev": jev_summary,
    **({"triage": {k: triage_row.get(k) for k in ("p", "threshold", "decision")}} if triage_row else {}),
  }


def _judge_triage(cfg: AppConfig, judge: Any, memory: Any, snapshot: TradingSnapshot, *, triggers: Any,
                  market_state: Any, edge_state: Callable[[], Dict[str, Any]], force_research: bool,
                  refresh_calendar: bool, recent_fills: Any, notes_pending: bool = False) -> Dict[str, Any] | None:
  """Ask run triage about this run (src/judge.py ``triage_run``), or None. Only a flat book with nothing pending
  (no lifecycle events, no one-shot Supervisor notes, which this run has already consumed), no forced research and
  no calendar refresh is eligible: every other run always goes ahead. Total."""
  if judge is None:
    return None
  try:
    from .judge import triage_run
    eligible = not (
      snapshot.futures_positions or snapshot.futures_pending_orders or snapshot.spot_pending_orders
      or force_research or refresh_calendar or recent_fills or notes_pending
    )
    ms = market_state() if callable(market_state) else None
    return triage_run(judge, memory, cfg=cfg, eligible=eligible, triggers=triggers, market_state=ms,
                      signal_edge=(edge_state() or {}).get("signal_edge"))
  except Exception as exc:
    logger.warning("JUDGE TRIAGE: skipped for this run (%s)", exc)
    return None


def _settle_triage(memory: Any, row_id: str, since_ts: float, tool_outputs: List[Any]) -> None:
  """Label a triage answer with what the run did: calls put on record (probes, gate refusals) and orders. Total."""
  try:
    orders = sum(
      1 for out in tool_outputs or []
      if isinstance(out, dict) and not (out.get("rejected") or out.get("error") or out.get("skipped"))
      and (out.get("orderId") or out.get("pendingLimitEntry"))
    )
    memory.settle_judge_triage(row_id, {**memory.calls_since(since_ts), "orders": orders})
  except Exception as exc:
    logger.warning("JUDGE TRIAGE: outcome not recorded (%s)", exc)


_judge_report_hour: Dict[str, int] = {}


def _judge_after_run(cfg: AppConfig, memory: Any, judge: Any) -> None:
  """Once an hour, the judge's record in one log line (the dashboard panel, in text). Report-only. Total."""
  if judge is None:
    return
  try:
    hour = int(time.time() // 3600)
    if _judge_report_hour.get("h") == hour:
      return
    _judge_report_hour["h"] = hour
    from .edge import probe_cost_pct
    from .judge import describe_report, judge_report
    line = describe_report(judge_report(memory, cfg, cost_pct=probe_cost_pct(memory, cfg)))
    if line:
      logger.info(line)
  except Exception as exc:
    logger.warning("JUDGE: report line skipped (%s)", exc)


def _run_jev_dual_pass(
  cfg: AppConfig, tools: Any, memory: Any, snapshot: TradingSnapshot, allowed_symbols: Any, fees: Dict[str, Any],
  edge_state: Callable[[], Dict[str, Any]], *, authorized: bool = True, funding_clock: Any = None,
) -> Dict[str, Any] | None:
  """The Jev dual run (src/jev.py) after the LLM's run, on the same tools, analyses and gates. Total.

  Its own asyncio.run (its own event loop, its own SDK client). Skipped when off, and when the run lost its
  authority mid-flight (the same check that drops the LLM's handoff rows). Never raises into the loop.
  """
  mode = getattr(getattr(cfg, "jev", None), "mode", "off")
  if mode not in ("shadow", "live"):
    return None
  if not authorized:
    logger.info("JEV (%s): skipped this run — the agent run lost its trading authority", mode)
    return None
  try:
    from .jev import describe_pass, langsmith_tracer, run_jev_pass
    edge = edge_state() or {}
    cost_rate = float(fees.get("futures_taker", 0.0006) or 0.0006) + float(edge.get("slippage_pct") or 0.0)
    summary = asyncio.run(run_jev_pass(
      cfg, tools, memory,
      universe=sorted(allowed_symbols or []),
      equity_usd=float(snapshot.total_usdt or 0.0),
      noise_mult=float(edge.get("stop_atr_floor_mult", cfg.trading.stop_atr_floor_mult) or 0.0),
      cost_rate=cost_rate,
      tracer=langsmith_tracer(cfg),
      funding_clock=funding_clock,
    ))
    logger.info(describe_pass(summary))
    _jev_after_pass(cfg, memory)
    return {k: v for k, v in summary.items() if k != "rows"} | {"calls": len(summary.get("rows") or [])}
  except Exception as exc:
    logger.warning("JEV: dual-run pass skipped (%s)", exc)
    return None


_jev_compare_hour: Dict[str, int] = {}


def _jev_after_pass(cfg: AppConfig, memory: Any) -> None:
  """Report-only follow-ups to a Jev pass: settled calls scored in LangSmith, and once an hour a log line
  comparing the two traders over the same window (the dashboard panel, in text). Total."""
  try:
    from .jev import langsmith_scorer
    scorer = langsmith_scorer(cfg)
    if scorer is not None:
      n = scorer(memory)
      if n:
        logger.info("JEV: %d settled call(s) scored in LangSmith (fwd_15m / fwd_60m / fwd_240m feedback)", n)
  except Exception as exc:
    logger.warning("JEV: LangSmith scoring skipped (%s)", exc)
  try:
    hour = int(time.time() // 3600)
    if _jev_compare_hour.get("h") == hour:
      return
    _jev_compare_hour["h"] = hour
    from .edge import probe_cost_pct
    from .jev import describe_comparison, dual_run_report
    line = describe_comparison(dual_run_report(memory, cfg, cost_pct=probe_cost_pct(memory, cfg)))
    if line:
      logger.info(line)
  except Exception as exc:
    logger.warning("JEV: comparison line skipped (%s)", exc)
