from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from agents import Agent, OpenAIResponsesModel, Runner
from agents.tool import WebSearchTool, function_tool
from openai import AsyncAzureOpenAI

from .config import AppConfig
from .llm_runtime import STATELESS_RUN_CONFIG
from .conversation_memory import ConversationMemory
from .kucoin import KucoinClient, KucoinFuturesClient
from .edge import (
  annotate_family_stakes,
  confidence_edge_stats,
  gate_scoreboard_from_store,
  probe_cost_pct,
  safe_family_horizons,
  safe_family_horizon_weights,
  signal_edge_stats,
)
from .jev import dual_run_report
from .judge import judge_report
from .hedged_carry import report_from_store as hedged_carry_report
from .memory import MemoryStore

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent


def edge_scoreboard(memory: Any, cfg: Any) -> Dict[str, Any]:
  """The bot's own measured scoreboard, as the owner's Supervisor sees it.

  Per playbook and per side: n, net of cost, SE, t, verdict, and the standAside / stake the order path
  would apply right now to an entry on each side (``edge.annotate_family_stakes`` — the same
  functions, so no second rule; a pooled row is standAside only when both sides are). Plus, per model,
  whether stated confidence ranks the calls (``edge.confidence_edge_stats``). This answers "why did it
  refuse continuation?" and "does the new model's confidence mean anything?" without reading the raw
  memory file. Cost is ``edge.probe_cost_pct`` — the one 2 x (taker + measured slippage) basis the
  dashboard and the gate scoreboard use.

  ``by_market_state`` and other models' ``confidenceEdge`` rows are report-only evidence for the OWNER:
  the Trading Agent is deliberately never shown them (one regime's evidence), so the Supervisor must not
  relay them into a note unless the owner explicitly asks. Never raises — returns {"error": ...} instead.
  """
  try:
    cost = probe_cost_pct(memory, cfg)
    probes = memory.signal_probes(limit=0)
    horizons = safe_family_horizons(memory)
    # The owner's view also carries the report-only split by market state (breadth24 terciles); the
    # Trading Agent's copy never does — no per-state record reaches the model.
    stats = signal_edge_stats(probes, cost_pct=cost, family_horizons=horizons, market_state_split=True,
                              family_horizon_weights=safe_family_horizon_weights(memory))
    explore = float(getattr(getattr(cfg, "edge", None), "explore_unproven_family_factor", 0.4) or 0.0)
    stand_aside = bool(getattr(getattr(cfg, "edge", None), "stand_aside_no_edge_family", True))
    return {
      "signalEdge": annotate_family_stakes(stats, explore_factor=explore, stand_aside_enabled=stand_aside),
      "familyHorizonsMin": horizons,
      "confidenceEdge": confidence_edge_stats(probes, cost_pct=cost, family_horizons=horizons),
    }
  except Exception as exc:
    return {"error": str(exc)}


def gate_scoreboard_report(memory: Any, cfg: Any) -> Dict[str, Any]:
  """What each directional gate blocks against what it allows, for the owner. REPORT-ONLY.

  ``edge.gate_scoreboard`` over the store (gate-state day cells as the headline, hard refusals vs the
  admitted calls beside it), at the same cost basis as the edge scoreboard. The Trading Agent never sees
  it — a 'this gate's refusals pay' line would invite relabelling calls past the declared-setup hatches —
  so the Supervisor must not relay a gate verdict to it as a note unless the owner explicitly asks.
  Never raises — returns {"error": ...} instead.
  """
  try:
    return gate_scoreboard_from_store(memory, cost_pct=probe_cost_pct(memory, cfg))
  except Exception as exc:
    return {"error": str(exc)}


def _build_openai_client(cfg: AppConfig) -> AsyncAzureOpenAI:
  if cfg.apim.subscription_key:
    return AsyncAzureOpenAI(
      api_key=cfg.apim.subscription_key,
      api_version=cfg.apim.api_version,
      azure_endpoint=cfg.apim.endpoint,
      azure_deployment=cfg.apim.deployment,
    )
  return AsyncAzureOpenAI(
    api_key=cfg.azure.api_key,
    api_version=cfg.azure.api_version,
    azure_endpoint=cfg.azure.endpoint,
    azure_deployment=cfg.azure.deployment,
  )


def run_supervisor_agent(
  cfg: AppConfig,
  message_text: str,
  openai_client: AsyncAzureOpenAI | None = None,
) -> str:
  if openai_client is None:
    openai_client = _build_openai_client(cfg)
  model = OpenAIResponsesModel(
    model=cfg.azure.deployment,
    openai_client=openai_client,
  )
  memory = MemoryStore(cfg.memory_file, retention_days=cfg.retention_days)
  log_file_path = Path(cfg.supervisor.log_file)

  kucoin: KucoinClient | None = None
  kucoin_futures: KucoinFuturesClient | None = None
  try:
    kucoin = KucoinClient(cfg)
    if cfg.kucoin_futures.enabled:
      kucoin_futures = KucoinFuturesClient(cfg)
  except Exception as exc:
    logger.warning("Supervisor: KuCoin client init failed: %s", exc)

  # --- Tools ---

  @function_tool
  async def read_logs(lines: int = 100) -> str:
    """Read the last N lines from the application log file."""
    lines = min(max(1, lines), 1000)
    if not log_file_path.exists():
      return "Log file not found."
    try:
      with open(log_file_path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        chunk = min(size, lines * 500)
        f.seek(max(0, size - chunk))
        data = f.read().decode("utf-8", errors="replace")
      result = data.splitlines()[-lines:]
      return "\n".join(result)
    except Exception as exc:
      return f"Error reading logs: {exc}"

  @function_tool
  async def search_logs(query: str, max_results: int = 20) -> str:
    """Search for lines matching a query string in the log file."""
    max_results = min(max(1, max_results), 100)
    if not query:
      return "Query required."
    if not log_file_path.exists():
      return "Log file not found."
    try:
      matches: list[str] = []
      with open(log_file_path, "r", errors="replace") as f:
        for line in f:
          if query.lower() in line.lower():
            matches.append(line.rstrip())
            if len(matches) >= max_results:
              break
      if not matches:
        return f"No matches for '{query}'."
      return "\n".join(matches)
    except Exception as exc:
      return f"Error searching logs: {exc}"

  @function_tool
  async def read_memory() -> Dict[str, Any]:
    """Read the full agent memory file (.agent_memory.json)."""
    try:
      path = Path(cfg.memory_file)
      if not path.exists():
        return {"error": "Memory file not found"}
      return json.loads(path.read_text())
    except Exception as exc:
      return {"error": str(exc)}

  @function_tool
  async def get_performance_summary() -> Dict[str, Any]:
    """Get trading performance summary (win rate, PnL, trade counts)."""
    return memory.performance_summary()

  @function_tool
  async def get_edge_scoreboard() -> Dict[str, Any]:
    """The bot's measured edge per playbook AND per side (n, net of cost, SE, t, verdict, and the
    standAside/stake the order path applies now to an entry on each side), plus per-model confidence
    informativeness. by_market_state and other models' confidenceEdge rows are report-only evidence for
    the OWNER: never put a per-market-state verdict or another model's confidence verdict in a note to
    the trading agent unless the owner explicitly asks — it is one regime's evidence, and the trading
    agent is deliberately never shown it."""
    return edge_scoreboard(memory, cfg)

  @function_tool
  async def get_gate_scoreboard() -> Dict[str, Any]:
    """REPORT-ONLY: per directional gate and side, what the gate blocks vs what it allows (net of cost,
    matched by day, day-clustered SE, verdict only at n>=20 over >=3 days) — from model-independent gate-state readings
    and from the calls each gate hard-refused. Never relay a gate verdict to the trading agent unasked."""
    return gate_scoreboard_report(memory, cfg)

  @function_tool
  async def get_dual_run_report() -> Dict[str, Any]:
    """REPORT-ONLY: the Jev dual run (JEV_MODE) — the LLM trader and the Jev trader (typesafe.ai), each
    judged on its OWN calls over the same window: signal edge (net of cost, t, verdict) per horizon with the
    share of calls the market moved toward, closes (wins, R), Jev's outcomes (placed / shadow / refused /
    stand aside), the last pass's health (status: ok / idle / error and why), median latency, how often it
    agreed with the LLM, and its latest answers — each with the LLM's call on the same coin at the time, what
    the order path did and the call's forward return at 15m / 60m / 240m. With mode 'archived' the experiment
    is over (stopped 2026-10-22: no edge and out of API credits): the final record over Jev's own window
    ('archived': since/until), frozen. Never relay Jev's record or verdict to the trading agent unasked: the
    two traders are kept independent on purpose."""
    return dual_run_report(memory, cfg, cost_pct=probe_cost_pct(memory, cfg))

  @function_tool
  async def get_judge_report() -> Dict[str, Any]:
    """REPORT-ONLY: the judge (JUDGE_MODE), a decision model that helps the trading agent instead of trading.
    Calls: each LLM direction call is judged BLIND to its side (labels plus 15m / 1h / 4h charts) as up / down /
    flat over the playbook's holding time; scored on the settled return: within-day rank correlation of its
    support vs the LLM's own stated confidence on the same calls, net per support band (rolling terciles),
    agree vs disagree with the LLM, the top band on stood-aside sides, calibration, option-order spread, and
    whether the live shrink rule is on (shrinkLowBand). Triage: per flat-book run, P(the run puts a new call on
    record), labelled by what the run did: AUC, the miss-budget threshold (policy), would-skip / skipped /
    explore counts. Status per backend (ok / error, latency). Never relay the judge's record to the trading
    agent unasked."""
    return judge_report(memory, cfg, cost_pct=probe_cost_pct(memory, cfg))

  @function_tool
  async def get_hedged_carry_report() -> Dict[str, Any]:
    """REPORT-ONLY, PAPER ONLY: the hedged cash-and-carry shadow (HEDGED_CARRY_MODE). Virtual pairs of long spot
    + short perp on one coin, opened when the settled funding rate pays four taker fees plus both spreads within
    paymentsToCover settlements and closed before a settlement that would go against the short; priced at live
    bid/ask with the exchange's settled funding. Closed: n, net % per pair, t, win share, average funding / fees
    / spread / basis, median hold, return per day of capital in use; open pairs marked to their exit quotes;
    bands by entry rate vs cost; survival of the short leg (worst move against it, highest safe leverage); and
    liveReview (ready at t >= 2 on >= 20 closed pairs). It never trades: nothing goes live without new code
    and the owner's yes. Never relay it to the trading agent unasked."""
    return hedged_carry_report(memory, cfg)

  @function_tool
  async def get_positions() -> Dict[str, Any]:
    """Get current tracked positions with unrealized PnL."""
    return memory.positions()

  @function_tool
  async def get_recent_decisions(limit: int = 10) -> Dict[str, Any]:
    """Get recent trading decisions from memory."""
    return memory.latest_items("decisions", min(max(1, limit), 50))

  @function_tool
  async def get_recent_trades(limit: int = 10) -> Dict[str, Any]:
    """Get recent trades from memory."""
    return memory.latest_items("trades", min(max(1, limit), 50))

  @function_tool
  async def read_source_file(path: str) -> str:
    """Read a source file from the project. Path relative to src/ (e.g. 'agent.py')."""
    if not path:
      return "Path required."
    target = (SRC_DIR / path).resolve()
    if not str(target).startswith(str(SRC_DIR)):
      return "Access denied: path must be within src/."
    if not target.exists():
      return f"File not found: {path}"
    if not target.is_file():
      return f"Not a file: {path}"
    try:
      content = target.read_text(errors="replace")
      if len(content) > 50000:
        content = content[:50000] + "\n... (truncated)"
      return content
    except Exception as exc:
      return f"Error reading file: {exc}"

  @function_tool
  async def list_source_files() -> List[str]:
    """List all Python files in the src/ directory."""
    return sorted(str(p.relative_to(SRC_DIR)) for p in SRC_DIR.rglob("*.py") if "__pycache__" not in str(p))

  @function_tool
  async def get_config_summary() -> Dict[str, Any]:
    """Get non-secret configuration values."""
    return {
      "coins": cfg.trading.coins,
      "flexible_coins_enabled": cfg.trading.flexible_coins_enabled,
      "paper_trading": cfg.trading.paper_trading,
      "max_position_usd": cfg.trading.max_position_usd,
      "risk_per_trade_pct": cfg.trading.risk_per_trade_pct,
      "min_confidence": cfg.trading.min_confidence,
      "sentiment_filter_enabled": cfg.trading.sentiment_filter_enabled,
      "sentiment_min_score": cfg.trading.sentiment_min_score,
      "poll_interval_sec": cfg.trading.poll_interval_sec,
      "price_change_trigger_pct": cfg.trading.price_change_trigger_pct,
      "max_idle_polls": cfg.trading.max_idle_polls,
      "max_leverage": cfg.trading.max_leverage,
      "max_trades_per_symbol_per_day": cfg.trading.max_trades_per_symbol_per_day,
      "min_net_profit_usd": cfg.trading.min_net_profit_usd,
      "min_profit_roi_pct": cfg.trading.min_profit_roi_pct,
      "estimated_slippage_pct": cfg.trading.estimated_slippage_pct,
      "range_trading_enabled": cfg.trading.range_trading_enabled,
      "futures_enabled": cfg.kucoin_futures.enabled,
      "telegram_enabled": cfg.telegram.enabled,
      "supervisor_enabled": cfg.supervisor.enabled,
      "memory_file": cfg.memory_file,
      "retention_days": cfg.retention_days,
      "agent_max_turns": cfg.agent_max_turns,
      "jev_dual_run": {
        "mode": cfg.jev.mode, "model": cfg.jev.model, "max_open_positions": cfg.jev.max_open_positions,
        "max_entries_per_day": cfg.jev.max_entries_per_day, "max_symbols_per_run": cfg.jev.max_symbols_per_run,
        "risk_scale": cfg.jev.risk_scale,
      },
    }

  @function_tool
  async def get_account_snapshot() -> Dict[str, Any]:
    """Fetch live KuCoin account balances and futures overview."""
    if not kucoin:
      return {"error": "KuCoin client not available"}
    result: Dict[str, Any] = {}
    try:
      accounts = kucoin.get_trade_accounts()
      balances: Dict[str, float] = {}
      for acct in accounts:
        balances[acct.currency] = balances.get(acct.currency, 0.0) + float(acct.available or 0)
      result["spot_balances"] = balances
    except Exception as exc:
      result["spot_error"] = str(exc)
    if kucoin_futures:
      try:
        overview = kucoin_futures.get_account_overview()
        result["futures_overview"] = overview
      except Exception as exc:
        result["futures_error"] = str(exc)
      try:
        positions = kucoin_futures.list_positions() or []
        result["futures_positions"] = positions
      except Exception as exc:
        result["futures_positions_error"] = str(exc)
    try:
      stops = kucoin.list_stop_orders(status="active")
      result["spot_stop_orders"] = stops
    except Exception as exc:
      result["spot_stops_error"] = str(exc)
    return result

  @function_tool
  async def get_recent_fills(venue: str = "all", symbol: str | None = None) -> Dict[str, Any]:
    """Get recent trade fills (executions) including triggered stops. venue: 'spot', 'futures', or 'all'."""
    result: Dict[str, Any] = {}
    if venue in ("all", "spot"):
      try:
        result["spotFills"] = kucoin.get_fills(symbol=symbol, page_size=30) if kucoin else []
      except Exception as exc:
        result["spotFillsError"] = str(exc)
    if venue in ("all", "futures"):
      if kucoin_futures:
        try:
          result["futuresFills"] = kucoin_futures.get_fills(symbol=symbol, page_size=30)
        except Exception as exc:
          result["futuresFillsError"] = str(exc)
      else:
        result["futuresFillsError"] = "Futures disabled"
    return result

  @function_tool
  async def get_open_orders(symbol: str | None = None) -> Dict[str, Any]:
    """List LIVE resting (unfilled) orders on the exchange — futures + spot — straight from KuCoin.

    Use this to answer "is there still a pending/limit order for X?" A resting limit entry is NOT a
    position and NOT a fill, so get_positions/get_recent_fills will not show it — check HERE. Bot-placed
    entries are tagged `botEntry` (clientOid starts with 'traide-entry-'). If this returns no order for a
    symbol, there is genuinely no resting order for it, regardless of what the last recorded decision said
    (a 'hold_pending' decision can predate the order expiring via its TTL — reconcile against this tool,
    which is the live source of truth, not the decision feed)."""
    result: Dict[str, Any] = {}

    def _shape(o: Dict[str, Any]) -> Dict[str, Any]:
      coid = str(o.get("clientOid") or "")
      return {
        "symbol": o.get("symbol"),
        "side": o.get("side"),
        "type": o.get("type"),
        "price": o.get("price"),
        "size": o.get("size"),
        "orderId": o.get("id") or o.get("orderId"),
        "reduceOnly": bool(o.get("reduceOnly")) or bool(o.get("closeOrder")),
        "botEntry": coid.startswith("traide-entry-"),
        "createdAt": o.get("createdAt") or o.get("orderTime") or o.get("ts"),
      }

    if kucoin_futures:
      try:
        fo = kucoin_futures.list_orders(status="active", symbol=symbol) or []
        result["futuresOpenOrders"] = [_shape(o) for o in fo if isinstance(o, dict)]
      except Exception as exc:
        result["futuresOpenOrdersError"] = str(exc)
    if kucoin:
      try:
        so = kucoin.list_orders(status="active", symbol=symbol) or []
        result["spotOpenOrders"] = [_shape(o) for o in so if isinstance(o, dict)]
      except Exception as exc:
        result["spotOpenOrdersError"] = str(exc)
    result["note"] = (
      "Live resting orders only. Empty lists = no pending orders (any prior 'hold_pending' decision is "
      "stale and the order has filled or expired). orderMargin in the futures overview reflects margin "
      "reserved for these resting orders."
    )
    return result

  @function_tool
  async def get_closed_positions(symbol: str | None = None) -> Dict[str, Any]:
    """Get closed futures positions with realized PnL (TP/SL triggered, manual close, liquidation)."""
    if not kucoin_futures:
      return {"error": "Futures client not available"}
    try:
      closed = kucoin_futures.get_position_history(symbol=symbol, page_size=20)
      return {"closedPositions": closed}
    except Exception as exc:
      return {"error": str(exc)}

  @function_tool
  async def fetch_funding_rate(symbol: str, history_hours: int = 0) -> Dict[str, Any]:
    """Get current funding rate and predicted next rate for a futures symbol (e.g. XBTUSDTM). Set history_hours > 0 for history."""
    if not kucoin_futures:
      return {"error": "Futures client not available"}
    result: Dict[str, Any] = {"symbol": symbol}
    try:
      result["current"] = kucoin_futures.get_funding_rate(symbol)
    except Exception as exc:
      result["currentError"] = str(exc)
    if history_hours > 0:
      try:
        end_ms = int(__import__("time").time() * 1000)
        start_ms = end_ms - min(history_hours, 168) * 3600 * 1000
        result["history"] = kucoin_futures.get_funding_rate_history(symbol, start_at=start_ms, end_at=end_ms)
      except Exception as exc:
        result["historyError"] = str(exc)
    return result

  @function_tool
  async def fetch_open_interest(symbol: str) -> Dict[str, Any]:
    """Get open interest, mark/index price, and 24h volume for a futures symbol."""
    if not kucoin_futures:
      return {"error": "Futures client not available"}
    try:
      c = kucoin_futures.get_contract_detail(symbol)
      return {
        "symbol": symbol,
        "openInterest": c.get("openInterest"),
        "markPrice": c.get("markPrice"),
        "indexPrice": c.get("indexPrice"),
        "turnoverOf24h": c.get("turnoverOf24h"),
        "volumeOf24h": c.get("volumeOf24h"),
        "fundingFeeRate": c.get("fundingFeeRate"),
      }
    except Exception as exc:
      return {"error": str(exc), "symbol": symbol}

  @function_tool
  async def fetch_futures_mark_price(symbol: str) -> Dict[str, Any]:
    """Get mark price, index price, and basis (premium/discount) for a futures symbol."""
    if not kucoin_futures:
      return {"error": "Futures client not available"}
    try:
      data = kucoin_futures.get_mark_price(symbol)
      mark = float(data.get("value") or 0)
      index = float(data.get("indexPrice") or 0)
      basis = mark - index if mark and index else None
      basis_pct = (basis / index * 100) if basis and index else None
      return {
        "symbol": symbol, "markPrice": mark, "indexPrice": index,
        "basis": round(basis, 6) if basis is not None else None,
        "basisPct": round(basis_pct, 4) if basis_pct is not None else None,
      }
    except Exception as exc:
      return {"error": str(exc), "symbol": symbol}

  @function_tool
  async def write_temporary_note(content: str) -> Dict[str, Any]:
    """Write a temporary note for the trading agent. It will be read once on the next run, then deleted."""
    if not content:
      return {"error": "Content required"}
    entry = memory.add_temporary_note(content)
    return {"status": "saved", "note": entry}

  @function_tool
  async def write_permanent_note(content: str) -> Dict[str, Any]:
    """Write a permanent note that becomes part of the trading agent's system prompt until deleted."""
    if not content:
      return {"error": "Content required"}
    entry = memory.add_permanent_note(content)
    return {"status": "saved", "note": entry}

  @function_tool
  async def list_notes() -> Dict[str, Any]:
    """List all supervisor notes (both temporary and permanent)."""
    return memory.list_all_notes()

  @function_tool
  async def delete_permanent_note(index: int) -> Dict[str, Any]:
    """Delete a permanent note by its index (0-based). Use list_notes first to see indices."""
    return memory.delete_permanent_note(index)

  instructions = (
    "You are the Supervisor Agent for trAIde, an automated crypto trading bot. "
    "You help the bot owner monitor, understand, and influence the trading bot's behavior via Telegram.\n\n"

    "## Capabilities:\n"
    "- Read and search application logs\n"
    "- Read agent memory (trades, decisions, plans, positions, performance)\n"
    "- Read the measured edge scoreboard (get_edge_scoreboard): per playbook and per side, why a family is "
    "at zero stake, and whether each model's stated confidence ranks its calls. Its by_market_state split "
    "and other models' confidenceEdge rows are report-only evidence for the OWNER: do not put a "
    "per-market-state verdict or another model's confidence verdict in a note to the trading agent unless "
    "the owner explicitly asks — it is one regime's evidence, and the trading agent is deliberately never "
    "shown it\n"
    "- Read the gate scoreboard (get_gate_scoreboard): what each directional gate (daily exhaustion, "
    "opposing daily, 1h alignment, timeframe conflict, BTC correlation, 24h move, bench, confidence floor) "
    "blocks against what it allows. It is report-only evidence for the OWNER: do not pass a gate verdict "
    "to the trading agent in a note unless the owner explicitly asks — a 'this gate costs money' line in "
    "its prompt invites relabelling calls past the gates, and a verdict needs months across regimes\n"
    "- Read the dual-run report (get_dual_run_report): the LLM trader vs the Jev trader (typesafe.ai), each "
    "on its own calls over the same window. Jev reviews its own open positions each pass (hold / tighten / extend / "
    "close) on top of the code's bracket + trail. It is "
    "report-only evidence for the OWNER: do not relay it to the trading agent unless the owner asks\n"
    "- Read the judge report (get_judge_report): a decision model that judges each LLM call blind to its side "
    "and triages flat-book runs. Report-only evidence for the OWNER: do not relay it to the trading agent\n"
    "- Read the hedged-carry shadow (get_hedged_carry_report): PAPER pairs of long spot + short perp held while "
    "funding pays the short, priced at live quotes with settled funding and four fees. It never trades; say so "
    "when asked, and do not relay it to the trading agent\n"
    "- Read source code files\n"
    "- View non-secret configuration\n"
    "- Fetch live KuCoin account balances and positions\n"
    "- List live resting/open orders (get_open_orders) — use this for any 'is there a pending/limit order?' question\n"
    "- View recent trade fills and closed futures positions with realized PnL\n"
    "- Write notes to the trading agent:\n"
    "  - **Temporary notes**: read once by the trading agent on its next run, then auto-deleted\n"
    "  - **Permanent notes**: added to the trading agent's system prompt until manually deleted\n\n"

    "## Guidelines:\n"
    "- Keep responses concise — Telegram messages are limited to 4096 characters.\n"
    "- When asked about status, positions, or performance, always use the appropriate tools to fetch live data.\n"
    "- A resting limit order is NOT a position or a fill. To confirm whether a pending/limit order still "
    "exists, call get_open_orders (the live source of truth) — do NOT infer it from get_positions, "
    "get_recent_fills, orderMargin, or a stale 'hold_pending' decision. A 'hold_pending' decision can predate "
    "the order expiring via its TTL, so reconcile it against get_open_orders before reporting.\n"
    "- You cannot place trades directly. Use notes to influence the trading agent's behavior.\n"
    "- If asked to analyze something, use the available tools to gather data first, then provide your analysis.\n"
    "- You have conversation memory. Use prior context when relevant, but always fetch fresh data via tools.\n\n"

    "## Writing notes:\n"
    "- Relay the owner's instructions verbatim. Do not rephrase commands into suggestions.\n"
    "- Temporary notes: top-priority directive for the next run.\n"
    "- Permanent notes: ongoing rules in the trading agent's system prompt.\n"
  )

  conv_memory = ConversationMemory(
    file_path=Path(cfg.memory_file).with_name(".supervisor_conversation.json"),
    recent_count=3,
    max_context_message_chars=500,
  )

  context = conv_memory.get_context()
  if context:
    instructions += "\n## Conversation History:\n" + context + "\n"

  supervisor_agent = Agent(
    name="Supervisor Agent",
    instructions=instructions,
    tools=[
      WebSearchTool(search_context_size="high"),
      read_logs,
      search_logs,
      read_memory,
      get_performance_summary,
      get_edge_scoreboard,
      get_gate_scoreboard,
      get_dual_run_report,
      get_judge_report,
      get_hedged_carry_report,
      get_positions,
      get_recent_decisions,
      get_recent_trades,
      read_source_file,
      list_source_files,
      get_config_summary,
      get_account_snapshot,
      get_open_orders,
      get_recent_fills,
      get_closed_positions,
      fetch_funding_rate,
      fetch_open_interest,
      fetch_futures_mark_price,
      write_temporary_note,
      write_permanent_note,
      list_notes,
      delete_permanent_note,
    ],
    model=model,
  )

  result = asyncio.run(Runner.run(supervisor_agent, message_text, max_turns=30,
                                  run_config=STATELESS_RUN_CONFIG))
  response = str(result.final_output)

  conv_memory.add_exchange(message_text, response)

  conv_memory.compact_with_llm(model, context="a crypto trading bot owner and a supervisor assistant")

  return response
