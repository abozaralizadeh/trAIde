from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

import requests

from .config import AppConfig

RestMethod = Literal["GET", "POST", "DELETE"]


@dataclass
class KucoinAccount:
  id: str
  currency: str
  type: str
  balance: str
  available: str
  holds: str


@dataclass
class KucoinTicker:
  sequence: str
  bestAsk: str
  size: str
  price: str
  bestBidSize: str
  bestBid: str
  bestAskSize: str
  time: int


@dataclass
class KucoinOrderRequest:
  symbol: str
  side: Literal["buy", "sell"]
  type: Literal["market", "limit"]
  size: Optional[str] = None
  funds: Optional[str] = None
  price: Optional[str] = None
  clientOid: Optional[str] = None
  stopPrice: Optional[str] = None
  stopPriceType: Optional[Literal["TP", "MP"]] = None  # TP=trigger when price rises, MP=trigger when price falls


@dataclass
class KucoinOrderResponse:
  orderId: str
  clientOid: Optional[str] = None


@dataclass
class KucoinFuturesOrderRequest:
  symbol: str
  side: Literal["buy", "sell"]
  type: Literal["market", "limit"]
  leverage: str
  size: str
  price: Optional[str] = None
  clientOid: Optional[str] = None
  stop: Optional[Literal["up", "down"]] = None
  stopPriceType: Optional[Literal["TP", "MP", "IP"]] = None  # TP=last price, MP=mark, IP=index (per API)
  stopPrice: Optional[str] = None
  reduceOnly: Optional[bool] = None
  closeOrder: Optional[bool] = None
  takeProfitPrice: Optional[str] = None
  stopLossPrice: Optional[str] = None
  postOnly: Optional[bool] = None
  hidden: Optional[bool] = None
  iceberg: Optional[bool] = None
  visibleSize: Optional[str] = None
  marginMode: Optional[Literal["cross", "isolated", "CROSS", "ISOLATED"]] = None
  autoDeposit: Optional[bool] = None  # required when using isolated to specify auto margin replenishment


@dataclass
class KucoinFuturesOrderResponse:
  orderId: str
  clientOid: Optional[str] = None


def bracket_trigger_prices(side: str, take_profit_price: float, stop_loss_price: float) -> dict:
  """Map a TP/SL bracket to KuCoin st-orders trigger fields (direction-aware). Pure/testable.

  KuCoin's st-orders endpoint arms `triggerStopUpPrice` (fires when price rises to it) and
  `triggerStopDownPrice` (fires when price falls to it). Which is TP vs SL depends on side:
    - LONG (buy):  TP is above entry (up trigger), SL is below entry (down trigger).
    - SHORT (sell): TP is below entry (down trigger), SL is above entry (up trigger).
  """
  tp = float(take_profit_price)
  sl = float(stop_loss_price)
  if (side or "").lower() == "buy":  # long
    return {"triggerStopUpPrice": tp, "triggerStopDownPrice": sl}
  return {"triggerStopUpPrice": sl, "triggerStopDownPrice": tp}  # short


class KucoinClient:
  def __init__(self, cfg: AppConfig) -> None:
    self.api_key = cfg.kucoin.api_key
    self.api_secret = cfg.kucoin.secret
    self.api_passphrase = cfg.kucoin.passphrase
    self.base_url = cfg.kucoin.base_url.rstrip("/")
    self._time_offset_ms = 0
    self._timeout = 15.0

  def with_timeout(self, seconds: float) -> "KucoinClient":
    """A shallow copy whose requests use ``seconds`` as the HTTP timeout (the original keeps 15s).

    For the poll loop's MEASUREMENT reads only (the hedged-carry shadow's spot tickers), the same rule as
    ``KucoinFuturesClient.with_timeout``: a public read on the survival thread costs seconds, never 15s.
    """
    clone = copy.copy(self)
    clone._timeout = max(0.5, float(seconds))
    return clone

  def _timestamp_ms(self) -> int:
    return int(time.time() * 1000 + self._time_offset_ms)

  def _sync_time(self) -> None:
    try:
      resp = requests.get(f"{self.base_url}/api/v1/timestamp", timeout=5)
      if resp.ok:
        server_ms = resp.json().get("data")
        if isinstance(server_ms, (int, float)):
          local_ms = int(time.time() * 1000)
          self._time_offset_ms = int(server_ms) - local_ms
    except Exception:
      pass

  def _sign_headers(self, method: RestMethod, path: str, body: Any | None) -> Dict[str, str]:
    timestamp = str(self._timestamp_ms())
    body_str = json.dumps(body) if body is not None else ""
    prehash = f"{timestamp}{method}{path}{body_str}"

    signature = hmac.new(
      self.api_secret.encode("utf-8"),
      prehash.encode("utf-8"),
      hashlib.sha256,
    ).digest()
    passphrase = hmac.new(
      self.api_secret.encode("utf-8"),
      self.api_passphrase.encode("utf-8"),
      hashlib.sha256,
    ).digest()

    return {
      "KC-API-KEY": self.api_key,
      "KC-API-SIGN": base64.b64encode(signature).decode("utf-8"),
      "KC-API-TIMESTAMP": timestamp,
      "KC-API-PASSPHRASE": base64.b64encode(passphrase).decode("utf-8"),
      "KC-API-KEY-VERSION": "2",
    }

  def _request(
    self,
    method: RestMethod,
    path: str,
    *,
    auth: bool = False,
    query: Optional[Dict[str, str | int | float]] = None,
    body: Any | None = None,
  ) -> Any:
    qs = f"?{requests.compat.urlencode(query)}" if query else ""
    full_path = f"{path}{qs}"
    url = f"{self.base_url}{full_path}"

    def _make_headers() -> Dict[str, str]:
      h = {"Content-Type": "application/json"}
      if auth:
        h.update(self._sign_headers(method, full_path, body))
      return h

    response = requests.request(method, url, headers=_make_headers(), json=body, timeout=getattr(self, "_timeout", 15.0))

    # Retry once on timestamp drift errors after syncing time.
    if not response.ok and response.status_code == 400 and "Invalid KC-API-TIMESTAMP" in response.text:
      self._sync_time()
      response = requests.request(method, url, headers=_make_headers(), json=body, timeout=getattr(self, "_timeout", 15.0))

    # Retry with exponential backoff for transient errors (429, 5xx).
    for delay in (1, 2):
      if response.ok or response.status_code not in (429, 500, 502, 503, 504):
        break
      time.sleep(delay)
      response = requests.request(method, url, headers=_make_headers(), json=body, timeout=getattr(self, "_timeout", 15.0))

    if not response.ok:
      raise RuntimeError(f"Kucoin HTTP {response.status_code}: {response.text}")

    payload = response.json()
    if payload.get("code") != "200000":
      raise RuntimeError(f"Kucoin API error: {payload.get('code')} {payload.get('msg','')}")

    return payload.get("data")

  def get_trade_accounts(self) -> list[KucoinAccount]:
    return self.get_accounts("trade")

  def get_financial_accounts(self) -> list[KucoinAccount]:
    # KuCoin Earn (Financial/Pool-X) balances are not returned by /api/v1/accounts.
    # Try Earn holdings endpoints first, then fall back to the legacy pool account type.
    for path in ("/api/v1/earn/hold-assets", "/api/v1/earn/holdings", "/api/v1/earn/holding"):
      try:
        data = self._request("GET", path, auth=True)
        accounts = self._map_earn_holdings(data)
        if accounts:
          return accounts
      except Exception:
        continue
    return self.get_accounts("pool")

  def get_earn_holdings_raw(self) -> list[dict[str, Any]]:
    """Fetch raw Earn holdings (best-effort) for redeem operations."""
    for path in ("/api/v1/earn/hold-assets", "/api/v1/earn/holdings", "/api/v1/earn/holding"):
      try:
        data = self._request("GET", path, auth=True)
        items: Any = data
        if isinstance(data, dict):
          for key in ("items", "data", "list", "holdings"):
            if isinstance(data.get(key), list):
              items = data.get(key)
              break
        if isinstance(items, list):
          return [item for item in items if isinstance(item, dict)]
      except Exception:
        continue
    return []

  def redeem_earn_for_currency(self, currency: str, amount: float) -> Dict[str, Any]:
    """Redeem Earn holdings for a currency (best-effort)."""
    cur = (currency or "").upper()
    try:
      amt = float(amount or 0)
    except (TypeError, ValueError):
      return {"error": "Invalid amount"}
    if amt <= 0:
      return {"error": "Amount must be positive"}

    holdings = self.get_earn_holdings_raw()
    if not holdings:
      return {"error": "No earn holdings found"}

    def _get_currency(item: dict[str, Any]) -> str:
      return str(item.get("currency") or item.get("coin") or item.get("asset") or item.get("symbol") or "").upper()

    def _get_id(item: dict[str, Any]) -> str:
      return str(item.get("holdingId") or item.get("id") or item.get("orderId") or item.get("holdingID") or "")

    def _get_redeemable(item: dict[str, Any]) -> float:
      return float(
        item.get("redeemableAmount")
        or item.get("available")
        or item.get("redeemable")
        or item.get("holdAmount")
        or item.get("amount")
        or 0
      )

    steps: list[dict[str, Any]] = []
    remaining = amt
    for item in holdings:
      if remaining <= 0:
        break
      if _get_currency(item) != cur:
        continue
      holding_id = _get_id(item)
      if not holding_id:
        continue
      redeemable = _get_redeemable(item)
      if redeemable <= 0:
        continue
      redeem_amt = min(remaining, redeemable)
      result = self._redeem_earn_holding(holding_id, redeem_amt)
      steps.append({"holdingId": holding_id, "amount": redeem_amt, "result": result})
      remaining -= redeem_amt

    if remaining > 0:
      return {"error": "Insufficient redeemable amount", "requested": amt, "remaining": remaining, "steps": steps}
    return {"redeemed": amt, "steps": steps}

  def _redeem_earn_holding(self, holding_id: str, amount: float) -> Dict[str, Any]:
    """Attempt to redeem a specific Earn holding; tries multiple payload shapes."""
    amt = f"{amount}"
    payloads = [
      {"holdingId": holding_id, "amount": amt},
      {"holdingId": holding_id, "redeemAmount": amt},
      {"holdingId": holding_id, "size": amt},
      {"orderId": holding_id, "amount": amt},
    ]
    last_exc: Exception | None = None
    for body in payloads:
      try:
        return self._request("POST", "/api/v1/earn/redeem", auth=True, body=body)
      except Exception as exc:
        last_exc = exc
        continue
    raise last_exc or RuntimeError("Earn redeem failed")

  def _map_earn_holdings(self, data: Any) -> list[KucoinAccount]:
    items: Any = data
    if isinstance(data, dict):
      for key in ("items", "data", "list", "holdings"):
        if isinstance(data.get(key), list):
          items = data.get(key)
          break
    if not isinstance(items, list):
      return []

    accounts: list[KucoinAccount] = []
    for idx, item in enumerate(items):
      if not isinstance(item, dict):
        continue
      currency = (
        item.get("currency")
        or item.get("coin")
        or item.get("asset")
        or item.get("symbol")
      )
      if not currency:
        continue

      balance = (
        item.get("holdAmount")
        or item.get("holding")
        or item.get("amount")
        or item.get("totalAmount")
        or item.get("total")
        or item.get("principal")
        or item.get("balance")
      )
      available = (
        item.get("redeemableAmount")
        or item.get("available")
        or item.get("redeemable")
        or balance
      )
      holds = item.get("locked") or item.get("hold") or "0"

      accounts.append(
        KucoinAccount(
          id=str(item.get("id") or f"earn:{currency}:{idx}"),
          currency=str(currency),
          type="financial",
          balance=str(balance or "0"),
          available=str(available or "0"),
          holds=str(holds or "0"),
        )
      )
    return accounts

  def get_accounts(self, account_type: Optional[str] = None) -> list[KucoinAccount]:
    """Fetch accounts; when account_type is None, returns all (main/trade/margin)."""
    query = {"type": account_type} if account_type else None
    data = self._request(
      "GET",
      "/api/v1/accounts",
      auth=True,
      query=query,
    )
    return [KucoinAccount(**item) for item in data]

  def get_ticker(self, symbol: str) -> KucoinTicker:
    data = self._request(
      "GET",
      "/api/v1/market/orderbook/level1",
      query={"symbol": symbol},
    )
    if not isinstance(data, dict):
      raise RuntimeError(
        f"Kucoin ticker unavailable for {symbol}: level1 endpoint returned {data!r}. "
        "The symbol may be invalid, delisted, suspended, or temporarily unavailable."
      )
    return KucoinTicker(**data)

  def get_candles(
    self,
    symbol: str,
    *,
    interval: str = "1min",
    start_at: Optional[int] = None,
    end_at: Optional[int] = None,
  ) -> list[list[str]]:
    """Fetch recent candles. Interval examples: 1min, 5min, 15min, 1hour."""
    query: Dict[str, str | int] = {"symbol": symbol, "type": interval}
    if start_at is not None:
      query["startAt"] = start_at
    if end_at is not None:
      query["endAt"] = end_at

    data = self._request(
      "GET",
      "/api/v1/market/candles",
      query=query,
    )
    # API returns list of [time, open, close, high, low, volume, turnover].
    return data

  def get_all_tickers(self) -> list[Dict[str, Any]]:
    """Every spot pair's best bid/ask (``buy``/``sell``) and top sizes, 24h stats and taker fee rate x
    coefficient (public /api/v1/market/allTickers, ~0.5MB; the hedged-carry shadow reads it per scan)."""
    data = self._request("GET", "/api/v1/market/allTickers")
    rows = data.get("ticker") if isinstance(data, dict) else None
    return rows if isinstance(rows, list) else []

  def list_symbols(self) -> list[Dict[str, Any]]:
    """Every spot symbol with its trading flags (public /api/v2/symbols; ~0.7MB — callers cache it)."""
    data = self._request("GET", "/api/v2/symbols")
    return data if isinstance(data, list) else []

  def get_symbol_info(self, symbol: str) -> Dict[str, Any]:
    """Fetch symbol details (baseIncrement, quoteIncrement, baseMinSize, etc.)."""
    data = self._request("GET", "/api/v2/symbols", query={"symbol": symbol})
    if isinstance(data, list) and data:
      return data[0]
    if isinstance(data, dict):
      return data
    return {}

  def get_orderbook_levels(self, symbol: str, depth: int = 20) -> Dict[str, Any]:
    """Fetch level2 orderbook snapshot. Depth must be 20 or 100."""
    depth_allowed = 20 if depth <= 20 else 100
    path = "/api/v1/market/orderbook/level2_20" if depth_allowed == 20 else "/api/v1/market/orderbook/level2_100"
    return self._request(
      "GET",
      path,
      query={"symbol": symbol},
    )

  def transfer_funds(
    self,
    *,
    currency: str,
    amount: float,
    from_account: str,
    to_account: str,
    client_oid: Optional[str] = None,
  ) -> Dict[str, Any]:
    """Transfer funds between internal accounts (spot/futures/unified) with universal transfer, falling back if needed."""
    def _normalize_universal(account: str) -> str:
      acct = (account or "").lower()
      mapping = {
        "trade": "TRADE",
        "spot": "TRADE",
        "main": "MAIN",
        "funding": "MAIN",
        "margin": "MARGIN",
        "contract": "CONTRACT",
        "futures": "CONTRACT",
        "financial": "POOLED",
        "pool": "POOLED",
        "pool-x": "POOLED",
        "unified": "UNIFIED",
      }
      return mapping.get(acct, acct.upper())

    def _normalize_legacy(account: str) -> str:
      acct = (account or "").lower()
      mapping = {
        "trade": "trade",
        "spot": "trade",
        "main": "main",
        "funding": "main",
        "margin": "margin",
        "financial": "pool",
        "pool": "pool",
        "pool-x": "pool",
        "contract": "contract",
        "futures": "contract",
      }
      return mapping.get(acct, acct)

    base_oid = client_oid or str(int(time.time() * 1000))
    cur = currency.upper()
    amt = f"{amount}"
    from_u = _normalize_universal(from_account)
    to_u = _normalize_universal(to_account)
    from_l = _normalize_legacy(from_account)
    to_l = _normalize_legacy(to_account)

    def _universal(from_type: str, to_type: str, oid: str) -> Dict[str, Any]:
      payload = {
        "clientOid": oid,
        "currency": cur,
        "amount": amt,
        "type": "INTERNAL",
        "fromAccountType": from_type,
        "toAccountType": to_type,
      }
      return self._request(
        "POST",
        "/api/v3/accounts/universal-transfer",
        auth=True,
        body=payload,
      )

    def _inner(from_type: str, to_type: str, oid: str) -> Dict[str, Any]:
      legacy_body = {
        "clientOid": oid,
        "currency": cur,
        "from": from_type,
        "to": to_type,
        "amount": amt,
      }
      return self._request(
        "POST",
        "/api/v2/accounts/inner-transfer",
        auth=True,
        body=legacy_body,
      )

    # Financial (POOLED/POOL) is not accepted by universal transfer on many keys.
    if "POOLED" in (from_u, to_u):
      # Bridge financial <-> futures through spot (trade), since inner-transfer does not support contract.
      if from_u == "POOLED" and to_u == "CONTRACT":
        step1 = _inner("pool", "trade", f"{base_oid}-1")
        step2 = _universal("TRADE", "CONTRACT", f"{base_oid}-2")
        return {"bridge": "financial->trade->futures", "steps": [step1, step2]}
      if from_u == "CONTRACT" and to_u == "POOLED":
        step1 = _universal("CONTRACT", "TRADE", f"{base_oid}-1")
        step2 = _inner("trade", "pool", f"{base_oid}-2")
        return {"bridge": "futures->trade->financial", "steps": [step1, step2]}

      # Otherwise prefer inner-transfer for pool/main/trade/margin.
      return _inner(from_l, to_l, base_oid)

    # Default path: try universal transfer, then fallback to inner-transfer when possible.
    try:
      return _universal(from_u, to_u, base_oid)
    except Exception as exc:
      if from_l == "contract" or to_l == "contract":
        # Inner transfer does not support contract accounts; re-raise original error.
        raise exc
      try:
        return _inner(from_l, to_l, base_oid)
      except Exception:
        # Re-raise original failure for easier debugging if fallback also fails.
        raise exc

  def place_order(self, order: KucoinOrderRequest) -> KucoinOrderResponse:
    payload = {k: v for k, v in order.__dict__.items() if v is not None}
    data = self._request(
      "POST",
      "/api/v1/orders",
      auth=True,
      body=payload,
    )
    order_id = data.get("orderId") if isinstance(data, dict) else None
    client_oid = data.get("clientOid") if isinstance(data, dict) else None
    return KucoinOrderResponse(orderId=order_id or "", clientOid=client_oid or payload.get("clientOid"))

  def get_base_fee(self) -> Dict[str, Any]:
    """Fetch base fee (maker/taker) for spot."""
    return self._request(
      "GET",
      "/api/v1/base-fee",
      auth=True,
    ) or {}

  def place_stop_order(self, order: KucoinOrderRequest) -> KucoinOrderResponse:
    """Place a spot stop order (KuCoin stop-order endpoint)."""
    payload = {k: v for k, v in order.__dict__.items() if v is not None}
    data = self._request(
      "POST",
      "/api/v1/stop-order",
      auth=True,
      body=payload,
    )
    order_id = data.get("orderId") if isinstance(data, dict) else None
    client_oid = data.get("clientOid") if isinstance(data, dict) else None
    return KucoinOrderResponse(orderId=order_id or "", clientOid=client_oid or payload.get("clientOid"))

  def cancel_stop_order(self, order_id: Optional[str] = None, client_oid: Optional[str] = None) -> Dict[str, Any]:
    """Cancel a spot stop order by orderId or clientOid."""
    query: Dict[str, str] = {}
    if order_id:
      query["orderId"] = order_id
    if client_oid:
      query["clientOid"] = client_oid
    try:
      return self._request(
        "DELETE",
        "/api/v1/stop-order",
        auth=True,
        query=query or None,
      )
    except Exception as exc:
      # Fallback to explicit cancel endpoint (some accounts require this path)
      try:
        return self._request(
          "DELETE",
          "/api/v1/stop-order/cancel",
          auth=True,
          query=query or None,
        )
      except Exception:
        raise exc

  def list_stop_orders(self, status: str = "active", symbol: Optional[str] = None) -> list[Dict[str, Any]]:
    """List spot stop orders (default: active)."""
    query: Dict[str, str] = {"status": status}
    if symbol:
      query["symbol"] = symbol
    data = self._request(
      "GET",
      "/api/v1/stop-order",
      auth=True,
      query=query,
    )
    # API may return {"items":[...]} or list; normalize
    if isinstance(data, dict) and "items" in data:
      return data.get("items") or []
    return data or []

  def list_orders(self, status: str = "active", symbol: Optional[str] = None, side: Optional[str] = None) -> list[Dict[str, Any]]:
    """List spot limit orders. status: 'active' (pending) or 'done' (filled/cancelled)."""
    query: Dict[str, Any] = {"status": status}
    if symbol:
      query["symbol"] = symbol
    if side:
      query["side"] = side
    data = self._request("GET", "/api/v1/orders", auth=True, query=query)
    if isinstance(data, dict) and "items" in data:
      return data.get("items") or []
    return data or []

  def cancel_order(self, order_id: str) -> Dict[str, Any]:
    """Cancel a spot limit order by orderId."""
    data = self._request("DELETE", f"/api/v1/orders/{order_id}", auth=True)
    return data or {}

  def get_fills(self, symbol: Optional[str] = None, order_id: Optional[str] = None, side: Optional[str] = None, page: int = 1, page_size: int = 50) -> list[Dict[str, Any]]:
    """Get recent spot fills (up to 7 days). Returns trade executions including those from triggered stops."""
    query: Dict[str, Any] = {"currentPage": page, "pageSize": page_size}
    if symbol:
      query["symbol"] = symbol
    if order_id:
      query["orderId"] = order_id
    if side:
      query["side"] = side
    data = self._request(
      "GET",
      "/api/v1/fills",
      auth=True,
      query=query,
    )
    if isinstance(data, dict) and "items" in data:
      return data.get("items") or []
    return data or []


class KucoinFuturesClient:
  def __init__(self, cfg: AppConfig) -> None:
    # Futures use the same credentials as spot; only the base URL and enable flag differ.
    self.api_key = cfg.kucoin.api_key
    self.api_secret = cfg.kucoin.secret.encode("utf-8")
    self.api_passphrase = cfg.kucoin.passphrase.encode("utf-8")
    self.base_url = cfg.kucoin_futures.base_url.rstrip("/")
    self._time_offset_ms = 0
    self._timeout = 15.0

  def with_timeout(self, seconds: float) -> "KucoinFuturesClient":
    """A shallow copy whose requests use ``seconds`` as the HTTP timeout (the original keeps 15s).

    For the poll loop's MEASUREMENT reads only (probe marks, funding history, 1m bars, the carry clock):
    they run on the survival thread, so a hanging public endpoint must cost a few seconds there, not
    the 15s an order or position call is allowed (2026-09-25 review). Never used for order paths.
    """
    clone = copy.copy(self)
    clone._timeout = max(0.5, float(seconds))
    return clone

  def _timestamp_ms(self) -> int:
    return int(time.time() * 1000 + self._time_offset_ms)

  def _sign_headers(self, method: RestMethod, path: str, body: Any | None) -> Dict[str, str]:
    timestamp = str(self._timestamp_ms())
    body_str = json.dumps(body) if body is not None else ""
    prehash = f"{timestamp}{method}{path}{body_str}"

    signature = hmac.new(self.api_secret, prehash.encode("utf-8"), hashlib.sha256).digest()
    passphrase = hmac.new(self.api_secret, self.api_passphrase, hashlib.sha256).digest()

    return {
      "KC-API-KEY": self.api_key,
      "KC-API-SIGN": base64.b64encode(signature).decode("utf-8"),
      "KC-API-TIMESTAMP": timestamp,
      "KC-API-PASSPHRASE": base64.b64encode(passphrase).decode("utf-8"),
      "KC-API-KEY-VERSION": "2",
    }

  def _request(
    self,
    method: RestMethod,
    path: str,
    *,
    auth: bool = False,
    query: Optional[Dict[str, str | int | float]] = None,
    body: Any | None = None,
  ) -> Any:
    qs = f"?{requests.compat.urlencode(query)}" if query else ""
    full_path = f"{path}{qs}"
    url = f"{self.base_url}{full_path}"

    headers = {"Content-Type": "application/json"}
    if auth:
      headers.update(self._sign_headers(method, full_path, body))

    timeout = getattr(self, "_timeout", 15.0)
    response = requests.request(method, url, headers=headers, json=body, timeout=timeout)
    if not response.ok:
      if response.status_code == 400 and "Invalid KC-API-TIMESTAMP" in response.text:
        self._sync_time()
        headers = {"Content-Type": "application/json"}
        if auth:
          headers.update(self._sign_headers(method, full_path, body))
        response = requests.request(method, url, headers=headers, json=body, timeout=timeout)
      if not response.ok:
        raise RuntimeError(f"Kucoin Futures HTTP {response.status_code}: {response.text}")

    payload = response.json()
    if payload.get("code") not in ("200000", "200"):  # futures may return 200
      raise RuntimeError(f"Kucoin Futures API error: {payload.get('code')} {payload.get('msg','')}")

    return payload.get("data")

  def _sync_time(self) -> None:
    try:
      resp = requests.get(f"{self.base_url}/api/v1/timestamp", timeout=5)
      if resp.ok:
        server_ms = resp.json().get("data")
        if isinstance(server_ms, (int, float)):
          local_ms = int(time.time() * 1000)
          self._time_offset_ms = int(server_ms) - local_ms
    except Exception:
      pass

  def place_order(self, order: KucoinFuturesOrderRequest) -> KucoinFuturesOrderResponse:
    payload = {k: v for k, v in order.__dict__.items() if v is not None}
    data = self._request(
      "POST",
      "/api/v1/orders",
      auth=True,
      body=payload,
    )
    order_id = data.get("orderId") if isinstance(data, dict) else None
    client_oid = data.get("clientOid") if isinstance(data, dict) else None
    return KucoinFuturesOrderResponse(orderId=order_id or "", clientOid=client_oid or payload.get("clientOid", ""))

  def place_bracket_order(
    self,
    order: KucoinFuturesOrderRequest,
    take_profit_price: float,
    stop_loss_price: float,
    stop_price_type: str = "MP",
  ) -> KucoinFuturesOrderResponse:
    """Place an ENTRY order with TP/SL attached atomically via `/api/v1/st-orders`.

    The exchange arms the take-profit and stop-loss the moment the entry fills — including a
    limit order that fills minutes later between agent runs — so there is no window where the
    position sits unprotected. Not for closes: reduceOnly/closeOrder are incompatible with
    attached TP/SL and are stripped here.
    """
    payload = {k: v for k, v in order.__dict__.items() if v is not None}
    for k in ("takeProfitPrice", "stopLossPrice", "stop", "stopPrice", "reduceOnly", "closeOrder"):
      payload.pop(k, None)
    payload.update(bracket_trigger_prices(order.side, take_profit_price, stop_loss_price))
    payload["triggerStopUpPrice"] = str(payload["triggerStopUpPrice"])
    payload["triggerStopDownPrice"] = str(payload["triggerStopDownPrice"])
    payload["stopPriceType"] = stop_price_type
    data = self._request("POST", "/api/v1/st-orders", auth=True, body=payload)
    order_id = data.get("orderId") if isinstance(data, dict) else None
    client_oid = data.get("clientOid") if isinstance(data, dict) else None
    return KucoinFuturesOrderResponse(orderId=order_id or "", clientOid=client_oid or payload.get("clientOid", ""))

  def cancel_order(self, order_id: str, symbol: Optional[str] = None) -> Dict[str, Any]:
    """Cancel a futures order (works for stop orders too)."""
    query = {"symbol": symbol} if symbol else None
    return self._request(
      "DELETE",
      f"/api/v1/orders/{order_id}",
      auth=True,
      query=query,
    )

  def list_orders(self, status: str = "active", symbol: Optional[str] = None, side: Optional[str] = None) -> list[Dict[str, Any]]:
    """List futures orders. status: 'active' (pending) or 'done' (filled/cancelled)."""
    query: Dict[str, str] = {"status": status}
    if symbol:
      query["symbol"] = symbol
    if side:
      query["side"] = side
    data = self._request(
      "GET",
      "/api/v1/orders",
      auth=True,
      query=query,
    )
    if isinstance(data, dict) and "items" in data:
      return data.get("items") or []
    return data or []

  def list_stop_orders(self, status: str = "active", symbol: Optional[str] = None) -> list[Dict[str, Any]]:
    """List futures stop orders (active or done)."""
    query: Dict[str, str] = {"status": status}
    if symbol:
      query["symbol"] = symbol
    data = self._request(
      "GET",
      "/api/v1/stopOrders",
      auth=True,
      query=query,
    )
    if isinstance(data, dict) and "items" in data:
      return data.get("items") or []
    return data or []

  def get_account_overview(self, currency: str = "USDT") -> Dict[str, Any]:
    """Fetch futures account overview for a given currency (default USDT)."""
    data = self._request(
      "GET",
      "/api/v1/account-overview",
      auth=True,
      query={"currency": currency},
    )
    return data or {}

  def get_position(self, symbol: str) -> Dict[str, Any]:
    """Fetch futures position for a symbol to detect margin mode (cross/isolated)."""
    return self._request(
      "GET",
      "/api/v1/position",
      auth=True,
      query={"symbol": symbol},
    ) or {}

  def list_positions(self, status: Optional[str] = None) -> list[Dict[str, Any]]:
    """List all futures positions (optionally by status)."""
    query: Dict[str, str] = {}
    if status:
      query["status"] = status
    data = self._request(
      "GET",
      "/api/v1/positions",
      auth=True,
      query=query or None,
    )
    if isinstance(data, dict) and "items" in data:
      return data.get("items") or []
    return data or []

  def set_leverage(self, symbol: str, leverage: float) -> Dict[str, Any]:
    """Set leverage for a futures symbol (v2 endpoint)."""
    body = {"symbol": symbol, "leverage": str(int(leverage))}
    return self._request(
      "POST",
      "/api/v2/changeCrossUserLeverage",
      auth=True,
      body=body,
    )

  def get_leverage(self, symbol: str) -> Dict[str, Any]:
    """Get current leverage setting for a futures symbol (v2 endpoint)."""
    return self._request(
      "GET",
      "/api/v2/getCrossUserLeverage",
      auth=True,
      query={"symbol": symbol},
    )

  def set_margin_mode(self, symbol: str, margin_mode: str) -> Dict[str, Any]:
    """Set margin mode (CROSS/ISOLATED) for a futures symbol (v2 endpoint)."""
    mode_norm = margin_mode.upper()
    body: Dict[str, Any] = {"symbol": symbol, "marginMode": mode_norm}
    return self._request(
      "POST",
      "/api/v2/position/changeMarginMode",
      auth=True,
      body=body,
    )

  def get_fills(self, symbol: Optional[str] = None, order_id: Optional[str] = None, side: Optional[str] = None, page: int = 1, page_size: int = 50) -> list[Dict[str, Any]]:
    """Get recent futures fills. Returns trade executions including those from triggered stops."""
    query: Dict[str, Any] = {"currentPage": page, "pageSize": page_size}
    if symbol:
      query["symbol"] = symbol
    if order_id:
      query["orderId"] = order_id
    if side:
      query["side"] = side
    data = self._request(
      "GET",
      "/api/v1/fills",
      auth=True,
      query=query,
    )
    if isinstance(data, dict) and "items" in data:
      return data.get("items") or []
    return data or []

  def get_position_history(self, symbol: Optional[str] = None, page: int = 1, page_size: int = 50) -> list[Dict[str, Any]]:
    """Get closed position history with realized PnL."""
    query: Dict[str, Any] = {"currentPage": page, "pageSize": page_size}
    if symbol:
      query["symbol"] = symbol
    data = self._request(
      "GET",
      "/api/v1/history-positions",
      auth=True,
      query=query,
    )
    if isinstance(data, dict) and "items" in data:
      return data.get("items") or []
    return data or []

  # ── Market data (no auth) ─────────────────────────────────────────

  def get_contract_detail(self, symbol: str) -> Dict[str, Any]:
    """Get contract specs: multiplier, tickSize, maxLeverage, fundingFeeRate, openInterest, markPrice, etc."""
    data = self._request("GET", f"/api/v1/contracts/{symbol}")
    return data or {}

  def list_active_contracts(self) -> list[Dict[str, Any]]:
    """List all active futures contracts."""
    data = self._request("GET", "/api/v1/contracts/active")
    return data or []

  def get_all_tickers(self) -> list[Dict[str, Any]]:
    """Every contract's best bid/ask and top sizes in CONTRACTS (public /api/v1/allTickers, ~0.2MB)."""
    data = self._request("GET", "/api/v1/allTickers")
    return data if isinstance(data, list) else []

  def get_funding_rate(self, symbol: str) -> Dict[str, Any]:
    """Get current funding rate and predicted next rate."""
    data = self._request("GET", f"/api/v1/funding-rate/{symbol}/current")
    return data or {}

  def get_funding_rate_history(self, symbol: str, start_at: Optional[int] = None, end_at: Optional[int] = None) -> list[Dict[str, Any]]:
    """Get historical funding rates. Times are in milliseconds."""
    query: Dict[str, Any] = {"symbol": symbol}
    if start_at is not None:
      query["from"] = start_at
    if end_at is not None:
      query["to"] = end_at
    data = self._request("GET", "/api/v1/contract/funding-rates", query=query)
    if isinstance(data, list):
      return data
    if isinstance(data, dict) and "dataList" in data:
      return data.get("dataList") or []
    return data or []

  def get_mark_price(self, symbol: str) -> Dict[str, Any]:
    """Get current mark price, index price, and granularity."""
    data = self._request("GET", f"/api/v1/mark-price/{symbol}/current")
    return data or {}

  def get_orderbook(self, symbol: str, depth: int = 20) -> Dict[str, Any]:
    """Get futures level2 orderbook snapshot. Depth: 20 or 100."""
    path = "/api/v1/level2/depth20" if depth <= 20 else "/api/v1/level2/depth100"
    data = self._request("GET", path, query={"symbol": symbol})
    return data or {}

  def get_trade_history(self, symbol: str) -> list[Dict[str, Any]]:
    """Public taker tape: the last 100 executed trades, each carrying the aggressor's `side`.

    This is the only KuCoin endpoint that exposes buy/sell aggression — futures klines return
    `[ts, o, c, h, l, volume, turnover]` with no taker split, unlike some other venues. Public, so
    no auth and no account exposure. `size` is in CONTRACTS (not base units) and `ts` is in
    nanoseconds; see `analytics.taker_flow_summary`, which is the only thing that should parse it.
    """
    data = self._request("GET", "/api/v1/trade/history", query={"symbol": symbol})
    return data if isinstance(data, list) else []

  def get_candles(self, symbol: str, granularity: int = 1, start_at: Optional[int] = None, end_at: Optional[int] = None) -> list[list]:
    """Get futures OHLCV candles. Granularity in minutes: 1,5,15,30,60,120,240,480,720,1440,10080."""
    query: Dict[str, Any] = {"symbol": symbol, "granularity": granularity}
    if start_at is not None:
      query["from"] = start_at
    if end_at is not None:
      query["to"] = end_at
    data = self._request("GET", "/api/v1/kline/query", query=query)
    if isinstance(data, list):
      return data
    return []
