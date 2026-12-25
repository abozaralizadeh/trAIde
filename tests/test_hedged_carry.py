"""The hedged cash-and-carry shadow (src/hedged_carry.py): virtual spot+perp pairs, never an order."""
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import pytest

from src import hedged_carry as hc
from src.config import HedgedCarryConfig

SRC = Path(__file__).resolve().parents[1] / "src"
NOW = 1_800_000_000.0


# ── fixtures: the three public payloads, shaped like KuCoin's ───────────────

def _contract(sym="SOLUSDTM", *, rate_now=0.0012, rate_last=0.0015, next_ts=NOW + 3 * 3600, gran_h=8,
              mult=0.1, lot=1, taker=0.0006, mmr=0.01, status="Open", inverse=False):
  return {
    "symbol": sym, "status": status, "isInverse": inverse, "quoteCurrency": "USDT",
    "fundingFeeRate": rate_now, "lastTimeFundingRate": rate_last,
    "nextFundingRateDateTime": int(next_ts * 1000), "nextFundingRateTime": int((next_ts - NOW) * 1000),
    "currentFundingRateGranularity": gran_h * 3_600_000, "multiplier": mult, "lotSize": lot,
    "takerFeeRate": taker, "maintainMargin": mmr,
  }


def _spot(sym="SOL-USDT", *, bid=99.99, ask=100.01, size=1000, taker="0.001", coef="1"):
  return {"symbol": sym, "buy": str(bid), "sell": str(ask), "bestBidSize": str(size), "bestAskSize": str(size),
          "takerFeeRate": taker, "takerCoefficient": coef}


def _fut(sym="SOLUSDTM", *, bid=100.10, ask=100.12, size=500):
  return {"symbol": sym, "bestBidPrice": str(bid), "bestAskPrice": str(ask), "bestBidSize": size, "bestAskSize": size}


def _quotes(**kw):
  c = kw.pop("contract", {})
  s = kw.pop("spot", {})
  f = kw.pop("fut", {})
  return hc.parse_quotes([_contract(**c)], [_spot(**s)], [_fut(**f)], kw.pop("now", NOW))


def _q(**kw):
  return _quotes(**kw)["SOLUSDTM"]


# ── parse_quotes ────────────────────────────────────────────────────────────

class TestParseQuotes:
  def test_reads_both_books_fees_rates_and_clock(self):
    q = _q()
    assert q["spot"] == "SOL-USDT"
    assert (q["spotBid"], q["spotAsk"], q["perpBid"], q["perpAsk"]) == (99.99, 100.01, 100.10, 100.12)
    assert q["spotFee"] == pytest.approx(0.001) and q["perpFee"] == pytest.approx(0.0006)
    assert (q["rateLast"], q["rateNow"]) == (0.0015, 0.0012)
    assert q["nextSettleTs"] == pytest.approx(NOW + 3 * 3600)
    assert q["intervalH"] == 8

  def test_spot_fee_class_coefficient_is_applied(self):
    assert _q(spot={"coef": "3"})["spotFee"] == pytest.approx(0.003)

  def test_btc_perp_maps_to_its_spot_pair(self):
    quotes = hc.parse_quotes([_contract("XBTUSDTM")], [_spot("BTC-USDT")], [_fut("XBTUSDTM")], NOW)
    assert quotes["XBTUSDTM"]["spot"] == "BTC-USDT"

  @pytest.mark.parametrize("contract,spot,fut", [
    ({"status": "Paused"}, {}, {}),
    ({"inverse": True}, {}, {}),
    ({}, {"bid": 0}, {}),                     # one-sided spot book
    ({}, {"bid": 101, "ask": 100}, {}),       # crossed spot book
    ({}, {}, {"bid": 100.2, "ask": 100.1}),   # crossed perp book
    ({}, {"taker": None}, {}),                # no fee: the pair cannot be costed
  ])
  def test_unpriceable_contracts_are_left_out(self, contract, spot, fut):
    assert _quotes(contract=contract, spot=spot, fut=fut) == {}

  def test_a_contract_without_a_spot_pair_is_left_out(self):
    assert hc.parse_quotes([_contract("1000BONKUSDTM")], [_spot("BONK-USDT")], [_fut("1000BONKUSDTM")], NOW) == {}

  def test_reachability_false_drops_none_keeps(self):
    args = ([_contract()], [_spot()], [_fut()], NOW)
    assert hc.parse_quotes(*args, reachable=lambda f, quoted: False) == {}
    assert "SOLUSDTM" in hc.parse_quotes(*args, reachable=lambda f, quoted: None)
    seen = {}
    hc.parse_quotes(*args, reachable=lambda f, quoted: seen.setdefault("quoted", quoted) and True)
    assert seen["quoted"] == {"SOL-USDT"}

  def test_a_stale_absolute_settlement_time_falls_back_to_the_countdown(self):
    c = _contract()
    c["nextFundingRateDateTime"] = int((NOW - 3600) * 1000)
    c["nextFundingRateTime"] = 600_000
    q = hc.parse_quotes([c], [_spot()], [_fut()], NOW)["SOLUSDTM"]
    assert q["nextSettleTs"] == pytest.approx(NOW + 600)


# ── the entry rule ──────────────────────────────────────────────────────────

class TestEntryRule:
  def test_round_trip_is_four_fees_plus_both_spreads(self):
    q = _q()
    spread = 0.02 / 100.0 + 0.02 / 100.11
    assert hc.round_trip_cost(q) == pytest.approx(2 * (0.001 + 0.0006) + spread)

  def test_opens_when_the_settled_rate_covers_the_round_trip(self):
    q = _q()
    row, why = hc.entry_check(q, NOW, payments_to_cover=3, notional=25)
    assert why == "open"
    assert row["entrySpot"] == 100.01 and row["entryPerp"] == 100.10    # taker prices: spot ask, perp bid
    assert row["lots"] == 2 and row["baseQty"] == pytest.approx(0.2)    # 0.1 SOL per lot at ~100 inside 25
    assert row["coverPayments"] == pytest.approx(hc.round_trip_cost(q) / 0.0015, rel=1e-3)

  def test_below_the_bar_stays_out(self):
    q = _q(contract={"rate_last": 0.0005})
    assert hc.entry_check(q, NOW, payments_to_cover=3, notional=25) == (None, "below")

  def test_the_bar_scales_with_payments_to_cover(self):
    q = _q(contract={"rate_last": 0.0012})
    assert hc.entry_check(q, NOW, payments_to_cover=2, notional=25)[1] == "below"
    assert hc.entry_check(q, NOW, payments_to_cover=4, notional=25)[1] == "open"

  def test_never_opens_into_a_negative_forming_rate(self):
    q = _q(contract={"rate_now": -0.0001})
    assert hc.entry_check(q, NOW, payments_to_cover=3, notional=25) == (None, "forming_negative")

  def test_negative_funding_is_never_a_hedged_entry(self):
    q = _q(contract={"rate_last": -0.004, "rate_now": -0.004})
    assert hc.entry_check(q, NOW, payments_to_cover=3, notional=25)[1] == "below"

  def test_a_lot_bigger_than_the_notional_cannot_fill(self):
    q = _q(contract={"mult": 1.0})            # one lot = 1 SOL at ~100 > 25
    assert hc.entry_check(q, NOW, payments_to_cover=3, notional=25) == (None, "lot")

  def test_thin_books_cannot_fill(self):
    assert hc.entry_check(_q(spot={"size": 0.1}), NOW, payments_to_cover=3, notional=25) == (None, "depth")
    assert hc.entry_check(_q(fut={"size": 1}), NOW, payments_to_cover=3, notional=25) == (None, "depth")


# ── one pair: marks, funding, parts ─────────────────────────────────────────

def _open_row(**kw):
  row, why = hc.entry_check(_q(**kw), NOW, payments_to_cover=3, notional=25)
  assert why == "open"
  return row


class TestPair:
  def test_a_passed_settlement_goes_on_due_once(self):
    row = _open_row()
    settle = row["nextSettleTs"]
    later = _q(contract={"next_ts": settle + 8 * 3600}, now=settle + 300)
    hc.mark_pair(row, later, settle + 300)
    assert row["due"] == [settle]
    hc.mark_pair(row, later, settle + 600)
    assert row["due"] == [settle]
    assert row["nextSettleTs"] == settle + 8 * 3600

  def test_peak_adverse_tracks_the_perp_against_the_short(self):
    row = _open_row()
    hc.mark_pair(row, _q(fut={"bid": 110.10, "ask": 110.12}), NOW + 900)
    hc.mark_pair(row, _q(fut={"bid": 100.10, "ask": 100.12}), NOW + 1800)
    assert row["peakAdversePct"] == pytest.approx(9.989, abs=0.01)

  def test_settled_funding_is_credited_inside_the_window_only_once(self):
    row = _open_row()
    t1 = NOW + 3 * 3600
    history = [
      {"fundingRate": 0.001, "timepoint": int((NOW - 3600) * 1000)},   # before the open: not ours
      {"fundingRate": 0.001, "timepoint": int(t1 * 1000)},
    ]
    row["due"] = [t1]
    assert hc.credit_settlements(row, history) == 1
    assert hc.credit_settlements(row, history) == 0
    assert row["due"] == []
    expected = 0.001 * row["markPerpMid"] / row["entrySpot"] * 100.0
    assert row["fundingPct"] == pytest.approx(expected)

  def test_a_negative_settlement_is_paid_by_the_short(self):
    row = _open_row()
    hc.credit_settlements(row, [{"fundingRate": -0.002, "timepoint": int((NOW + 3600) * 1000)}])
    assert row["fundingPct"] < 0

  def test_a_settlement_after_the_close_is_not_ours(self):
    row = hc.close_pair(_open_row(), NOW + 3600, "funding_turned")
    assert hc.credit_settlements(row, [{"fundingRate": 0.01, "timepoint": int((NOW + 7200) * 1000)}]) == 0

  def test_parts_add_up(self):
    row = _open_row()
    hc.credit_settlements(row, [{"fundingRate": 0.0015, "timepoint": int((NOW + 3600) * 1000)}])
    closed = hc.close_pair(row, NOW + 7200, "funding_turned",
                           _q(spot={"bid": 101.99, "ask": 102.01}, fut={"bid": 102.05, "ask": 102.07}))
    p = closed["parts"]
    es, ep = 100.01, 100.10
    price = (101.99 - es) / es + (ep - 102.07) / es
    fees = 0.001 * (es + 101.99) / es + 0.0006 * (ep + 102.07) / es
    assert p["pricePct"] == pytest.approx(price * 100, abs=1e-4)
    assert p["feesPct"] == pytest.approx(fees * 100, abs=1e-4)
    assert p["netPct"] == pytest.approx(p["pricePct"] + p["fundingPct"] - p["feesPct"], abs=1e-3)
    assert p["spreadPct"] == pytest.approx(p["basisPct"] - p["pricePct"], abs=1e-3)
    assert p["spreadPct"] > 0                                   # crossing both books always costs


# ── one scan over the book ──────────────────────────────────────────────────

def _scan(state, quotes, now, **kw):
  args = dict(payments_to_cover=3, notional=25, max_open=10, decide_window_sec=960)
  args.update(kw)
  return hc.apply_scan(state, quotes, now, **args)


def _universe(rates):
  contracts = [_contract(f"C{i}USDTM", rate_last=r) for i, r in enumerate(rates)]
  spots = [_spot(f"C{i}-USDT") for i in range(len(rates))]
  futs = [_fut(f"C{i}USDTM") for i in range(len(rates))]
  return hc.parse_quotes(contracts, spots, futs, NOW)


class TestApplyScan:
  def test_opens_the_best_settled_rates_first_up_to_the_cap(self):
    state = hc.new_state(NOW)
    out = _scan(state, _universe([0.0015, 0.004, 0.0025]), NOW, max_open=2)
    assert [r["symbol"] for r in out["opened"]] == ["C1USDTM", "C2USDTM"]
    assert state["lastScan"]["skipped"]["cap"] == 1 and state["lastScan"]["qualifying"] == 3

  def test_holds_a_negative_forming_rate_until_the_last_scan_before_settlement(self):
    state = hc.new_state(NOW)
    _scan(state, _quotes(), NOW)
    early = _quotes(contract={"rate_now": -0.0002, "next_ts": NOW + 2 * 3600})
    assert _scan(state, early, NOW + 900)["closed"] == []
    late = _quotes(contract={"rate_now": -0.0002, "next_ts": NOW + 2 * 3600})
    out = _scan(state, late, NOW + 2 * 3600 - 600)
    assert [r["reason"] for r in out["closed"]] == ["funding_turned"]
    assert state["open"] == {} and len(state["closed"]) == 1

  def test_a_pair_closed_this_scan_is_not_reopened_in_it(self):
    state = hc.new_state(NOW)
    _scan(state, _quotes(), NOW)
    out = _scan(state, _quotes(contract={"rate_now": -0.0002, "next_ts": NOW + 300}), NOW + 60)
    assert out["closed"] and not out["opened"]

  def test_a_pair_that_loses_its_quotes_closes_at_its_last_marks(self):
    state = hc.new_state(NOW)
    _scan(state, _quotes(), NOW)
    for i in range(1, hc._UNPRICED_SCANS):
      assert _scan(state, {}, NOW + 900 * i)["closed"] == []
    out = _scan(state, {}, NOW + 900 * hc._UNPRICED_SCANS)
    assert [r["reason"] for r in out["closed"]] == ["unpriced"]

  def test_closed_pairs_are_capped(self, monkeypatch):
    monkeypatch.setattr(hc, "CLOSED_CAP", 3)
    state = hc.new_state(NOW)
    state["closed"] = [{"symbol": f"X{i}"} for i in range(3)]
    _scan(state, _quotes(), NOW)
    _scan(state, _quotes(contract={"rate_now": -0.0002, "next_ts": NOW + 300}), NOW + 60)
    assert len(state["closed"]) == 3 and state["closed"][-1]["symbol"] == "SOLUSDTM"


# ── the report ──────────────────────────────────────────────────────────────

def _closed_row(net, *, cover=2.5, hours=24.0, adverse=1.0, mmr=0.01, due=()):
  return {"symbol": "SOLUSDTM", "spot": "SOL-USDT", "openTs": NOW, "closeTs": NOW + hours * 3600,
          "parts": {"netPct": net, "fundingPct": net + 0.4, "feesPct": 0.32, "spreadPct": 0.05,
                    "basisPct": -0.03, "pricePct": -0.08},
          "coverPayments": cover, "peakAdversePct": adverse, "mmr": mmr, "due": list(due),
          "credited": [{"ts": int(NOW + 3600), "rate": 0.001, "pct": 0.1}], "reason": "funding_turned",
          "lots": 2, "baseQty": 0.2, "entryRate": 0.0015, "intervalH": 8}


def _report(state, **kw):
  args = dict(mode="shadow", payments_to_cover=3, live_min_n=20, live_min_t=2.0, now=NOW + 10 * 86400)
  args.update(kw)
  return hc.report(state, **args)


FORBIDDEN = re.compile(r"(lots|baseqty|notional|usd|qty|contracts|balance|equity|size)", re.I)


def _walk_keys(obj):
  if isinstance(obj, dict):
    for k, v in obj.items():
      yield k
      yield from _walk_keys(v)
  elif isinstance(obj, list):
    for v in obj:
      yield from _walk_keys(v)


class TestReport:
  def test_off_reports_nothing(self):
    assert hc.report({}, mode="off", payments_to_cover=3, live_min_n=20, live_min_t=2) == {"mode": "off"}

  def test_scores_only_closed_pairs_whose_funding_is_settled(self):
    state = hc.new_state(NOW)
    state["closed"] = [_closed_row(0.2), _closed_row(0.4), _closed_row(9.9, due=[NOW + 3600])]
    rep = _report(state)
    assert rep["closed"]["n"] == 2 and rep["closed"]["pending"] == 1
    assert rep["closed"]["netPct"] == pytest.approx(0.3)
    assert rep["closed"]["perDayInUsePct"] == pytest.approx(0.3)     # 0.6% over two pair-days

  def test_live_review_needs_both_the_count_and_the_t(self):
    state = hc.new_state(NOW)
    state["closed"] = [_closed_row(0.3 + 0.01 * (i % 3)) for i in range(19)]
    assert _report(state)["liveReview"]["ready"] is False             # t is huge, n is 19
    state["closed"].append(_closed_row(0.31))
    assert _report(state)["liveReview"]["ready"] is True
    state["closed"] = [_closed_row(v) for v in [0.5, -0.5] * 10]
    assert _report(state)["liveReview"]["ready"] is False             # n is 20, t is 0

  def test_bands_split_by_entry_rate_against_cost(self):
    state = hc.new_state(NOW)
    state["closed"] = [_closed_row(1.0 if c < 2 else -0.2, cover=c) for c in [1.0, 1.5, 1.8, 2.2, 2.4, 2.6, 2.8, 2.9, 3.0]]
    bands = _report(state)["bands"]
    assert [b["label"] for b in bands] == ["highest rate", "middle", "lowest rate"]
    assert bands[0]["netPct"] == pytest.approx(1.0) and bands[2]["netPct"] == pytest.approx(-0.2)

  def test_survival_is_the_worst_move_against_the_short(self):
    state = hc.new_state(NOW)
    state["closed"] = [_closed_row(0.1, adverse=4.0, mmr=0.01), _closed_row(0.1, adverse=19.0, mmr=0.01)]
    s = _report(state)["survival"]
    assert s["maxAdversePerpPct"] == pytest.approx(19.0)
    assert s["maxSafeLeverage"] == 5                                   # 1 / (0.19 + 0.01)

  def test_open_pairs_are_marked_to_their_exit_quotes(self):
    state = hc.new_state(NOW)
    _scan(state, _quotes(), NOW)
    rep = _report(state, now=NOW + 600)
    assert rep["open"]["n"] == 1
    pair = rep["open"]["pairs"][0]
    assert pair["symbol"] == "SOL-USDT" and pair["netPct"] < 0          # fees and spreads paid, no funding yet

  def test_nothing_published_carries_a_size_or_a_dollar_figure(self):
    state = hc.new_state(NOW)
    state["closed"] = [_closed_row(0.1 * i, cover=1 + i / 10) for i in range(12)]
    _scan(state, _quotes(), NOW)
    rep = _report(state)
    bad = [k for k in _walk_keys(rep) if FORBIDDEN.search(k)]
    assert bad == []
    assert "$" not in json.dumps(rep)

  def test_log_line_says_paper_and_readiness(self):
    state = hc.new_state(NOW)
    state["closed"] = [_closed_row(0.2), _closed_row(0.4)]
    line = hc.log_line(_report(state))
    assert "closed 2" in line and "not ready" in line


# ── the tracker on fake clients ─────────────────────────────────────────────

class FakeMemory:
  def __init__(self):
    self.state = {}
    self.saves = 0

  def hedged_carry_state(self):
    return json.loads(json.dumps(self.state))

  def set_hedged_carry_state(self, state):
    self.saves += 1
    self.state = json.loads(json.dumps(state))
    return True


class FakeFutures:
  def __init__(self, contracts=None, tickers=None, history=None, fail=False):
    self.contracts = contracts if contracts is not None else [_contract()]
    self.tickers = tickers if tickers is not None else [_fut()]
    self.history = history or []
    self.fail = fail
    self.calls = []

  def list_active_contracts(self):
    self.calls.append("contracts")
    if self.fail:
      raise RuntimeError("down")
    return self.contracts

  def get_all_tickers(self):
    self.calls.append("tickers")
    return self.tickers

  def get_funding_rate_history(self, symbol, start_at=None, end_at=None):
    self.calls.append(("history", symbol, start_at, end_at))
    return self.history


class FakeSpot:
  def __init__(self, rows=None):
    self.rows = rows if rows is not None else [_spot()]

  def get_all_tickers(self):
    return self.rows


class Clock:
  def __init__(self, t=NOW):
    self.t = t

  def __call__(self):
    return self.t


class Budget:
  def __init__(self, spent=False):
    self._spent = spent
    self.deferred = 0

  def spent(self):
    return self._spent

  def defer(self, n=1):
    self.deferred += n


def _tracker(fut=None, spot=None, mem=None, clock=None, **cfg):
  conf = replace(HedgedCarryConfig(), mode="shadow", **cfg)
  return hc.HedgedCarryShadow(conf, mem or FakeMemory(), spot or FakeSpot(), fut or FakeFutures(),
                              poll_interval_sec=60, time_fn=clock or Clock())


class TestTracker:
  def test_off_does_nothing(self):
    fut = FakeFutures()
    t = hc.HedgedCarryShadow(HedgedCarryConfig(mode="off"), FakeMemory(), FakeSpot(), fut, time_fn=Clock())
    assert t.step() == {} and fut.calls == []
    assert "no virtual pairs" in t.startup_line()

  def test_scans_opens_and_saves_then_waits_for_the_next_scan(self):
    fut, mem, clock = FakeFutures(), FakeMemory(), Clock()
    t = _tracker(fut, mem=mem, clock=clock)
    out = t.step()
    assert [r["symbol"] for r in out["opened"]] == ["SOLUSDTM"]
    assert "SOLUSDTM" in mem.state["open"] and mem.saves == 1
    clock.t += 300
    assert t.step() == {} and fut.calls.count("contracts") == 1       # 15 min cadence
    clock.t += 700
    t.step()
    assert fut.calls.count("contracts") == 2

  def test_a_spent_budget_makes_no_call(self):
    fut = FakeFutures()
    budget = Budget(spent=True)
    assert _tracker(fut).step(budget) == {} and fut.calls == []
    assert budget.deferred >= 1

  def test_a_failing_scan_backs_off_warns_once_and_never_raises(self, caplog):
    fut, clock = FakeFutures(fail=True), Clock()
    t = _tracker(fut, clock=clock)
    with caplog.at_level("WARNING"):
      assert t.step() == {}
      clock.t += 60
      t.step()
      clock.t += hc._RETRY_SEC
      t.step()
    assert fut.calls.count("contracts") == 2                           # once, then after the backoff
    assert sum("market scan failed" in r.message for r in caplog.records) == 1

  def test_restart_resumes_the_stored_book(self):
    mem, clock = FakeMemory(), Clock()
    _tracker(mem=mem, clock=clock).step()
    clock.t += 60
    fut = FakeFutures()
    t2 = _tracker(fut, mem=mem, clock=clock)
    t2.step()
    assert fut.calls == [] and "SOLUSDTM" in t2.snapshot()["open"]  # same scan window: no rescan, same book

  def test_funding_is_read_from_settled_history_after_the_settlement(self):
    settle = NOW + 3 * 3600
    fut, mem, clock = FakeFutures(), FakeMemory(), Clock()
    t = _tracker(fut, mem=mem, clock=clock)
    t.step()
    fut.contracts = [_contract(next_ts=settle + 8 * 3600)]
    clock.t = settle + 30
    t.step()                                                           # scan: the settlement goes on due
    assert mem.state["open"]["SOLUSDTM"]["due"] == [settle]
    assert not any(isinstance(c, tuple) for c in fut.calls)          # inside the publication lag: not asked yet
    fut.history = [{"symbol": "SOLUSDTM", "fundingRate": 0.0015, "timepoint": int(settle * 1000)}]
    clock.t = settle + 120
    t.step()
    hist = [c for c in fut.calls if isinstance(c, tuple)]
    assert hist and hist[0][1] == "SOLUSDTM" and hist[0][2] == int((NOW + 1) * 1000)
    row = mem.state["open"]["SOLUSDTM"]
    assert row["due"] == [] and row["fundingPct"] > 0

  def test_a_failing_history_read_is_backed_off(self):
    settle = NOW + 3 * 3600
    fut, clock = FakeFutures(), Clock()
    t = _tracker(fut, clock=clock)
    t.step()
    fut.contracts = [_contract(next_ts=settle + 8 * 3600)]
    clock.t = settle + 120
    t.step()

    def boom(*a, **k):
      fut.calls.append(("history-fail",))
      raise RuntimeError("down")
    fut.get_funding_rate_history = boom
    clock.t += 60
    t.step()
    clock.t += 60
    t.step()
    assert sum(1 for c in fut.calls if c == ("history-fail",)) == 1

  def test_a_settlement_the_history_never_lists_is_written_off(self):
    state = hc.new_state(NOW)
    _scan(state, _quotes(), NOW)
    row = state["open"]["SOLUSDTM"]
    row["due"] = [NOW + 100]
    assert hc.write_off_stale(state, NOW + 100 + hc._GIVE_UP_SEC) == 1
    assert row["due"] == [] and row["unmatchedSettlements"] == 1


# ── memory, clients, config ─────────────────────────────────────────────────

class TestStorageAndClients:
  def test_memory_round_trip(self, tmp_path):
    from src.memory import MemoryStore
    m = MemoryStore(str(tmp_path / "m.json"))
    assert m.hedged_carry_state() == {}
    state = hc.new_state(NOW)
    _scan(state, _quotes(), NOW)
    assert m.set_hedged_carry_state(state) is True
    again = MemoryStore(str(tmp_path / "m.json")).hedged_carry_state()
    assert again["open"]["SOLUSDTM"]["entrySpot"] == 100.01

  def test_spot_client_reads_the_all_tickers_list(self):
    from src.kucoin import KucoinClient
    client = KucoinClient.__new__(KucoinClient)
    calls = []
    client._request = lambda method, path, **kw: calls.append((method, path)) or {"time": 1, "ticker": [_spot()]}
    assert client.get_all_tickers()[0]["symbol"] == "SOL-USDT"
    assert calls == [("GET", "/api/v1/market/allTickers")]
    client._request = lambda method, path, **kw: None
    assert client.get_all_tickers() == []

  def test_futures_client_reads_the_all_tickers_list(self):
    from src.kucoin import KucoinFuturesClient
    client = KucoinFuturesClient.__new__(KucoinFuturesClient)
    client._request = lambda method, path, **kw: [_fut()] if path == "/api/v1/allTickers" else None
    assert client.get_all_tickers()[0]["symbol"] == "SOLUSDTM"

  def test_spot_with_timeout_is_a_short_clone_used_by_every_request(self, monkeypatch):
    from src import kucoin as k
    client = k.KucoinClient.__new__(k.KucoinClient)
    client.base_url, client._time_offset_ms, client._timeout = "https://x", 0, 15.0
    seen = []

    class Resp:
      ok, status_code, text = True, 200, ""

      def json(self):
        return {"code": "200000", "data": {"ticker": []}}
    monkeypatch.setattr(k.requests, "request", lambda *a, **kw: seen.append(kw["timeout"]) or Resp())
    short = client.with_timeout(5)
    short.get_all_tickers()
    assert seen == [5.0] and client._timeout == 15.0

  def test_spot_symbol_peek_never_fetches(self):
    from src.tools import _SpotSymbolCache

    class C:
      def list_symbols(self):
        raise AssertionError("peek must not fetch")
    cache, c = _SpotSymbolCache(), C()
    assert cache.peek(c) is None

  def test_loader_default_matches_the_dataclass(self, monkeypatch):
    from src.config import load_config
    for var in ("HEDGED_CARRY_MODE", "HEDGED_CARRY_SCAN_MIN", "HEDGED_CARRY_PAYMENTS_TO_COVER",
                "HEDGED_CARRY_NOTIONAL_USDT", "HEDGED_CARRY_MAX_OPEN", "HEDGED_CARRY_LIVE_MIN_N",
                "HEDGED_CARRY_LIVE_MIN_T"):
      monkeypatch.delenv(var, raising=False)
    assert load_config().hedged_carry == HedgedCarryConfig()
    assert HedgedCarryConfig().mode == "shadow"

  @pytest.mark.parametrize("var,value", [("HEDGED_CARRY_MODE", "live"), ("HEDGED_CARRY_SCAN_MIN", "60"),
                                         ("HEDGED_CARRY_MAX_OPEN", "0"), ("HEDGED_CARRY_NOTIONAL_USDT", "0")])
  def test_invalid_values_are_refused(self, monkeypatch, var, value):
    from src.config import load_config
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError):
      load_config()


# ── wiring and independence ─────────────────────────────────────────────────

class TestWiring:
  def test_the_loop_runs_it_in_the_budgeted_measurement_step(self):
    src = (SRC / "main.py").read_text()
    measure = src.index('_beat("measurement")')
    budget_log = src.index("if _measure_budget.deferred:", measure)
    assert "_hedged_carry.step(_measure_budget)" in src[measure:budget_log]
    assert src.index("_hedged_carry = _make_hedged_carry_shadow(") < measure

  def test_the_loop_builds_it_on_short_timeout_clients_and_the_one_reachability_check(self):
    import inspect
    from src import main
    body = inspect.getsource(main._make_hedged_carry_shadow)
    assert "_measurement_client(kucoin_futures)" in body
    assert "with_timeout" in body and "_MEASURE_TIMEOUT_SEC" in body
    assert "_bot_can_trade(" in body and "_SPOT_SYMBOLS.peek(" in body

  def test_the_factory_builds_a_working_tracker(self):
    from src import main
    from src.config import load_config
    cfg = load_config()
    cfg.hedged_carry = replace(cfg.hedged_carry, mode="shadow")

    class Spot(FakeSpot):
      def with_timeout(self, s):
        self.timeout = s
        return self
    spot = Spot()
    t = main._make_hedged_carry_shadow(cfg, FakeMemory(), spot, FakeFutures(), time_fn=Clock())
    assert spot.timeout == main._MEASURE_TIMEOUT_SEC and t.enabled
    assert t.step()["opened"]

  def test_the_trading_agent_never_sees_it(self):
    for name in ("agent.py", "tools.py"):
      text = (SRC / name).read_text()
      assert "hedged_carry" not in text and "hedgedCarry" not in text and "HedgedCarry" not in text, name

  def test_dashboard_and_supervisor_read_the_report(self, tmp_path):
    from src.config import load_config
    from src.dashboard_publisher import DashboardPublisher
    from src.memory import MemoryStore
    cfg = load_config()
    cfg.hedged_carry = replace(cfg.hedged_carry, mode="shadow")
    m = MemoryStore(str(tmp_path / "m.json"))
    state = hc.new_state(NOW)
    _scan(state, _quotes(), NOW)
    m.set_hedged_carry_state(state)
    block = DashboardPublisher(cfg)._build_hedged_carry(m, cfg)
    assert block["mode"] == "shadow" and block["open"]["n"] == 1
    assert [k for k in _walk_keys(block) if FORBIDDEN.search(k)] == []
    sup = (SRC / "supervisor.py").read_text()
    assert "get_hedged_carry_report," in sup and '"hedgedCarry": self._build_hedged_carry' in (SRC / "dashboard_publisher.py").read_text()


class TestNearest:
  def test_lists_the_pairs_closest_to_paying_their_round_trip(self):
    quotes = _universe([0.0005, 0.004, 0.0025, -0.001])
    near = hc.nearest_pairs(quotes)
    assert [r["symbol"] for r in near] == ["C1-USDT", "C2-USDT", "C0-USDT"]   # negative rates never listed
    assert near[0]["coverPayments"] == pytest.approx(hc.round_trip_cost(quotes["C1USDTM"]) / 0.004, abs=0.01)

  def test_the_scan_keeps_them_and_the_report_and_log_show_them(self):
    state = hc.new_state(NOW)
    _scan(state, _universe([0.0005]), NOW)
    rep = _report(state)
    assert rep["lastScan"]["nearest"][0]["symbol"] == "C0-USDT"
    assert "nearest: C0-USDT pays its round trip in" in hc.log_line(rep)


class TestRanking:
  def test_cheapest_to_cover_goes_first_not_the_highest_rate(self):
    contracts = [_contract("WIDEUSDTM", rate_last=0.006), _contract("TIGHTUSDTM", rate_last=0.003)]
    spots = [_spot("WIDE-USDT", bid=95, ask=105), _spot("TIGHT-USDT")]
    futs = [_fut("WIDEUSDTM"), _fut("TIGHTUSDTM")]
    quotes = hc.parse_quotes(contracts, spots, futs, NOW)
    state = hc.new_state(NOW)
    out = _scan(state, quotes, NOW, max_open=1, payments_to_cover=100)
    assert [r["symbol"] for r in out["opened"]] == ["TIGHTUSDTM"]

  def test_an_empty_record_logs_plainly(self):
    assert "no closed pairs yet" in hc.log_line(_report(hc.new_state(NOW)))


# ── walking the books when the top level is too thin ────────────────────────

def _book(spot_asks=((100.01, 0.05), (100.03, 1)), perp_bids=((100.10, 1), (100.08, 50)),
          spot_bids=((99.99, 0.05), (99.97, 1)), perp_asks=((100.12, 1), (100.14, 50))):
  return {"spotAsks": [list(x) for x in spot_asks], "perpBids": [list(x) for x in perp_bids],
          "spotBids": [list(x) for x in spot_bids], "perpAsks": [list(x) for x in perp_asks]}


class TestBookWalk:
  def test_average_price_of_walking_the_levels(self):
    assert hc.walk_book([[10, 1], [11, 1]], 1.5) == pytest.approx((10 + 5.5) / 1.5)
    assert hc.walk_book([["10", "2"]], 1) == pytest.approx(10)
    assert hc.walk_book([[10, 1]], 2) is None                    # the book runs out
    assert hc.walk_book([], 1) is None and hc.walk_book([[10, 1]], 0) is None

  def test_a_thin_top_fills_at_the_walked_price(self):
    q = _q(spot={"size": 0.05}, fut={"size": 1})                 # 0.2 SOL and 2 lots needed
    assert hc.entry_check(q, NOW, payments_to_cover=3, notional=25) == (None, "depth")
    row, why = hc.entry_check(q, NOW, payments_to_cover=3, notional=25, book=_book())
    assert why == "open" and row["fromBook"] is True
    assert row["entrySpot"] == pytest.approx((0.05 * 100.01 + 0.15 * 100.03) / 0.2)
    assert row["entryPerp"] == pytest.approx((1 * 100.10 + 1 * 100.08) / 2)
    assert row["estCostPct"] > hc.round_trip_cost(q) * 100       # walking costs more than the top

  def test_too_costly_to_walk_is_its_own_reason(self):
    q = _q(spot={"size": 0.05}, fut={"size": 1})
    deep = _book(spot_asks=((100.01, 0.05), (103.0, 1)))
    assert hc.entry_check(q, NOW, payments_to_cover=3, notional=25, book=deep) == (None, "depth_cost")

  def test_books_that_run_out_still_cannot_fill(self):
    q = _q(spot={"size": 0.05}, fut={"size": 1})
    assert hc.entry_check(q, NOW, payments_to_cover=3, notional=25, book=_book(spot_asks=((100.01, 0.05),)))[1] == "depth"

  def test_the_close_walks_the_books_for_the_pairs_own_size(self):
    row = _open_row()
    closed = hc.close_pair(row, NOW + 3600, "funding_turned", book=_book())
    assert closed["exitFromBook"] is True
    assert closed["exitSpot"] == pytest.approx((0.05 * 99.99 + 0.15 * 99.97) / 0.2)
    assert closed["exitPerp"] == pytest.approx((1 * 100.12 + 1 * 100.14) / 2)
    top = hc.close_pair(_open_row(), NOW + 3600, "funding_turned")
    assert closed["parts"]["spreadPct"] > top["parts"]["spreadPct"]

  def test_a_scan_walks_only_a_few_thin_candidates(self):
    rates = [0.004] * 8
    contracts = [_contract(f"C{i}USDTM", rate_last=r) for i, r in enumerate(rates)]
    spots = [_spot(f"C{i}-USDT", size=0.05) for i in range(len(rates))]
    futs = [_fut(f"C{i}USDTM", size=1) for i in range(len(rates))]
    quotes = hc.parse_quotes(contracts, spots, futs, NOW)
    asked = []
    out = _scan(hc.new_state(NOW), quotes, NOW, book_for=lambda f: asked.append(f) or _book())
    assert len(asked) == hc._BOOK_WALKS_PER_SCAN and len(out["opened"]) == hc._BOOK_WALKS_PER_SCAN

  def test_the_tracker_reads_both_books_inside_the_budget(self):
    class BookFut(FakeFutures):
      def get_orderbook(self, symbol, depth=20):
        self.calls.append(("perp-book", symbol))
        return {"bids": [[100.10, 1], [100.08, 50]], "asks": [[100.12, 1], [100.14, 50]]}

    class BookSpot(FakeSpot):
      def get_orderbook_levels(self, symbol, depth=20):
        return {"asks": [["100.01", "0.05"], ["100.03", "1"]], "bids": [["99.99", "0.05"], ["99.97", "1"]]}

    fut = BookFut(tickers=[_fut(size=1)])
    t = _tracker(fut, spot=BookSpot([_spot(size=0.05)]))
    out = t.step()
    assert [r["symbol"] for r in out["opened"]] == ["SOLUSDTM"] and out["opened"][0]["fromBook"]
    assert ("perp-book", "SOLUSDTM") in fut.calls

  def test_a_failing_book_read_skips_the_pair_and_never_raises(self):
    class BadSpot(FakeSpot):
      def get_orderbook_levels(self, symbol, depth=20):
        raise RuntimeError("down")

    t = _tracker(FakeFutures(tickers=[_fut(size=1)]), spot=BadSpot([_spot(size=0.05)]))
    assert t.step()["opened"] == []


# ── both legs must price the same thing ─────────────────────────────────────

class TestLegsPricedAlike:
  """Dec 21 2026: KuCoin's TAC spot was cut off from the index its perp follows (+87%). The 'hedge' booked
  +18.5% in 4 h and flipped the whole record positive."""

  @pytest.mark.parametrize("mid,why", [(187.0, "price_gap"), (60.0, "price_gap"), (105.0, "open"), (96.0, "open")])
  def test_a_detached_spot_market_is_never_opened(self, mid, why):
    q = _q(fut={"bid": mid - 0.01, "ask": mid + 0.01})
    assert hc.entry_check(q, NOW, payments_to_cover=10, notional=25)[1] == why

  def test_the_scan_counts_it_and_never_lists_it_as_nearest(self):
    state = hc.new_state(NOW)
    hc.apply_scan(state, _quotes(fut={"bid": 186.99, "ask": 187.01}), NOW, payments_to_cover=10, notional=25,
                  max_open=10, decide_window_sec=1200)
    assert state["open"] == {} and state["lastScan"]["skipped"]["price_gap"] == 1
    assert state["lastScan"]["nearest"] == []

  def test_a_stored_one_is_set_aside_from_every_number(self):
    good, bad = _closed_row(-1.0), _closed_row(18.5, adverse=50.0)
    bad["entrySpotMid"], bad["entryPerpMid"] = 0.0002995, 0.000559
    state = {**hc.new_state(NOW), "closed": [good, bad]}
    rep = hc.report(state, mode="shadow", payments_to_cover=10, live_min_n=20, live_min_t=2, now=NOW)
    assert (rep["closed"]["n"], rep["closed"]["notHedged"], rep["liveReview"]["n"]) == (1, 1, 1)
    assert rep["closed"]["netPct"] == rep["closed"]["bestPct"] == pytest.approx(-1.0)
    assert rep["survival"]["maxAdversePerpPct"] == pytest.approx(1.0) and len(rep["recent"]) == 1
    assert "1 set aside" in hc.log_line(rep)
    assert len(state["closed"]) == 2          # kept for audit

  def test_legs_that_drift_apart_after_entry_stay_scored(self):
    row = _closed_row(-11.0)
    row["exitSpotMid"], row["exitPerpMid"] = 100.0, 150.0
    assert hc.not_a_hedge(row) is False
