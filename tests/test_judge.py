"""The judge (src/judge.py): a decision model that helps the LLM trader. Fakes only, no network."""
import asyncio
import json
import logging
import random
import re
import struct
import time
import zlib
from types import SimpleNamespace

import httpx
import pytest

from src import judge as J
from src.config import JudgeConfig
from src.memory import MemoryStore, sanitize_judge_stamp


@pytest.fixture(autouse=True)
def _fresh_status():
  J._reset_for_tests()
  yield
  J._reset_for_tests()


def _cfg(**judge):
  base = dict(mode="shadow", backend="openai", endpoint="https://judge.invalid", api_key="k", model="gpt-6-luna")
  base.update(judge)
  return SimpleNamespace(
    judge=JudgeConfig(**base),
    azure=SimpleNamespace(endpoint="https://azure.invalid", api_key="azure-key", deployment="gpt-6-luna"),
    regime=SimpleNamespace(fade_extreme_oversold_rsi=30.0, fade_extreme_overbought_rsi=70.0),
  )


def _analysis():
  return {
    "dataQuality": {"ok": True},
    "summary": {"overall_bias": "bullish", "strength": "moderate", "daily_bias": "bullish",
                "entryMap": {"price": 1.0, "atr15m": 0.01, "extensionAtrLong": 0.4, "rsi15m": 58}},
    "snapshots": [{"interval": "15min", "trend_bias": "bullish", "adx": 27, "rsi": 61, "macd_hist": 0.01,
                   "ema_fast": 1.01, "ema_slow": 0.99, "close": 1.0, "bb_lower": 0.97, "bb_upper": 1.03}],
  }


def _bars(n=120, up=True):
  out, px = [], 100.0
  for i in range(n):
    o = px
    c = px * (1.003 if (up and i % 3) or (not up and not i % 3) else 0.998)
    out.append([o, max(o, c) * 1.001, min(o, c) * 0.999, c])
    px = c
  return out


def _openai_handler(captured, probs=None, status=200):
  probs = probs or {"up": 0.5, "down": 0.2, "flat": 0.3}

  def handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    captured.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
    if status >= 400:
      return httpx.Response(status, json={"error": {"message": "no"}})
    answers = []
    for q in body["questions"]:
      if q["type"] == "choice":
        answers.append({"type": "choice", "name": q["name"], "choice": "up",
                        "probabilities": [{"value": c["value"], "probability": probs[c["value"]]} for c in q["choices"]],
                        "confidence": 0.5})
      else:
        answers.append({"type": "predicate", "name": q["name"], "probability": 0.3 if q["name"] == "calls" else 0.6})
    return httpx.Response(200, json={"model": "gpt-6-luna-2026-10", "answers": answers, "usage": {"input_tokens": 10}})

  return handler


def _microsoft_handler(captured):
  def handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    captured.append({"url": str(request.url), "body": body})
    answers = {}
    for name, q in body["questions"].items():
      if q["type"] == "choice":
        answers[name] = {"type": "choice", "choice": "down", "probabilities": {"up": 0.2, "down": 0.6, "flat": 0.2}}
      else:
        answers[name] = {"type": "noul", "probability": 0.4}
    return httpx.Response(200, json={"model": "microsoft-decision-1", "answers": answers})

  return handler


def _walk(value, path=""):
  if isinstance(value, dict):
    for k, v in value.items():
      yield from _walk(v, f"{path}.{k}")
  elif isinstance(value, list):
    for i, v in enumerate(value):
      yield from _walk(v, f"{path}[{i}]")
  else:
    yield path, value


# ── What the judge reads ──────────────────────────────────────────────────────────────────────────────────


class TestWhatTheJudgeReads:
  def test_the_call_state_is_words_only(self):
    """Lesson 2 (labels, not floats): nothing numeric reaches the judge from the coin's analysis."""
    state = J.call_state("SPX-USDT", _analysis())
    assert state and state["situation"] == J.CALL_SITUATION
    floats = [(p, v) for p, v in _walk(state) if isinstance(v, float)]
    assert floats == []

  def test_an_unusable_analysis_asks_nothing(self):
    assert J.call_state("SPX-USDT", {"dataQuality": {"ok": False}}) is None

  def test_the_triage_state_is_words_and_has_no_account(self):
    edge = {"by_family": {"continuation": {"n": 60, "net_of_cost_pct": -0.6, "stderr_pct": 0.3, "t_stat": -2.0,
                                           "verdict": "no edge"}}}
    state = J.triage_state(triggers=["price_move:SOL-USDT:2.10%", "idle_threshold", "initial:BTC-USDT"],
                           market_state={"breadth24": 0.3, "btc24h": -1.2}, signal_edge=edge,
                           recent_useful=(1, 10), last_call_age_min=200.0, now=1_790_000_000)
    assert [p for p, v in _walk(state) if isinstance(v, float)] == []
    text = json.dumps(state).lower()
    for word in ("equity", "balance", "usd", "$"):
      assert not re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", text), word
    assert "SOL-USDT: a moderate price move since its last review" in state["whyThisReview"]
    assert state["playbooks"]["recordOnly"] == ["continuation long", "continuation short"]
    assert state["recentReviews"] == "1 of the last 10 reviews put a new call on record"


class TestTheQuestions:
  def test_the_call_question_comes_in_every_option_order_with_a_real_flat_option(self):
    qs = J.call_questions(240, 0.0018)
    assert [q["name"] for q in qs] == ["move_0", "move_1", "move_2"]
    orders = [list(q["options"]) for q in qs]
    assert orders == [["up", "down", "flat"], ["down", "flat", "up"], ["flat", "up", "down"]]
    assert all("0.18%" in q["options"]["flat"] for q in qs)
    assert "4 hours" in qs[0]["instructions"]

  def test_triage_asks_the_same_question_both_ways_round(self):
    yes, no = J.triage_questions()
    assert yes["criteria"]["true"] == no["criteria"]["false"]
    assert yes["criteria"]["false"] == no["criteria"]["true"]

  def test_the_build_hash_changes_with_the_wording(self, monkeypatch):
    first = J.judge_build()["prompt"]
    J.judge_build.cache_clear()
    monkeypatch.setattr(J, "CALL_SITUATION", J.CALL_SITUATION + " ")
    try:
      assert J.judge_build()["prompt"] != first
    finally:
      J.judge_build.cache_clear()


class TestTheCharts:
  def test_a_chart_is_a_valid_png_with_no_text_layer(self):
    png = J.render_candles(_bars())
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", png[16:24])
    assert (w, h) == (J.CHART_W, J.CHART_H)
    idat = png.index(b"IDAT")
    size = struct.unpack(">I", png[idat - 4:idat])[0]
    raw = zlib.decompress(png[idat + 4:idat + 4 + size])
    assert len(raw) == h * (1 + w * 3)
    assert b"tEXt" not in png and b"iTXt" not in png

  def test_too_few_bars_draw_nothing(self):
    assert J.render_candles(_bars(5)) is None
    assert J.chart_images({"15min": _bars(5)}) == []

  def test_each_frame_with_bars_becomes_one_captioned_image(self):
    imgs = J.chart_images({"15min": _bars(), "4hour": _bars(90, up=False)})
    assert len(imgs) == 2
    assert imgs[0][0].startswith("Chart 1: 15-minute candles") and imgs[1][0].startswith("Chart 2: 4-hour")
    assert all(url.startswith("data:image/png;base64,") for _, url in imgs)


# ── The wire ──────────────────────────────────────────────────────────────────────────────────────────────


class TestTheWire:
  def test_openai_body_is_the_decisions_shape(self):
    body = J._openai_body("gpt-6-luna", {"a": "b"}, J.call_questions(60, 0.002) + J.triage_questions()[:1],
                          [("caption", "data:image/png;base64,AAA")])
    assert body["model"] == "gpt-6-luna"
    content = body["input"][0]["content"]
    assert body["input"][0]["role"] == "user" and content[0]["type"] == "input_text"
    assert {"type": "input_image", "image_url": "data:image/png;base64,AAA"} in content
    choice = body["questions"][0]
    assert choice["type"] == "choice" and choice["choices"][0] == {"value": "up", "description": choice["choices"][0]["description"]}
    pred = body["questions"][-1]
    assert pred["type"] == "predicate" and "Yes means:" in pred["instructions"]

  def test_microsoft_body_is_the_systemone_shape_and_text_only(self):
    body = J._microsoft_body("ms-decision", {"a": "b"}, J.call_questions(60, 0.002) + J.triage_questions(), [("c", "u")])
    assert body["state"] == {"a": "b"} and "input" not in body
    assert body["questions"]["move_0"] == {"type": "choice", "instructions": body["questions"]["move_0"]["instructions"],
                                          "criteria": J.call_questions(60, 0.002)[0]["options"]}
    assert body["questions"]["calls"]["type"] == "noul" and set(body["questions"]["calls"]["criteria"]) == {"true", "false"}
    assert "image" not in json.dumps(body)

  def test_both_response_shapes_parse_and_a_refusal_is_dropped(self):
    openai = {"answers": [
      {"type": "choice", "name": "move_0", "probabilities": [{"value": "up", "probability": 0.7}]},
      {"type": "predicate", "name": "calls", "probability": 0.25},
      {"type": "refusal", "name": "move_1"},
    ]}
    assert J.parse_response(openai) == {"move_0": {"probs": {"up": 0.7}}, "calls": {"p": 0.25}}
    ms = {"answers": {"move_0": {"type": "choice", "probabilities": {"up": 0.1, "down": 0.9}},
                      "calls": {"type": "noul", "probabilities": {"true": 0.8, "false": 0.2}}}}
    assert J.parse_response(ms) == {"move_0": {"probs": {"up": 0.1, "down": 0.9}}, "calls": {"p": 0.8}}
    # the shape Microsoft-Decision-1 actually returned on Nov 3: a noul's P(true) sits under "noul"
    live = {"model": "microsoft-decision-1", "answers": {
      "calls": {"noul": 0.32, "type": "noul"},
      "move_0": {"choice": "flat", "confidence": 0.71, "type": "choice",
                 "probabilities": {"down": 0.08, "flat": 0.81, "up": 0.11}}}}
    assert J.parse_response(live) == {"calls": {"p": 0.32},
                                      "move_0": {"probs": {"down": 0.08, "flat": 0.81, "up": 0.11}}}

  def test_rotations_are_averaged_and_their_disagreement_is_the_spread(self):
    answers = {"move_0": {"probs": {"up": 0.6, "down": 0.2, "flat": 0.2}},
               "move_1": {"probs": {"up": 0.4, "down": 0.4, "flat": 0.2}},
               "move_2": {"probs": {"up": 1.0, "down": 1.0, "flat": 0.0}}}      # renormalised to 0.5/0.5/0
    mean, spread = J.averaged_choice(answers, "move", ("up", "down", "flat"))
    assert mean == {"up": 0.5, "down": pytest.approx(0.3667, abs=1e-4), "flat": pytest.approx(0.1333, abs=1e-4)}
    assert spread == pytest.approx(0.3)

  def test_the_mirror_pair_debiases_a_yes_bias(self):
    p, spread = J.mirrored({"calls": {"p": 0.6}, "stays_flat": {"p": 0.6}}, "calls", "stays_flat")
    assert p == pytest.approx(0.5) and spread == pytest.approx(0.2)

  def test_targets_fall_back_to_the_trading_agents_azure_settings(self):
    tgt = J.target(_cfg(endpoint="", api_key="", model=""))
    assert tgt == {"backend": "openai", "url": "https://azure.invalid/openai/v1/decisions",
                   "key": "azure-key", "model": "gpt-6-luna"}
    assert J.target(_cfg(), "control") is None
    ctrl = J.target(_cfg(control_endpoint="https://foundry.invalid/", control_model="ms-decision"), "control")
    assert ctrl["url"] == "https://foundry.invalid/providers/microsoft/v1/systemone" and ctrl["key"] == "k"


# ── The call judge ────────────────────────────────────────────────────────────────────────────────────────


class TestTheCallJudge:
  def _judge(self, captured, **cfg):
    return J.Judge(_cfg(**cfg), transport=httpx.MockTransport(_openai_handler(captured)))

  def test_it_is_blind_to_the_side(self):
    """Lesson 6: the long and the short call send byte-identical requests; the side only scores the answer."""
    captured = []
    judge = self._judge(captured)
    long_ = asyncio.run(judge.judge_call(symbol="SPX-USDT", side="buy", horizon_min=60, cost_pct=0.0018,
                                         analysis=_analysis(), bars={"15min": _bars()}))
    short = asyncio.run(judge.judge_call(symbol="SPX-USDT", side="sell", horizon_min=60, cost_pct=0.0018,
                                         analysis=_analysis(), bars={"15min": _bars()}))
    assert captured[0]["body"] == captured[1]["body"]
    assert captured[0]["url"] == "https://judge.invalid/openai/v1/decisions"
    assert captured[0]["headers"]["api-key"] == "k"
    assert long_["s"] == pytest.approx(0.3) and short["s"] == pytest.approx(-0.3)
    assert long_["p"] == {"up": 0.5, "down": 0.2, "flat": 0.3} and long_["spread"] == 0.0
    assert long_["h"] == 60 and long_["img"] == 1 and long_["model"] == "gpt-6-luna-2026-10"
    assert long_["build"] == J._prompt_hash()

  def test_no_images_when_charts_are_off(self):
    captured = []
    stamp = asyncio.run(self._judge(captured, chart_images=False).judge_call(
      symbol="SPX-USDT", side="buy", horizon_min=60, cost_pct=0.002, analysis=_analysis(), bars={"15min": _bars()}))
    assert isinstance(captured[0]["body"]["input"], str) and "img" not in stamp

  def test_a_failing_backend_costs_only_the_stamp_and_warns_once(self, caplog):
    judge = J.Judge(_cfg(), transport=httpx.MockTransport(_openai_handler([], status=402)))
    with caplog.at_level(logging.WARNING):
      for _ in range(3):
        assert asyncio.run(judge.judge_call(symbol="SPX-USDT", side="buy", horizon_min=60, cost_pct=0.002,
                                            analysis=_analysis())) is None
    warnings = [r for r in caplog.records if "calls are failing" in r.getMessage()]
    assert len(warnings) == 1 and "HTTP 402" in warnings[0].getMessage()
    st = J.status()["primary"]
    assert st["state"] == "error" and st["errors"] == 3 and "k" != st["reason"]

  def test_the_control_answers_the_same_question_as_text(self):
    captured_ms = []
    judge = J.Judge(_cfg(control_endpoint="https://foundry.invalid", control_model="ms-decision"),
                    transport=httpx.MockTransport(_openai_handler([])),
                    control_transport=httpx.MockTransport(_microsoft_handler(captured_ms)))
    stamp = asyncio.run(judge.judge_call(symbol="SPX-USDT", side="sell", horizon_min=240, cost_pct=0.002,
                                         analysis=_analysis(), bars={"15min": _bars()}, bench=True))
    assert captured_ms[0]["url"].endswith("/providers/microsoft/v1/systemone")
    assert "image" not in json.dumps(captured_ms[0]["body"])
    assert stamp["c"]["s"] == pytest.approx(0.4) and stamp["c"]["model"] == "microsoft-decision-1"
    assert stamp["bench"] is True and stamp["h"] == 240

  def test_off_or_unconfigured_never_calls(self):
    captured = []
    for cfg in (_cfg(mode="off"), _cfg(call_judge=False)):
      j = J.Judge(cfg, transport=httpx.MockTransport(_openai_handler(captured)))
      assert asyncio.run(j.judge_call(symbol="SPX-USDT", side="buy", horizon_min=60, cost_pct=0.002,
                                      analysis=_analysis())) is None
    assert captured == []
    assert J.build(_cfg(mode="off")) is None

  def test_the_horizon_follows_the_playbook(self):
    assert J.call_horizon("fade_extreme", {}) == 240
    assert J.call_horizon("continuation", {"continuation": {60: 0.3, 240: 0.7}}) == 240
    assert J.call_horizon("breakout", {"breakout": {15: 0.6, 60: 0.4}}) == 15
    assert J.call_horizon("range_edge", None) == 60


# ── Scoring on our own outcomes ───────────────────────────────────────────────────────────────────────────


def _probe(ts, symbol, side, ret, support, conf=0.7, h=60, bench=False, p_side=None):
  base = 100.0
  px = base * (1 + ret) if side == "long" else base * (1 - ret)
  ps = p_side if p_side is not None else max(0.0, min(1.0, 0.4 + support / 2))
  probs = {"up": ps, "down": ps - support, "flat": 1 - 2 * ps + support} if side == "long" else \
          {"down": ps, "up": ps - support, "flat": 1 - 2 * ps + support}
  return {"symbol": symbol, "ts": ts, "entryContext": {
    "positionSide": side, "marketPriceAtSignal": base, "confidence": conf, "setupFamily": "continuation",
    "signalProbe": {f"m{h}": px},
    "judge": {"h": h, "p": probs, "s": support, "spread": 0.05, "bench": bench},
  }}


def _book(n=60, informative=True, low_loses=True):
  rng = random.Random(7)
  rows, t0 = [], 1_790_000_000
  for i in range(n):
    s = rng.uniform(-0.4, 0.4)
    edge = (s * 0.02 if informative else 0.0) + rng.gauss(0, 0.002)
    if not low_loses and s < -0.13:
      edge = abs(edge) + 0.004
    rows.append(_probe(t0 + i * 3700, f"C{i % 7}-USDT", "long" if i % 2 else "short", edge, round(s, 3),
                       conf=rng.uniform(0.6, 0.9), bench=bool(i % 3 == 0)))
  return rows


class TestTheScoreboard:
  def test_a_judge_that_ranks_calls_reads_informative_and_arms_the_low_band_shrink(self):
    board = J.call_scoreboard(_book(), cost_pct=0.001)
    assert board["n"] == 60 and board["verdict"] == "informative"
    assert board["ranking"]["rho"] > 0.5
    assert board["bands"]["low"]["netPct"] < 0 < board["bands"]["high"]["netPct"]
    assert board["shrinkLowBand"] is True
    assert "lunaConfidence" in board and board["calibration"]
    assert 0 < board["agreeShare"] < 1 and board["orderSpreadP50"] == pytest.approx(0.05)
    assert board["onBenchedSides"]["n"] > 0

  def test_noise_never_arms_the_shrink(self):
    board = J.call_scoreboard(_book(informative=False), cost_pct=0.001)
    assert board["verdict"] in ("not demonstrated", "insufficient data") and board["shrinkLowBand"] is False

  def test_a_call_is_scored_only_at_the_horizon_it_was_asked_about(self):
    row = _probe(1_790_000_000, "A-USDT", "long", 0.01, 0.2, h=240)
    row["entryContext"]["signalProbe"] = {"m60": 101.0}             # settled at 60m only
    assert J.call_scoreboard([row], cost_pct=0.001)["n"] == 0

  def test_unjudged_calls_are_ignored(self):
    row = _probe(1_790_000_000, "A-USDT", "long", 0.01, 0.2)
    row["entryContext"].pop("judge")
    assert J.call_scoreboard([row], cost_pct=0.001) == {"source": "judge", "costPct": 0.1, "n": 0,
                                                       "verdict": "insufficient data"}

  def test_the_control_is_scored_on_its_own_answer(self):
    rows = _book()
    for r in rows:
      stamp = r["entryContext"]["judge"]
      stamp["c"] = {"p": stamp["p"], "s": -stamp["s"]}                # a control that reads it backwards
    board = J.call_scoreboard(rows, cost_pct=0.001, source="control")
    assert board["verdict"] == "inverted" and board["shrinkLowBand"] is False

  def test_the_live_factor_only_shrinks_a_low_band_call_on_an_armed_board(self):
    board = {"shrinkLowBand": True, "cuts": [-0.1, 0.1]}
    assert J.live_size_factor({"s": -0.2}, board, explore_factor=0.4) == 0.4
    assert J.live_size_factor({"s": 0.0}, board, explore_factor=0.4) == 1.0
    assert J.live_size_factor({"s": -0.2}, {**board, "shrinkLowBand": False}, explore_factor=0.4) == 1.0
    assert J.live_size_factor(None, board, explore_factor=0.4) == 1.0
    assert J.live_size_factor({"s": -0.2}, board, explore_factor=1.7) == 1.0   # never above 1


# ── Run triage ────────────────────────────────────────────────────────────────────────────────────────────


def _triage_rows(n=300, useful_share=0.15, w=1.0):
  rng = random.Random(3)
  rows = []
  for i in range(n):
    useful = rng.random() < useful_share
    p = rng.uniform(0.4, 0.9) if useful else rng.uniform(0.0, 0.5)
    rows.append({"ts": i, "p": round(p, 4), "w": w, "outcome": {"probes": int(useful), "orders": 0}})
  return rows


class TestTriagePolicy:
  def test_it_stays_disarmed_until_the_record_is_big_enough(self):
    pol = J.triage_policy(_triage_rows(100), _cfg())
    assert pol["armed"] is False and "needs 200" in pol["reason"]

  def test_the_threshold_stays_inside_the_miss_budget(self):
    rows = _triage_rows()
    pol = J.triage_policy(rows, _cfg(triage_miss_budget=0.10))
    assert pol["armed"] is True and pol["missShare"] <= 0.10 and pol["skipShare"] > 0.5
    assert pol["auc"] > 0.8 and pol["aucT"] >= 2
    missed = sum(1 for r in rows if r["outcome"]["probes"] and r["p"] < pol["threshold"])
    assert missed / sum(1 for r in rows if r["outcome"]["probes"]) <= 0.10

  def test_a_rating_no_better_than_a_coin_never_arms(self):
    # Nov 16 live record: n 568, AUC 0.454, and the miss budget alone still found a threshold (armed at 0.255).
    rng = random.Random(5)
    rows = [{"ts": i, "p": round(rng.random(), 4), "w": 1.0, "outcome": {"probes": int(rng.random() < 0.18)}}
            for i in range(600)]
    pol = J.triage_policy(rows, _cfg(triage_miss_budget=0.10))
    assert pol["armed"] is False and "does not beat chance" in pol["reason"]
    assert abs(pol["auc"] - 0.5) < 0.1 and pol["aucT"] < 2

  def test_auc_matches_the_rank_sum_and_weights_count_like_repeated_rows(self):
    rows = [(0.1, False), (0.2, True), (0.3, False), (0.4, True), (0.4, False)]
    auc, t = J._auc_stats(rows)
    # pairs useful>useless: 0.2>0.1, 0.4>0.1, 0.4>0.3, 0.4=0.4 half -> 3.5 of 6
    assert auc == pytest.approx(round(3.5 / 6, 3)) and J._auc(rows) == auc
    # a weight of 2 on a row moves the AUC exactly as two copies of it do
    weighted = J._auc_stats([(0.1, False, 2.0), (0.2, True), (0.3, False), (0.4, True), (0.4, False)])[0]
    copied = J._auc_stats([(0.1, False), (0.1, False), (0.2, True), (0.3, False), (0.4, True), (0.4, False)])[0]
    assert weighted == copied
    assert J._auc_stats([(0.1, False), (0.9, True)]) == (1.0, 99.0)   # capped: the dashboard JSON never holds inf
    assert J._auc_stats([(0.5, True)]) is None

  def test_explore_rows_count_for_the_skips_they_stand_for(self):
    rows = _triage_rows()
    base = J.triage_policy(rows, _cfg())["threshold"]
    # One useful explore row just under the threshold, weighted 4x: it now costs four misses.
    rows.append({"ts": 999, "p": base - 0.001, "w": 4.0, "outcome": {"probes": 1}})
    assert J.triage_policy(rows, _cfg())["threshold"] <= base

  def test_shadow_never_skips_but_says_what_live_would_do(self):
    pol = {"armed": True, "threshold": 0.3}
    rng = random.Random(1)
    assert J.triage_decision(_cfg(), pol, 0.1, live=False, eligible=True, since_full_run_sec=10, rng=rng) == ("ran", 1.0, True)
    assert J.triage_decision(_cfg(), pol, 0.5, live=True, eligible=True, since_full_run_sec=10, rng=rng) == ("ran", 1.0, False)
    assert J.triage_decision(_cfg(), pol, 0.1, live=True, eligible=False, since_full_run_sec=10, rng=rng)[0] == "ran"

  def test_live_skips_explores_and_never_exceeds_the_gap(self):
    pol = {"armed": True, "threshold": 0.3}
    cfg = _cfg(mode="live", triage_explore_rate=0.25, triage_max_skip_min=60)
    assert J.triage_decision(cfg, pol, 0.1, live=True, eligible=True, since_full_run_sec=3600, rng=random.Random(1))[0] == "cadence"
    decisions = [J.triage_decision(cfg, pol, 0.1, live=True, eligible=True, since_full_run_sec=60, rng=random.Random(s))
                 for s in range(400)]
    explore = [d for d in decisions if d[0] == "explore"]
    assert 0.15 < len(explore) / 400 < 0.35 and all(d[1] == 4.0 for d in explore)
    assert all(d[1] == 0.0 for d in decisions if d[0] == "skipped")

  def test_triage_run_records_the_answer_and_its_label(self, tmp_path):
    memory = MemoryStore(str(tmp_path / "m.json"))
    judge = J.Judge(_cfg(), transport=httpx.MockTransport(_openai_handler([])))
    row = J.triage_run(judge, memory, cfg=judge.cfg, eligible=True, triggers=["idle_threshold"],
                       market_state=None, signal_edge={})
    assert row["decision"] == "ran" and row["p"] == pytest.approx(0.35) and row["spread"] == pytest.approx(0.1)
    assert memory.settle_judge_triage(row["id"], {"probes": 1, "gateRefusals": 0, "orders": 0})
    stored = memory.judge_triage()
    assert stored[-1]["outcome"]["probes"] == 1 and stored[-1]["build"] == J._prompt_hash()
    assert J.triage_run(judge, memory, cfg=judge.cfg, eligible=False, triggers=[], market_state=None,
                        signal_edge={}) is None
    report = J.triage_report(memory.judge_triage(), judge.cfg, now=time.time())
    assert report["all"]["asked"] == 1 and report["all"]["usefulShare"] == 1.0


class TestRunEligibility:
  def _snap(self, **kw):
    base = dict(futures_positions=[], futures_pending_orders=[], spot_pending_orders=[])
    base.update(kw)
    return SimpleNamespace(**base)

  def test_only_a_quiet_flat_book_is_eligible(self, tmp_path, monkeypatch):
    from src import agent
    seen = []
    monkeypatch.setattr(J, "triage_run", lambda *a, **kw: seen.append(kw["eligible"]) or None)
    memory = MemoryStore(str(tmp_path / "m.json"))
    judge = object()
    cases = [
      (self._snap(), {}, True),
      (self._snap(futures_positions=[{"symbol": "X"}]), {}, False),
      (self._snap(futures_pending_orders=[{"id": 1}]), {}, False),
      (self._snap(), {"force_research": True}, False),
      (self._snap(), {"refresh_calendar": True}, False),
      (self._snap(), {"recent_fills": {"futures_fills": [1]}}, False),
      (self._snap(), {"notes_pending": True}, False),
    ]
    for snap, extra, _ in cases:
      kw = dict(force_research=False, refresh_calendar=False, recent_fills=None, notes_pending=False)
      kw.update(extra)
      agent._judge_triage(_cfg(), judge, memory, snap, triggers=[], market_state=None, edge_state=lambda: {}, **kw)
    assert seen == [c[2] for c in cases]
    assert agent._judge_triage(_cfg(), None, memory, self._snap(), triggers=[], market_state=None,
                               edge_state=lambda: {}, force_research=False, refresh_calendar=False,
                               recent_fills=None) is None

  def test_a_skipped_run_moves_neither_counter_and_sends_no_notice(self):
    import inspect
    import src.main as main_mod
    src = inspect.getsource(main_mod.trading_loop)
    guard = src.index("triage_skipped = bool(result.get(\"triageSkipped\"))")
    assert guard < src.index("unproductive_runs = min(100, unproductive_runs + 1)")
    assert "if not triage_skipped:\n          notifier.notify_agent_run(" in src
    assert src.index("if triage_skipped:\n          pass\n        elif agent_task_forced_research:") > guard

  def test_nothing_about_the_judge_reaches_the_trading_prompt(self):
    import inspect
    from src import agent
    src = inspect.getsource(agent.run_trading_agent)
    assert 'user_state_obj["judge' not in src and "judge_report" not in src.split("_judge_after_run")[0]


# ── Memory: the stamp, the repeat rule, the run label ─────────────────────────────────────────────────────


class TestMemory:
  def test_the_stamp_is_whitelisted(self):
    stamp = sanitize_judge_stamp({
      "h": 60, "p": {"up": 0.5, "down": 0.2, "flat": 0.3, "x": 9}, "s": 0.3, "spread": 0.01, "model": "m",
      "build": "abcdef0123456789zzzz", "ms": 420, "bench": False, "img": 3, "factor": 0.4, "rationale": "no",
      "c": {"p": {"up": 0.2, "down": 0.6, "flat": 0.2}, "s": -0.4, "model": "ms"},
    })
    assert stamp == {"h": 60, "p": {"up": 0.5, "down": 0.2, "flat": 0.3}, "s": 0.3, "spread": 0.01, "model": "m",
                     "build": "abcdef0123456789", "ms": 420, "bench": False, "img": 3, "factor": 0.4,
                     "c": {"p": {"up": 0.2, "down": 0.6, "flat": 0.2}, "s": -0.4, "model": "ms"}}
    assert sanitize_judge_stamp({"h": 30, "p": {}, "s": 0}) is None
    assert sanitize_judge_stamp({"h": 60, "p": {"up": 0.5}, "s": 0.1}) is None

  def test_the_probe_keeps_the_stamp(self, tmp_path):
    memory = MemoryStore(str(tmp_path / "m.json"))
    assert memory.record_signal_probe("SPX-USDT", "buy", 1.0, "continuation",
                                      judge={"h": 60, "p": {"up": 0.5, "down": 0.2, "flat": 0.3}, "s": 0.3})
    assert memory.signal_probes(limit=0)[0]["entryContext"]["judge"]["s"] == 0.3

  def test_the_pre_check_uses_the_same_repeat_rule(self, tmp_path):
    memory = MemoryStore(str(tmp_path / "m.json"))
    assert memory.probe_would_repeat("SPX-USDT", "buy", "continuation", 900) is False
    memory.record_signal_probe("SPX-USDT", "buy", 1.0, "continuation", min_gap_sec=900)
    assert memory.probe_would_repeat("SPX-USDT", "buy", "continuation", 900) is True
    assert memory.record_signal_probe("SPX-USDT", "buy", 1.0, "continuation", min_gap_sec=900) is False
    assert memory.probe_would_repeat("SPX-USDT", "sell", "continuation", 900) is False
    assert memory.probe_would_repeat("SPX-USDT", "buy", "breakout", 900) is False
    assert memory.probe_would_repeat("SPX-USDT", "buy", "continuation", 0) is False

  def test_calls_since_counts_the_llms_probes_and_gate_refusals(self, tmp_path):
    memory = MemoryStore(str(tmp_path / "m.json"))
    t0 = time.time() - 1
    memory.record_signal_probe("SPX-USDT", "buy", 1.0, "continuation")
    memory.record_signal_probe("SPX-USDT", "sell", 1.0, "continuation", trader="jev")
    memory.record_gate_probe("SPX-USDT", "sell", 1.0, "confidence_floor", setup_family="continuation")
    assert memory.calls_since(t0) == {"probes": 1, "gateRefusals": 1}
    assert memory.calls_since(time.time() + 60) == {"probes": 0, "gateRefusals": 0}


# ── The order path, end to end on fakes ───────────────────────────────────────────────────────────────────


class _FakeJudge:
  def __init__(self, s=-0.2, live=False):
    self.s, self.live, self.active, self.calls = s, live, True, []

  async def judge_call(self, **kw):
    self.calls.append(kw)
    return {"h": kw["horizon_min"], "p": {"up": 0.3, "down": 0.3 - self.s if kw["side"] == "sell" else 0.3,
                                          "flat": 0.4}, "s": self.s, "bench": kw["bench"]}


def _seeded(tmp_path, fake, signal_edge=None, edge_extra=None):
  from tests.test_tools import _limit_entry_tools
  cache = {"SPX-USDT": {"ts": time.time(), "result": _analysis()}}
  return _limit_entry_tools(tmp_path, signal_edge=signal_edge, edge_extra=edge_extra,
                            ctx_extra={"judge": fake, "analysis_cache": cache})


def _proven_short_edge():
  row = {"n": 60, "net_of_cost_pct": 0.9, "stderr_pct": 0.3, "t_stat": 3.0, "verdict": "edge"}
  return {"cost_pct": 0.0014, "by_family": {"continuation": dict(row)},
          "by_family_side": {"continuation": {"short": dict(row), "long": dict(row)}}}


class TestTheOrderPath:
  def test_the_stamp_lands_on_the_probe_and_the_trade_and_shadow_changes_no_size(self, tmp_path, monkeypatch):
    from src import tools as tools_mod
    from tests.test_tools import _place
    monkeypatch.setattr(tools_mod, "judge_call_scoreboard", lambda *a, **k: {"shrinkLowBand": True, "cuts": [-0.1, 0.1]})
    fake = _FakeJudge(s=-0.2, live=False)
    tools, memory = _seeded(tmp_path, fake, _proven_short_edge())
    out = _place(tools)
    assert out.get("paper") is True, out
    probe = memory.signal_probes(limit=0)[0]["entryContext"]["judge"]
    assert probe["h"] == 60 and probe["s"] == -0.2 and probe["factor"] == 0.4 and probe["bench"] is False
    assert out["tradeRecord"]["entryContext"]["judge"]["s"] == -0.2
    assert fake.calls[0]["side"] == "sell" and fake.calls[0]["symbol"] == "SPX-USDT"
    shadow_contracts = out["contracts"]

    fake_live = _FakeJudge(s=-0.2, live=True)
    tools2, _ = _seeded(tmp_path / "live", fake_live, _proven_short_edge())
    live = _place(tools2)
    assert live.get("paper") is True, live
    assert 0 < live["contracts"] < shadow_contracts

  def test_a_call_outside_the_low_band_is_never_shrunk_live(self, tmp_path, monkeypatch):
    from src import tools as tools_mod
    from tests.test_tools import _place
    monkeypatch.setattr(tools_mod, "judge_call_scoreboard", lambda *a, **k: {"shrinkLowBand": True, "cuts": [-0.1, 0.1]})
    shadow, _ = _seeded(tmp_path / "a", _FakeJudge(s=0.3, live=False), _proven_short_edge())
    live, _ = _seeded(tmp_path / "b", _FakeJudge(s=0.3, live=True), _proven_short_edge())
    assert _place(live)["contracts"] == _place(shadow)["contracts"]

  def test_a_broken_judge_never_blocks_the_call(self, tmp_path, caplog):
    from tests.test_tools import _place

    class _Boom(_FakeJudge):
      async def judge_call(self, **kw):
        raise RuntimeError("judge exploded")

    tools, memory = _seeded(tmp_path, _Boom())
    with caplog.at_level(logging.WARNING):
      out = _place(tools)
    assert out.get("paper") is True, out
    assert "judge" not in memory.signal_probes(limit=0)[0]["entryContext"]
    assert any("no second opinion" in r.getMessage() for r in caplog.records)

  def test_a_repeat_is_not_judged(self, tmp_path):
    from tests.test_tools import _place
    fake = _FakeJudge()
    tools, memory = _seeded(tmp_path, fake, edge_extra={"family_horizon_weights": {"continuation": {15: 1.0}}})
    memory.record_signal_probe("SPX-USDT", "sell", 1.0, "continuation", min_gap_sec=900)
    _place(tools)
    assert fake.calls == []                  # the probe would not be stored, so nothing was paid for


# ── Reports and config ────────────────────────────────────────────────────────────────────────────────────


class TestReports:
  def test_the_report_is_ratios_and_counts_only(self, tmp_path):
    memory = MemoryStore(str(tmp_path / "m.json"))
    for row in _book():
      ctx = row["entryContext"]
      memory.record_signal_probe(row["symbol"], ctx["positionSide"], 100.0, "continuation", judge=ctx["judge"])
    report = J.judge_report(memory, _cfg(), cost_pct=0.0018)
    text = json.dumps(report).lower()
    for word in ("equity", "balance", "usd", "$", "api-key", '"k"'):
      assert word not in text
    assert report["mode"] == "shadow" and "calls" in report and "triage" in report
    line = J.describe_report(report)
    assert line.startswith("JUDGE (shadow): calls n=")

  def test_startup_line_says_what_it_will_do(self):
    assert "off" in J.startup_line(_cfg(mode="off"))
    line = J.startup_line(_cfg())
    assert "shadow on openai model=gpt-6-luna" in line and "records and scores only" in line
    assert "miss budget" in J.startup_line(_cfg(mode="live"))

  def test_dataclass_and_loader_defaults_match(self, monkeypatch):
    from src.config import load_config
    for var in ("JUDGE_MODE", "JUDGE_ENDPOINT", "JUDGE_API_KEY", "JUDGE_MODEL", "JUDGE_CONTROL_ENDPOINT",
                "JUDGE_CONTROL_API_KEY", "JUDGE_CONTROL_MODEL"):
      monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("src.config.load_dotenv", lambda *a, **k: None, raising=False)
    assert load_config().judge == JudgeConfig()

  def test_invalid_modes_are_refused(self, monkeypatch):
    from src.config import load_config
    monkeypatch.setenv("JUDGE_MODE", "loud")
    with pytest.raises(ValueError, match="JUDGE_MODE=loud"):
      load_config()


class TestDashboardBlock:
  def test_the_publisher_sends_the_judge_block_without_money(self, tmp_path):
    from src.dashboard_publisher import DashboardPublisher
    memory = MemoryStore(str(tmp_path / "m.json"))
    for row in _book(30):
      ctx = row["entryContext"]
      memory.record_signal_probe(row["symbol"], ctx["positionSide"], 100.0, "continuation", judge=ctx["judge"])
    cfg = _cfg()
    pub = DashboardPublisher(SimpleNamespace(dashboard=SimpleNamespace(disclosure="normalized")))
    block = pub._build_judge(memory, cfg)
    assert block["mode"] == "shadow" and block["calls"]["source"] == "judge"
    text = json.dumps(block).lower()
    assert not re.search(r"(?<![a-z])(usd|equity|balance|\$)(?![a-z])", text)
    assert pub._build_judge(memory, _cfg(mode="off")) == {"mode": "off", "backend": "openai", "control": None,
                                                          "status": {}, "build": J._prompt_hash() or None}

  def test_the_block_names_both_models_but_never_a_url_or_key(self, tmp_path):
    memory = MemoryStore(str(tmp_path / "m.json"))
    cfg = _cfg(control_endpoint="https://foundry.invalid", control_api_key="ctrl-secret-key",
               control_model="Decision-1")
    rep = J.judge_report(memory, cfg, cost_pct=0.18)
    assert (rep["model"], rep["control"], rep["controlModel"]) == ("gpt-6-luna", "microsoft", "Decision-1")
    assert rep["minSamples"] == J.MIN_SAMPLES
    text = json.dumps(rep)
    assert "invalid" not in text and "ctrl-secret-key" not in text and '"k"' not in text
