import os
from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()


def _as_bool(value: str | None, fallback: bool = False) -> bool:
  if value is None:
    return fallback
  return value.lower() == "true"


@dataclass
class AzureConfig:
  endpoint: str
  deployment: str
  api_version: str
  api_key: str


@dataclass
class ApimConfig:
  endpoint: str
  deployment: str
  api_version: str
  subscription_key: Optional[str]


@dataclass
class KucoinConfig:
  api_key: str
  secret: str
  passphrase: str
  base_url: str


@dataclass
class KucoinFuturesConfig:
  enabled: bool
  base_url: str
  # "cross" | "isolated" | "auto". The bot's set_leverage uses the cross endpoint, so the
  # cross-leverage call is only issued in cross mode (avoids "switch to cross margin" errors).
  margin_mode: str = "cross"


@dataclass
class TradingConfig:
  coins: List[str]
  flexible_coins_enabled: bool
  paper_trading: bool
  max_position_usd: float
  risk_per_trade_pct: float
  min_confidence: float
  sentiment_filter_enabled: bool
  sentiment_min_score: float
  poll_interval_sec: float
  price_change_trigger_pct: float
  max_idle_polls: int
  max_leverage: float
  max_trades_per_symbol_per_day: int
  min_net_profit_usd: float
  min_profit_roi_pct: float
  estimated_slippage_pct: float
  range_trading_enabled: bool
  partial_tp_enabled: bool
  kelly_sizing_enabled: bool
  kelly_min_trades: int
  prefer_limit_orders: bool
  limit_order_timeout_sec: float
  post_loss_cooldown_minutes: float
  max_entry_leverage: float
  min_trade_interval_minutes: float
  max_24h_volatility_pct: float
  max_atr_pct_for_entry: float
  entry_limit_expiry_minutes: float
  min_entry_deviation_pct: float
  research_handoff_after_no_trade_runs: int  # force a Research handoff after N no-trade runs (0=off)
  # Sizing coherence (Jul 2026 profitability fix): the soft position-size multipliers (regime,
  # conviction, relative-strength, loss-streak, expectancy) used to COMPOUND multiplicatively, so
  # five independent "be a bit cautious" 0.5-0.6 reads collapsed a 1% risk budget to ~0.03% — every
  # position became fee-dust that couldn't clear round-trip costs even on a win. They are now combined
  # by taking the single WORST signal (a min), floored here, so a real edge is still sized to matter.
  # Hard dollar-risk caps (ATR, risk budget, concentration, heat) still shrink independently.
  size_quality_floor: float = 0.5  # never shrink the *combined soft* factor below this (1.0 disables soft shrink)
  # Fee-aware minimum: on a small account, a sub-floor notional cannot make a fee-clearing profit even
  # when right. If a compliant setup sizes below this, the entry is bumped UP to it (still bounded by
  # the risk budget / concentration / heat caps, which can veto). 0 = off (pure risk-budget sizing).
  min_entry_notional_usd: float = 0.0
  # Marketable entries (fill-rate fix): passive-only limits resting >=min_entry_deviation away were
  # only ~21% filled — an unfilled limit captures nothing. An entry may cross up to this fraction of
  # price to fill immediately; the atomic bracket still attaches, so it is never naked. 0 disables
  # (pure passive-limit behavior). This is an OUTER SANITY BOUND, not an edge claim: the post-cost RR
  # gate still runs at the crossed price, and it is a fee/payoff guard, not a quality filter.
  # Jul 30 2026: only 3 of 80 expired plans fitted the old 0.15% band against a median needed cross of
  # 0.82%, which is why the band was raised to 1%. That replay also claimed later fills lose (-0.37R at a
  # 4h TTL) and that "clears the RR floor after crossing" was a +0.388R filter — both NOT REPRODUCED on a
  # new 124-limit sample (Sep 20-24, correct futures columns): the direction of crossing held, the
  # RR-filter and TTL sub-claims did not (see the marketable-entry comment in tools.py). Whether to
  # cross is now read from the bot's own live execution map (edge.execution_map), not from these figures.
  marketable_entry_max_dev_pct: float = 0.01
  # 0 = no extra confidence bar beyond the global min_confidence. Jul 30 2026: confidence >= 0.80 measured
  # as a weak crossing filter (+0.050R) and the old 0.75 bar mostly rejected fills — the comparison
  # figure it was set against (+0.388R for RR-after-cross) did not reproduce on the Sep 20-24 sample, and
  # neither filter has measured selection value there. Set >0 to re-impose a conviction floor.
  marketable_entry_min_confidence: float = 0.0
  # Noise floor on stop distance (Jul 2026 — the single biggest measured loss driver). Across the 27
  # closed futures lifecycles of 20-27 Jul the median stop sat at 1.4x the 15m ATR (~0.7x the 1h ATR,
  # i.e. LESS THAN ONE HOURLY BAR of ordinary movement). Median favourable excursion was +0.27R
  # against targets planned at 2.3-2.7R gross and *not one trade reached its take-profit*; trades with
  # tighter-than-median stops averaged -0.40R vs -0.08R for wider ones. Replaying those same entries
  # on real 1m paths, flooring the stop here turns -4.5R into +4.9R, and every floor from 1.5x to 5x
  # ATR is positive — the geometry is what matters, so 2.5 is chosen as ~one full 1h bar of noise
  # (median ATR(1h)/ATR(15m) is 2.18) rather than as the replay's argmax. This is a SURVIVAL guard:
  # it never vetoes a setup or changes symbol/direction, it only widens the risk leg, and because
  # size is stop-defined the dollar risk per trade is unchanged. 0 disables.
  stop_atr_floor_mult: float = 2.5
  # ...and it self-tunes from realized MAE (see edge.adaptive_stop_atr_mult), so the constant above is
  # only the starting prior. 0 disables adaptation and pins the floor to the value above.
  stop_atr_floor_adaptive: bool = True
  # Never rewrite a stop by more than this factor. A stop needing a 4x widening is not a slightly
  # tight stop, it is a different trade — leave it and let the RR gate judge it.
  stop_atr_floor_max_widen: float = 4.0
  # When the noise floor widens the risk leg, scale the TARGET by the same factor so the bracket keeps
  # its planned R-multiple. Measured live on 2026-08-02: widening only the stop dropped the median
  # gross RR of rejected setups from 1.79 to 1.23, cancelling the cost-model fix (friction drag was
  # correctly cut 0.62 -> 0.28) and cutting the order rate 72% — the floor was being converted into RR
  # rejections instead of into smaller size. Preserving the R-multiple makes it RR-neutral. Replay says
  # this costs nothing in exit quality (+4.12R scaled vs +4.09R unscaled; outcomes are flat across
  # 0.8-2.0R of target distance). Set false to widen the stop only.
  stop_floor_scales_target: bool = True
  # Slippage self-calibration: use the bot's OWN measured fill deviation instead of the static
  # `estimated_slippage_pct` prior once there are enough fills (see edge.measured_slippage_pct).
  # The static 0.10%/side was ~12x the measured 0.008% and taxed every setup a phantom 0.18R.
  slippage_autotune_enabled: bool = True
  slippage_autotune_min_samples: int = 8
  # Risk-targeted sizing (Jul 29 2026). Position size used to be whatever notional the model named,
  # merely CAPPED at the risk budget — and capping is not sizing. Realized dollar risk across the 35
  # recorded lifecycles ranged over 18.9x ($0.06 to $1.17 on a ~$68 account) with no relation to
  # conviction or outcome; the winners were systematically the small bets and the losers the large
  # ones, so the last 9 trades came in at +0.50R but -$0.12. A positive edge only turns into money if
  # every trade bets the same fraction of it. Size is now computed FROM the risk budget and the stop
  # distance; conviction still moves it, but through the regime/confidence/expectancy multipliers
  # rather than an arbitrary number, so "size is the conviction lever" still holds.
  risk_targeted_sizing: bool = True
  # Risk guardrails (added after the RE-USDT concentration blowup, 2026-06-21):
  max_position_equity_pct: float = 0.5        # cap a single position's notional at this fraction of total equity (0=off)
  min_futures_listing_age_days: float = 7.0   # block entries on futures contracts younger than this (0=off)
  research_handoff_cooldown_min: float = 30.0 # min minutes between forced Research handoffs (0=off)
  min_futures_rr: float = 1.5                 # reject futures entries whose post-cost reward:risk is below this (0=off)
  screener_min_turnover_usd_24h: float = 5_000_000.0  # market screener liquidity floor (24h USDT turnover)
  atomic_bracket_enabled: bool = True         # attach TP/SL to the entry order (KuCoin st-orders) so a limit
                                              # fill is protected instantly, not on the next agent run
  emergency_sl_pct: float = 0.02              # poll-loop safety net: SL distance for an unprotected open
                                              # position (fraction of entry) until the agent sets a real one (0=off)
  # Model invocation budget: protection remains code-driven every poll, while expensive discretionary
  # analysis runs less often when flat and more often when capital is exposed.
  # When FLAT and quiet, this is the model HUNT cadence. Kept at ~10min so the bot keeps hunting
  # (screener, research, new entries) — frequent discovery is prioritized over token cost. Repeated
  # no-action runs back it off only when flat_backoff_max_multiplier is explicitly >1 (default 1=off).
  # Pending atomic brackets are managed by deterministic expiry and do not count as exposed capital.
  flat_agent_cooldown_sec: float = 600.0
  active_agent_cooldown_sec: float = 300.0
  flat_backoff_max_multiplier: float = 1.0  # 1 disables no-action backoff; >1 opts into power-of-two backoff
  # Adaptive price-trigger tuning (the model-call gate). A symbol's per-poll noise EWMA × the noise
  # multiplier sets its trigger threshold, capped at price_change_trigger_pct × the ceiling multiplier.
  # The ceiling bounds worst-case blindness: at 2.0 (default) any move >= 2× the base trigger always
  # gets a fresh model look, even in the noisiest symbol — biased toward safety over token savings.
  price_noise_multiplier: float = 4.0
  price_trigger_max_multiplier: float = 2.0
  # Loop watchdog (src/watchdog.py): a poll loop with no heartbeat for this many minutes gets its thread
  # stacks dumped to the log, a Telegram alert, and a process restart. Never under 10 poll intervals.
  # 0 turns it off. Nov 8-13 2026 the loop froze 105 h while the service looked healthy.
  loop_watchdog_min: float = 15.0


JEV_MODES = ("off", "shadow", "live", "archived")


@dataclass
class JevConfig:
  """Dual run with TypeSafe AI's Jev (a "System One" model: typed answers with calibrated probabilities,
  no free text, no tools) next to the LLM trading agent — see src/jev.py.

  After every LLM agent run, Jev answers typed questions (long / short / stand aside, which playbook, which
  code-built bracket) on the SAME analysis the LLM just saw, for each freshly analysed symbol. ``shadow``
  records its calls as probes (its own evidence bucket, never the LLM's); ``live`` also places them as real
  orders through the same order path — every gate, the risk-per-trade budget, the stand-aside (judged on
  JEV'S OWN record, so it starts at explore size) and the atomic bracket. Code enforces survival for both
  traders; each owns its positions. The API key is read from TYPESAFE_API_KEY by the SDK.

  ``manage_positions`` (live): each pass first shows Jev its own open positions — what happened since entry —
  and lets it hold, tighten the stop, extend the target or close, executed by code through the LLM's own
  monotonic tool bodies and scored like the LLM's closes (exit probes vs the replayed exit stack).

  ``archived`` ends the experiment: nothing calls TypeSafe and Jev places or manages nothing, but the dashboard
  and the Supervisor keep its record as a stopped experiment, frozen once over its own window
  (``jev.dual_run_report``). Jev was archived on 2026-10-27: no edge after 22 days and out of API credits.
  """
  mode: str = "off"                 # off | shadow | live | archived (stopped: no calls, final record frozen)
  model: str = "jev-latest"         # pin a versioned id (e.g. jev-1.13.0) once its record matters
  max_open_positions: int = 1       # Jev-owned open positions + resting entries, at most
  max_entries_per_day: int = 6      # Jev live entries per UTC day, at most (a runaway-model guard)
  max_symbols_per_run: int = 8      # symbols Jev is asked about per run (freshest analyses first)
  timeout_sec: float = 5.0          # per request; Jev answers in ~70-500 ms
  risk_scale: float = 1.0           # extra multiplier on Jev's risk budget (<= 1 only shrinks)
  manage_positions: bool = True     # live: Jev may hold / protect / extend / close its own open positions


JUDGE_MODES = ("off", "shadow", "live")
JUDGE_BACKENDS = ("openai", "microsoft")


@dataclass
class JudgeConfig:
  """The Judge (src/judge.py): a decision model that HELPS the trading agent instead of trading next to it.

  Built on the Jev lessons (docs/analysis/2026-10-27-market-and-next-decision-model.md). Two jobs:

  * **call judge**: every direction call the agent makes is shown, blind to its side, to the Decisions API
    (labels plus chart images), asked where price will be over the playbook's holding time, in every option
    order. The answer is stamped on the call's signal probe and scored on the settled return next to the
    agent's own stated confidence.
  * **run triage**: before a flat-book agent run, "will this run put a new call on record?" Scored against
    what the run did.

  ``shadow`` records and scores only. ``live`` lets each job act, but only once ITS OWN record proves it:
  the call judge can shrink a call to the explore size when its low band is shown to lose (never a veto,
  never an upsize), and triage can skip a run it rates below a threshold set by the miss budget, while one
  run in ``1 / triage_explore_rate`` of those still goes ahead to keep measuring and no gap ever exceeds
  ``triage_max_skip_min``. Empty endpoint / key / model fall back to the trading agent's AZURE_OPENAI_*.
  ``control_endpoint`` (off when empty) asks the same questions to a second backend, e.g. Microsoft-Decision-1.
  """
  mode: str = "shadow"               # off | shadow (record + score) | live (acts once its own record proves it)
  backend: str = "openai"            # openai = Azure OpenAI Decisions API (gpt-6-luna) | microsoft = Microsoft-Decision-1
  endpoint: str = ""                 # "" = AZURE_OPENAI_ENDPOINT
  api_key: str = ""                  # "" = AZURE_OPENAI_API_KEY
  model: str = ""                    # deployment name; "" = AZURE_OPENAI_DEPLOYMENT
  control_backend: str = "microsoft"
  control_endpoint: str = ""         # "" = no control run
  control_api_key: str = ""          # "" = the primary key
  control_model: str = ""
  timeout_sec: float = 4.0           # per request; the order path waits at most this long for a second opinion
  call_judge: bool = True
  triage: bool = True
  chart_images: bool = True          # openai backend: send 15m / 1h / 4h candle charts with the labels
  triage_miss_budget: float = 0.10   # live: share of call-making runs a skip may miss, measured on the record
  triage_explore_rate: float = 0.25  # live: share of would-skip runs that still run, so the record stays honest
  triage_max_skip_min: float = 60.0  # live: never go longer than this without a full run
  triage_min_runs: int = 200         # live: labelled runs needed before triage may skip anything
  triage_min_useful: int = 30        # ...of which at least this many put a call on record


HEDGED_CARRY_MODES = ("off", "shadow")


@dataclass
class HedgedCarryConfig:
  """The hedged cash-and-carry shadow (src/hedged_carry.py, Dec 20 2026): long spot + short perp held while
  funding pays the short, tracked on VIRTUAL pairs at live quotes with settled funding and four taker fees.
  It never places an order. ``shadow`` records and reports (dashboard, Supervisor, hourly log); ``off``
  tracks nothing. Going live would need its own code and the owner's yes; ``live_min_n`` / ``live_min_t``
  only set when the report says the record is ready for that review.
  """
  mode: str = "shadow"               # off | shadow (paper pairs only)
  # Minutes between universe scans (three public calls). Must stay under the shortest funding interval
  # (1h on KuCoin) so every open pair gets an exit decision before each settlement.
  scan_min: float = 15.0
  # Enter when the rate that just settled pays the pair's round trip (4 taker fees + both spreads, read live)
  # within this many settlements. WIDE ON PURPOSE: the shadow costs nothing, and its bands by coverPayments are
  # how a live bar gets chosen. The replayed bar (~3: 0.1% against a fee-only 0.32% round trip) opened nothing
  # on Dec 20 2026, because the extreme rates sit on thin books whose spreads make the round trip 2-12%.
  payments_to_cover: float = 10.0
  # One virtual pair's spot notional (USDT): what this account could really put on, so a pair "fills" only
  # when one contract lot fits inside it and both books have the size. Local only, never published.
  notional_usdt: float = 25.0
  max_open: int = 10                 # virtual pairs open at once (bounds the per-settlement history reads)
  live_min_n: int = 20               # the owner's bar for a live review: closed pairs...
  live_min_t: float = 2.0            # ...and t of net per pair


@dataclass
class EdgeConfig:
  """Adaptive edge controller (src/edge.py) — risk posture derived from rolling realized results.

  Self-tuning by design: when recent evidence is net-losing the bot reduces capital at
  risk, benches symbols that keep losing, and shrinks size during loss streaks — then
  relaxes back automatically once realized expectancy turns positive. Legacy adaptive-RR
  fields remain loadable for backward compatibility, but are not used by live admission.
  """
  enabled: bool = True
  lookback_trades: int = 30        # rolling window of realized closes the stats are computed over
  min_trades: int = 8              # minimum closes before adaptive actions kick in (else static behavior)
  rr_step: float = 0.5             # added to the futures RR floor while expectancy is negative
  rr_cap: float = 2.5              # ceiling for the adaptive RR floor
  rr_stale_hours: float = 18.0     # if no realized close in this long, the raise decays back to base
                                   # (a losing streak old enough to have frozen trading shouldn't keep
                                   # the bar raised — that lockout prevents the wins that would lower it)
  symbol_rr_min_trades: int = 2    # min closes ON A SYMBOL before its own RR floor is raised (per-symbol)
  bench_lookback: int = 5          # per-symbol recent closes examined for the bench
  bench_min_losses: int = 3        # losses within that lookback (with negative net) that bench the symbol
  bench_cooldown_hours: float = 12.0  # base bench rest, scaled by loss count (see bench_cooldown_max_mult)
  bench_cooldown_max_mult: int = 4    # max multiplier on the bench rest for a persistently-losing symbol
  streak_threshold: int = 2        # consecutive realized losses that trigger the size throttle
  streak_size_factor: float = 0.5  # entry-size multiplier while on a losing streak
  direction_min_trades: int = 5    # evidence required before long/short-specific adaptation
  negative_expectancy_size_factor: float = 0.5  # explore smaller on a losing direction; auto-restores
  stand_aside_no_edge_family: bool = True  # zero stake on a PLAYBOOK (judged per side once that side
                                           # has its own sample) whose measured net-of-cost return is not
                                           # above its own standard error over a real sample: t = net/SE
                                           # < 1, which covers "no edge" (net <= 0) and a positive net
                                           # still inside its noise. t = 1 is the zero point of
                                           # uncertainty-shrunk Kelly; the bar is stateless (recomputed
                                           # every run, can flip near the line — the explore floor bounds
                                           # that step). Probes still record at call time, so it re-opens
                                           # on its own once net clears one SE. See
                                           # edge.family_stake_status. Master escape hatch if it over-fires.
  taker_flow_enabled: bool = True  # sample KuCoin's public taker tape each poll and stamp the
                                   # aggressor balance onto every direction call, so
                                   # edge.taker_flow_edge_stats can measure whether order flow
                                   # predicts ON THIS VENUE at OUR horizons. Pure observation — no
                                   # gate, no sizing input, no wake trigger reads it. Off = stop
                                   # collecting; the statistic then reports what it already has.
  taker_flow_max_symbols: int = 12  # cap on tape samples per poll (one public REST call each). Held
                                   # positions are sampled first, so the cap trims the watchlist
                                   # tail rather than an open trade.
  explore_unproven_family_factor: float = 0.4  # risk multiplier for a setup family that has NOT yet
                                           # earned a scored verdict (< 20 probes). Probes record from
                                           # the market price at signal time, so a family's evidence is
                                           # independent of our size — we can measure a new playbook while
                                           # risking little on it. Keeps exploring newly-reachable
                                           # playbooks (breakout/range_edge) cheap on a small account.
                                           # Once scored, size ramps from this floor at t=1 to full at
                                           # t=2; a SIDE still thin on its own stays at this floor
                                           # whatever the pooled family earned. See
                                           # edge.family_explore_factor.


@dataclass
class CircuitBreakerConfig:
  max_daily_drawdown_pct: float
  max_consecutive_losses: int
  max_portfolio_heat_pct: float
  cooldown_minutes: float


@dataclass
class ProfitProtectionConfig:
  """Code-driven profit guards enforced outside the LLM (see src/protection.py)."""
  enabled: bool
  dry_run: bool
  breakeven_trigger_r: float
  breakeven_fee_pct: float
  giveback_pct: float
  min_favorable_excursion_pct: float
  no_chase_enabled: bool
  post_win_cooldown_minutes: float
  no_chase_buffer_pct: float
  # Give-back arming: don't let the give-back cap act until the run has reached this multiple of
  # the trade's own initial risk (stop distance). Stops the cap from strangling winners at
  # fee-scale (+0.3-0.5% ROE closes) while losses ride to the full stop. 0 = pct-arming only.
  giveback_arm_r: float = 1.0
  # Early invalidation: a trade that NEVER went meaningfully green and is failing toward its stop is
  # cut early instead of riding to the full SL. The bot's MFE/MAE data shows winners work almost
  # immediately (stay green from entry) while losers go against from the start — so this surgically
  # shrinks losers without touching winners. Cuts avg loss, the side that's been > avg win.
  early_cut_enabled: bool = True
  early_cut_grace_min: float = 20.0        # give a fresh entry this long to work before it can be cut
  early_cut_min_favorable_pct: float = 0.003  # if peak excursion never reached this (frac of entry), it "never worked"
  # ...and it's this far toward the stop → cut the remaining distance. Raised 0.6→0.85 (Jul 2026) on
  # MAE research + the bot's own data: a stop/time-cut must sit OUTSIDE the adverse-excursion band of
  # your WINNING trades or it stops you out when you're right (winners here breathe ~0.57R of MAE; a
  # cut at 0.6R sat inside that band and killed real trend trades — e.g. NEAR, cut at 0.65R moments
  # before a +4% run). At 0.85 the early-cut only front-runs a stop that's nearly certain to hit,
  # which is its legitimate purpose; normal pre-breakout heat is left alone.
  early_cut_mae_frac: float = 0.85
  # Trend-adaptive exits (Jul 2026 profitability fix): the fixed 1R breakeven + 35% give-back cap is a
  # mean-reversion harness — it shook the bot out of exactly the high-ATR *trends* it correctly picked
  # (ZEC ran +354%/mo; the bot netted a loss across 8 lifecycles, cutting winners at fee-scale while
  # losers rode to the full stop). When the entry was taken in a STRONG, TRENDING regime, the guards
  # loosen so a winner can run: the breakeven ratchet arms later and the give-back cap tolerates a
  # deeper pullback (or an ATR chandelier trail takes over). The tight defaults still govern chop.
  trend_adaptive_enabled: bool = True
  trend_runner_r: float = 2.0        # a trade whose peak favorable run reaches this many R is a revealed trend
                                     # winner — no external regime feed needed; its OWN behavior proves it
  trend_giveback_pct: float = 0.55   # once a runner, tolerate giving back this much of peak (vs giveback_pct in chop)
  trend_giveback_arm_r: float = 2.5  # ...and only arm the (loosened) give-back cap after this much favorable run
  # Trailing ratchet (Jul 2026 profitability fix): the fixed give-back MARKET-CLOSE was capping every
  # winner at ~1.1R gross — it exits the instant price retraces X% of peak, so a normal wobble-then-
  # continue never reaches the 1.5-2R bracket TP, and fees then shrink that 1.1R to ~0.4R net (the
  # account's "wins < losses in R" problem). Replaced with a self-normalizing R-based TRAILING STOP:
  # once the trade arms (>= breakeven_trigger_r), the stop ratchets up to lock (peak - trail_distance_r
  # × own-risk), never below fee-breakeven, and NEVER moves against the trade. Because it's a resting
  # stop (not a market close) the trade rides through shallow pullbacks to its TP or trails a runner —
  # letting winners run while breakeven-lock still guarantees no loss. R units = no ATR feed, no % to tune.
  trail_enabled: bool = True
  # Jul 23 2026 give-back fix: the trail used to ARM only at breakeven_trigger_r (1R) and trail a full
  # 1R behind the peak. But the account's real trades peak on a 0.3–1.7R scale — 16 of 19 recent closes
  # peaked BELOW +1R, so the trail never armed and they round-tripped from green to a FULL stop-out
  # (ERA +0.85R→−0.05, ONDO +0.80R→+0.44, RE +1.72R→+0.78 giving back ~1R). Two changes, both still
  # pure-R (no ATR/%/per-symbol tuning, self-normalizing): (1) arm the trail at `trail_arm_r` (0.6R) so
  # a trade that has shown a real edge locks in profit long before +1R; (2) lock the GREATER of a
  # fraction of the peak run (`trail_lock_frac`) and the fixed-R trail — the fraction captures the
  # mid-size runs (peak 0.6–1.5R) that dominate the sample, the fixed-R trail captures genuine big
  # runners. Floored at fee-breakeven, never moves against the trade, resting stop (rides wobbles to TP).
  # Jul 27 2026 correction — the Jul 23 tuning above was measured and it made things WORSE. Arming at
  # 0.5R and locking 50% of the peak meant the trail engaged on *noise-scale* excursions (the sample's
  # median favourable excursion is 0.27R) and then took half of it. LIVE: 27 trades, 37% win rate,
  # avg win +0.38R vs avg loss -0.60R, net -6.4R. Replaying those same entries on real 1m paths under
  # the planned bracket isolates the exit rule: 63% win rate but avg win +0.35R vs avg loss -1.05R, a
  # 0.33 payoff ratio, net -4.5R. No win rate survives that payoff. Trail-arm sweep on the same paths:
  #   arm 0.40R -0.17R | 0.50R +0.39R | 0.75R -0.24R | 1.00R +2.72R | 1.25R +2.25R | 1.50R +1.97R
  # The principle the numbers are pointing at: a trailing stop must not arm until the favourable run has
  # cleared the NOISE BAND the stop was drawn around — that band was ~1.4x ATR when the sweep above ran.
  # Aug 11 2026 correction — that sweep endorsed "1R", but 1R is a distance in *stop units*, and the stop
  # floor has since roughly DOUBLED (STOP_ATR_FLOOR_MULT 2.5, adaptive to 3-4x ATR; live median stop is
  # 3.0x the intraday ATR vs 1.4x in July). So the SAME 1.0R now sits at ~3x ATR — a move the tape almost
  # never makes: over the last 58 live closes the median favourable excursion was 0.30R and only 12%
  # reached +1R, so the trail NEVER armed and winners round-tripped from solid green to a full stop-out
  # (GRAM +0.73R->-0.96R, ADA +0.62R->-1.01R, XRP +0.67R->-0.93R; 21 trades peaked +0.95R avg and kept
  # +0.24R). The parameter stayed frozen in R-units while R's meaning doubled underneath it. 0.5R restores
  # the arming distance the July replay actually validated (~1.4-1.5x ATR at today's wider stop) — this
  # preserves that finding under the new geometry, it does not overturn it. Replaying the 58 closes,
  # arming at 0.5R lifts expectancy from -0.24R toward -0.13R and is flat across 0.4-0.6R (not a knife-
  # edge). TODO(self-tuning): the truly maintenance-free form anchors the arm to ATR, not R
  # (arm_r = ~1.4 / stop_atr_mult), so it can't re-stale the next time the adaptive stop floor moves.
  trail_arm_r: float = 0.5           # arm once the run clears the noise band (~1.4x ATR at the live stop)
  trail_lock_frac: float = 0.33      # lock at least this fraction of the peak favourable run once armed
  trail_distance_r: float = 1.0      # ...or trail this many R below the peak, whichever locks MORE


@dataclass
class RegimeConfig:
  """Regime-aware entry throttle + trend-aligned shorts (see src/regime.py)."""
  throttle_enabled: bool            # raise confidence bar + shrink size in a hostile regime
  caution_min_confidence: float     # elevated confidence floor when daily is bearish/exhausted
  caution_size_factor: float        # position-size multiplier in a hostile regime
  trend_shorts_enabled: bool        # permit trend-aligned shorts past the anti-FOMO gate
  trend_short_min_confidence: float # confidence bar specifically for a counter-bounce short
  trend_short_require_15m: bool     # require 15m (not just 1h) bearish confirmation for the short
  # Correlation gate: block LONGs on non-major alts while BTC's daily regime is bearish (alts are
  # high-beta to BTC; longing them into a BTC downtrend is what blew up on RE-USDT, 2026-06-21).
  alt_long_block_enabled: bool = True
  alt_majors: tuple = ("BTC", "ETH")  # symbols exempt from the alt-long gate (they have their own daily gate)
  # Fade-extreme playbook (Aug 2026). The bot could only ever express trend continuation: its regime
  # label read "trending" on 68 of 69 entries, the daily gate blocks counter-daily entries, and the 1h
  # gate blocks anything the 1h opposes — which a fade has against it by definition. Measured on the
  # live universe (50d, 12 symbols) continuation returned -0.017% gross over 3,408 samples: flat, and
  # flat does not cover a 0.10% round trip. This does NOT assert that fading works (same test: positive
  # in both halves but only t~1.0-1.6 over 135 independent events). It lets the setup reach the model
  # so signal_edge_stats can score it per family and risk can follow whatever actually pays. RSI bands
  # are the textbook 30/70, deliberately not fitted to this sample.
  fade_extreme_enabled: bool = True
  fade_extreme_oversold_rsi: float = 30.0
  fade_extreme_overbought_rsi: float = 70.0
  # Declared alternative playbooks (Aug 2026). The alignment gates only admit trend-aligned entries
  # freely, and a trend-aligned entry is tagged 'continuation' — so continuation was the ONLY family
  # that could reach the book, gathered ~every probe, measured no-edge, and the model kept taking it for
  # want of anything else it was allowed to express. breakout/range_edge had no gate carve-out and are
  # never auto-inferred, so a counter-trend one was rejected before it could log a single probe → 0
  # samples → "untested" forever. This admits a declared playbook on the model's call alone (WHICH
  # playbook is an opportunity decision, the model's job); survival stays code-governed downstream —
  # explore-sizing while unproven, family sizing on measured shortfall, stand-aside once it settles to
  # no-edge. Widens what may be proposed, never what may be risked. See regime.allow_declared_setup.
  declared_setups_enabled: bool = True
  declarable_setup_families: tuple = ("breakout", "range_edge", "funding_carry", "macro_event")
  # Scheduled macro releases (CPI / FOMC / NFP). Two halves, split along the usual line. SURVIVAL:
  # no NEW risk is opened in the minutes before a known high-impact print — a risk control in the same
  # family as the drawdown breaker, making no claim about direction, and leaving open positions and
  # their brackets completely alone. OPPORTUNITY: the model may declare setup_family='macro_event' to
  # trade the resolution afterwards, scored by signalEdge.by_family like every other playbook.
  # The one-hour windows are where the effect is MEASURED to live, not a round number: through 2026
  # BTC's explanatory power against CPI surprises concentrated at the one-hour horizon (Block Scholes)
  # and single prints moved it 4-8% intraday. The effect is also decaying (BTC shrugged off the July
  # 2026 print; Deribit CPI-day premium fell +25% -> <5%), which is precisely why the tradeable half is
  # a scored, explore-sized family that de-sizes itself rather than an assumption baked into code.
  macro_events_enabled: bool = True
  macro_event_before_min: float = 60.0
  macro_event_after_min: float = 60.0
  # A blanket BTC/alt veto misses genuine relative-strength leaders.  Permit only an alt whose own
  # daily, 4h, 1h and 15m trends are all bullish at high confidence, then size it down.  This is a
  # signal-based exception, not a symbol allow-list, so it adapts as leadership rotates.
  relative_strength_longs_enabled: bool = True
  relative_strength_min_confidence: float = 0.82
  relative_strength_size_factor: float = 0.5
  # Conviction sizing: scale position size by how far confidence clears the floor, so low-conviction
  # entries size down instead of taking full size (the SOL drawdown was full-size low-conviction shorts).
  conviction_sizing_enabled: bool = True
  conviction_full_confidence: float = 0.85   # confidence at/above which full size is used
  conviction_min_size_factor: float = 0.5    # size multiplier at the confidence floor
  # Deadlock break: in a clean daily trend, allow the daily-aligned entry past the 1h gate when a 1h
  # counter-bounce is stalling (15m no longer confirms it) — fixes the both-directions-blocked stall.
  deadlock_break_enabled: bool = True
  deadlock_min_confidence: float = 0.72      # raised confidence bar to take the trend-continuation entry
  # Reversal long: allow a LONG past a bearish daily gate when 1h+15m confirm a turn and confidence is
  # high — the lagging daily gate otherwise forbids catching reversals (missed an +11% ETH bounce).
  reversal_longs_enabled: bool = True
  reversal_long_min_confidence: float = 0.80  # high bar — counter-daily longs are only for confirmed turns
  reversal_long_require_15m: bool = True      # require 15m (not just 1h) bullish confirmation
  # Mirror: allow a SHORT past a bullish daily gate when 1h+15m confirm a roll-over (regimes flip both ways).
  reversal_shorts_enabled: bool = True
  reversal_short_min_confidence: float = 0.80
  reversal_short_require_15m: bool = True


@dataclass
class TelegramConfig:
  enabled: bool
  bot_token: str
  chat_id: str
  silent: bool


@dataclass
class SupervisorConfig:
  enabled: bool
  log_file: str
  log_max_bytes: int
  log_backup_count: int


@dataclass
class LangsmithConfig:
  enabled: bool
  api_key: Optional[str]
  project: Optional[str]
  api_url: Optional[str]
  tracing: bool
  sample_rate: float = 0.1  # head-sampling fraction of runs sent to LangSmith (avoids monthly trace limit)


@dataclass
class DashboardConfig:
  enabled: bool
  connection_string: str
  table_name: str
  container_name: str
  publish_interval_sec: float
  disclosure: str          # "normalized" (default) | "absolute" | "both"
  feed_limit: int
  index_base: float        # equity index start (default 100.0)


@dataclass
class AppConfig:
  azure: AzureConfig
  apim: ApimConfig
  kucoin: KucoinConfig
  kucoin_futures: KucoinFuturesConfig
  trading: TradingConfig
  circuit_breaker: CircuitBreakerConfig
  profit_protection: ProfitProtectionConfig
  regime: RegimeConfig
  langsmith: LangsmithConfig
  telegram: TelegramConfig
  supervisor: SupervisorConfig
  dashboard: DashboardConfig
  tracing_enabled: bool
  console_tracing: bool
  openai_trace_api_key: Optional[str]
  memory_file: str
  retention_days: int
  agent_max_turns: int
  # Adaptive edge controller — defaulted so existing AppConfig constructions keep working;
  # load_config wires env overrides explicitly.
  edge: EdgeConfig = field(default_factory=EdgeConfig)
  jev: JevConfig = field(default_factory=JevConfig)
  judge: JudgeConfig = field(default_factory=JudgeConfig)
  hedged_carry: HedgedCarryConfig = field(default_factory=HedgedCarryConfig)


def load_config() -> AppConfig:
  coins_env = os.getenv("COINS", "")
  coins = [c.strip() for c in coins_env.split(",") if c.strip()]
  kucoin_base_url = os.getenv("KUCOIN_BASE_URL", "https://api.kucoin.com")
  kucoin_futures_base_url = os.getenv("KUCOIN_FUTURES_BASE_URL", "https://api-futures.kucoin.com")

  config = AppConfig(
    azure=AzureConfig(
      endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
      deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2"),
      api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-01-preview"),
      api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
    ),
    apim=ApimConfig(
      endpoint=os.getenv("AZURE_APIM_OPENAI_ENDPOINT", ""),
      deployment=os.getenv("AZURE_APIM_OPENAI_DEPLOYMENT", ""),
      api_version=os.getenv("AZURE_APIM_OPENAI_API_VERSION", "2024-08-01-preview"),
      subscription_key=os.getenv("AZURE_APIM_OPENAI_SUBSCRIPTION_KEY"),
    ),
    kucoin=KucoinConfig(
      api_key=os.getenv("KUCOIN_API_KEY", ""),
      secret=os.getenv("KUCOIN_API_SECRET", ""),
      passphrase=os.getenv("KUCOIN_API_PASSPHRASE", ""),
      base_url=kucoin_base_url,
    ),
    kucoin_futures=KucoinFuturesConfig(
      enabled=_as_bool(os.getenv("KUCOIN_FUTURES_ENABLED"), True),
      base_url=kucoin_futures_base_url,
      margin_mode=os.getenv("KUCOIN_FUTURES_MARGIN_MODE", "cross").strip().lower(),
    ),
    trading=TradingConfig(
      coins=coins,
      flexible_coins_enabled=_as_bool(os.getenv("FLEXIBLE_COINS_ENABLED"), True),
      paper_trading=_as_bool(os.getenv("PAPER_TRADING"), True),
      max_position_usd=float(os.getenv("MAX_POSITION_USD", "500")),
      risk_per_trade_pct=float(os.getenv("RISK_PER_TRADE_PCT", "0.01")),
      min_confidence=float(os.getenv("MIN_CONFIDENCE", "0.65")),
      sentiment_filter_enabled=_as_bool(os.getenv("SENTIMENT_FILTER_ENABLED"), False),
      sentiment_min_score=float(os.getenv("SENTIMENT_MIN_SCORE", "0.55")),
      poll_interval_sec=float(os.getenv("POLL_INTERVAL_SEC", "60")),
      price_change_trigger_pct=float(os.getenv("PRICE_CHANGE_TRIGGER_PCT", "0.5")),
      max_idle_polls=int(os.getenv("MAX_IDLE_POLLS", "10")),
      max_leverage=float(os.getenv("MAX_LEVERAGE", "3")),
      max_trades_per_symbol_per_day=int(os.getenv("MAX_TRADES_PER_SYMBOL_PER_DAY", "6")),
      min_net_profit_usd=float(os.getenv("MIN_NET_PROFIT_USD", "0.5")),
      min_profit_roi_pct=float(os.getenv("MIN_PROFIT_ROI_PCT", "0.008")),
      estimated_slippage_pct=float(os.getenv("ESTIMATED_SLIPPAGE_PCT", "0.001")),
      range_trading_enabled=_as_bool(os.getenv("RANGE_TRADING_ENABLED"), True),
      # Off by default: a 60% tranche at 60% of target compresses a 1.5R admitted setup to
      # only 1.14R gross while the full stop remains. It stays available as an explicit opt-in.
      partial_tp_enabled=_as_bool(os.getenv("PARTIAL_TP_ENABLED"), False),
      kelly_sizing_enabled=_as_bool(os.getenv("KELLY_SIZING_ENABLED"), True),
      kelly_min_trades=int(os.getenv("KELLY_MIN_TRADES", "30")),
      prefer_limit_orders=_as_bool(os.getenv("PREFER_LIMIT_ORDERS"), True),
      limit_order_timeout_sec=float(os.getenv("LIMIT_ORDER_TIMEOUT_SEC", "20")),
      post_loss_cooldown_minutes=float(os.getenv("POST_LOSS_COOLDOWN_MINUTES", "30")),
      max_entry_leverage=float(os.getenv("MAX_ENTRY_LEVERAGE", "3")),
      min_trade_interval_minutes=float(os.getenv("MIN_TRADE_INTERVAL_MINUTES", "10")),
      max_24h_volatility_pct=float(os.getenv("MAX_24H_VOLATILITY_PCT", "30")),
      max_atr_pct_for_entry=float(os.getenv("MAX_ATR_PCT_FOR_ENTRY", "9")),
      entry_limit_expiry_minutes=float(os.getenv("ENTRY_LIMIT_EXPIRY_MINUTES", "15")),
      min_entry_deviation_pct=float(os.getenv("MIN_ENTRY_DEVIATION_PCT", "0.0005")),
      research_handoff_after_no_trade_runs=int(os.getenv("RESEARCH_HANDOFF_AFTER_NO_TRADE_RUNS", "3")),
      size_quality_floor=float(os.getenv("SIZE_QUALITY_FLOOR", "0.5")),
      min_entry_notional_usd=float(os.getenv("MIN_ENTRY_NOTIONAL_USD", "0")),
      marketable_entry_max_dev_pct=float(os.getenv("MARKETABLE_ENTRY_MAX_DEV_PCT", "0.01")),
      marketable_entry_min_confidence=float(os.getenv("MARKETABLE_ENTRY_MIN_CONFIDENCE", "0")),
      stop_atr_floor_mult=float(os.getenv("STOP_ATR_FLOOR_MULT", "2.5")),
      stop_atr_floor_adaptive=_as_bool(os.getenv("STOP_ATR_FLOOR_ADAPTIVE"), True),
      stop_atr_floor_max_widen=float(os.getenv("STOP_ATR_FLOOR_MAX_WIDEN", "4.0")),
      stop_floor_scales_target=_as_bool(os.getenv("STOP_FLOOR_SCALES_TARGET"), True),
      slippage_autotune_enabled=_as_bool(os.getenv("SLIPPAGE_AUTOTUNE_ENABLED"), True),
      slippage_autotune_min_samples=int(os.getenv("SLIPPAGE_AUTOTUNE_MIN_SAMPLES", "8")),
      risk_targeted_sizing=_as_bool(os.getenv("RISK_TARGETED_SIZING"), True),
      max_position_equity_pct=float(os.getenv("MAX_POSITION_EQUITY_PCT", "0.5")),
      min_futures_listing_age_days=float(os.getenv("MIN_FUTURES_LISTING_AGE_DAYS", "7")),
      research_handoff_cooldown_min=float(os.getenv("RESEARCH_HANDOFF_COOLDOWN_MIN", "30")),
      min_futures_rr=float(os.getenv("MIN_FUTURES_RR", "1.5")),
      screener_min_turnover_usd_24h=float(os.getenv("SCREENER_MIN_TURNOVER_USD_24H", "5000000")),
      atomic_bracket_enabled=_as_bool(os.getenv("ATOMIC_BRACKET_ENABLED"), True),
      emergency_sl_pct=float(os.getenv("EMERGENCY_SL_PCT", "0.02")),
      flat_agent_cooldown_sec=float(os.getenv("FLAT_AGENT_COOLDOWN_SEC", "600")),
      active_agent_cooldown_sec=float(os.getenv("ACTIVE_AGENT_COOLDOWN_SEC", "300")),
      flat_backoff_max_multiplier=float(os.getenv("FLAT_BACKOFF_MAX_MULTIPLIER", "1.0")),
      price_noise_multiplier=float(os.getenv("PRICE_NOISE_MULTIPLIER", "4.0")),
      price_trigger_max_multiplier=float(os.getenv("PRICE_TRIGGER_MAX_MULTIPLIER", "2.0")),
      loop_watchdog_min=float(os.getenv("LOOP_WATCHDOG_MIN", "15")),
    ),
    circuit_breaker=CircuitBreakerConfig(
      max_daily_drawdown_pct=float(os.getenv("CB_MAX_DAILY_DRAWDOWN_PCT", "3.0")),
      max_consecutive_losses=int(os.getenv("CB_MAX_CONSECUTIVE_LOSSES", "3")),
      max_portfolio_heat_pct=float(os.getenv("CB_MAX_PORTFOLIO_HEAT_PCT", "6.0")),
      cooldown_minutes=float(os.getenv("CB_COOLDOWN_MINUTES", "120")),
    ),
    profit_protection=ProfitProtectionConfig(
      enabled=_as_bool(os.getenv("PROFIT_LOCK_ENABLED"), True),
      dry_run=_as_bool(os.getenv("PROFIT_LOCK_DRY_RUN"), False),
      breakeven_trigger_r=float(os.getenv("PROFIT_LOCK_BREAKEVEN_TRIGGER_R", "0.5")),
      breakeven_fee_pct=float(os.getenv("PROFIT_LOCK_BREAKEVEN_FEE_PCT", "0.0015")),
      giveback_pct=float(os.getenv("PROFIT_LOCK_GIVEBACK_PCT", "0.35")),
      min_favorable_excursion_pct=float(os.getenv("PROFIT_LOCK_MIN_FE_PCT", "0.005")),
      no_chase_enabled=_as_bool(os.getenv("NO_CHASE_ENABLED"), True),
      post_win_cooldown_minutes=float(os.getenv("POST_WIN_COOLDOWN_MINUTES", "45")),
      no_chase_buffer_pct=float(os.getenv("NO_CHASE_BUFFER_PCT", "0.001")),
      giveback_arm_r=float(os.getenv("PROFIT_LOCK_GIVEBACK_ARM_R", "1.0")),
      early_cut_enabled=_as_bool(os.getenv("EARLY_CUT_ENABLED"), True),
      early_cut_grace_min=float(os.getenv("EARLY_CUT_GRACE_MIN", "20")),
      early_cut_min_favorable_pct=float(os.getenv("EARLY_CUT_MIN_FAVORABLE_PCT", "0.003")),
      early_cut_mae_frac=float(os.getenv("EARLY_CUT_MAE_FRAC", "0.85")),
      trend_adaptive_enabled=_as_bool(os.getenv("PROFIT_LOCK_TREND_ADAPTIVE"), True),
      trend_runner_r=float(os.getenv("PROFIT_LOCK_TREND_RUNNER_R", "2.0")),
      trend_giveback_pct=float(os.getenv("PROFIT_LOCK_TREND_GIVEBACK_PCT", "0.55")),
      trend_giveback_arm_r=float(os.getenv("PROFIT_LOCK_TREND_GIVEBACK_ARM_R", "2.5")),
      trail_enabled=_as_bool(os.getenv("PROFIT_LOCK_TRAIL_ENABLED"), True),
      trail_arm_r=float(os.getenv("PROFIT_LOCK_TRAIL_ARM_R", "0.5")),
      trail_lock_frac=float(os.getenv("PROFIT_LOCK_TRAIL_LOCK_FRAC", "0.33")),
      trail_distance_r=float(os.getenv("PROFIT_LOCK_TRAIL_DISTANCE_R", "1.0")),
    ),
    edge=EdgeConfig(
      enabled=_as_bool(os.getenv("ADAPTIVE_EDGE_ENABLED"), True),
      lookback_trades=int(os.getenv("EDGE_LOOKBACK_TRADES", "30")),
      min_trades=int(os.getenv("EDGE_MIN_TRADES", "8")),
      rr_step=float(os.getenv("EDGE_RR_STEP", "0.5")),
      rr_cap=float(os.getenv("EDGE_RR_CAP", "2.5")),
      rr_stale_hours=float(os.getenv("EDGE_RR_STALE_HOURS", "18")),
      symbol_rr_min_trades=int(os.getenv("EDGE_SYMBOL_RR_MIN_TRADES", "2")),
      bench_lookback=int(os.getenv("EDGE_BENCH_LOOKBACK", "5")),
      bench_min_losses=int(os.getenv("EDGE_BENCH_MIN_LOSSES", "3")),
      bench_cooldown_hours=float(os.getenv("EDGE_BENCH_COOLDOWN_HOURS", "12")),
      bench_cooldown_max_mult=int(os.getenv("EDGE_BENCH_COOLDOWN_MAX_MULT", "4")),
      streak_threshold=int(os.getenv("EDGE_STREAK_THRESHOLD", "2")),
      streak_size_factor=float(os.getenv("EDGE_STREAK_SIZE_FACTOR", "0.5")),
      direction_min_trades=int(os.getenv("EDGE_DIRECTION_MIN_TRADES", "5")),
      negative_expectancy_size_factor=float(os.getenv("EDGE_NEGATIVE_EXPECTANCY_SIZE_FACTOR", "0.5")),
      stand_aside_no_edge_family=_as_bool(os.getenv("EDGE_STAND_ASIDE_NO_EDGE_FAMILY"), True),
      explore_unproven_family_factor=float(os.getenv("EDGE_EXPLORE_UNPROVEN_FAMILY_FACTOR", "0.4")),
      taker_flow_enabled=_as_bool(os.getenv("TAKER_FLOW_ENABLED"), True),
      taker_flow_max_symbols=int(os.getenv("TAKER_FLOW_MAX_SYMBOLS", "12")),
    ),
    regime=RegimeConfig(
      throttle_enabled=_as_bool(os.getenv("REGIME_THROTTLE_ENABLED"), True),
      caution_min_confidence=float(os.getenv("REGIME_CAUTION_MIN_CONFIDENCE", "0.75")),
      caution_size_factor=float(os.getenv("REGIME_CAUTION_SIZE_FACTOR", "0.6")),
      trend_shorts_enabled=_as_bool(os.getenv("TREND_ALIGNED_SHORTS_ENABLED"), True),
      trend_short_min_confidence=float(os.getenv("TREND_SHORT_MIN_CONFIDENCE", "0.78")),
      trend_short_require_15m=_as_bool(os.getenv("TREND_SHORT_REQUIRE_15M"), True),
      fade_extreme_enabled=_as_bool(os.getenv("FADE_EXTREME_ENABLED"), True),
      fade_extreme_oversold_rsi=float(os.getenv("FADE_EXTREME_OVERSOLD_RSI", "30")),
      fade_extreme_overbought_rsi=float(os.getenv("FADE_EXTREME_OVERBOUGHT_RSI", "70")),
      declared_setups_enabled=_as_bool(os.getenv("DECLARED_SETUPS_ENABLED"), True),
      macro_events_enabled=_as_bool(os.getenv("MACRO_EVENTS_ENABLED"), True),
      macro_event_before_min=float(os.getenv("MACRO_EVENT_BEFORE_MIN", "60")),
      macro_event_after_min=float(os.getenv("MACRO_EVENT_AFTER_MIN", "60")),
      declarable_setup_families=tuple(
        s.strip().lower() for s in os.getenv("DECLARABLE_SETUP_FAMILIES", "breakout,range_edge,funding_carry,macro_event").split(",") if s.strip()
      ),
      alt_long_block_enabled=_as_bool(os.getenv("ALT_LONG_BLOCK_WHEN_BTC_BEARISH"), True),
      alt_majors=tuple(s.strip().upper() for s in os.getenv("ALT_MAJORS", "BTC,ETH").split(",") if s.strip()),
      relative_strength_longs_enabled=_as_bool(os.getenv("RELATIVE_STRENGTH_LONGS_ENABLED"), True),
      relative_strength_min_confidence=float(os.getenv("RELATIVE_STRENGTH_MIN_CONFIDENCE", "0.82")),
      relative_strength_size_factor=float(os.getenv("RELATIVE_STRENGTH_SIZE_FACTOR", "0.5")),
      conviction_sizing_enabled=_as_bool(os.getenv("CONVICTION_SIZING_ENABLED"), True),
      conviction_full_confidence=float(os.getenv("CONVICTION_FULL_CONFIDENCE", "0.85")),
      conviction_min_size_factor=float(os.getenv("CONVICTION_MIN_SIZE_FACTOR", "0.5")),
      deadlock_break_enabled=_as_bool(os.getenv("DEADLOCK_BREAK_ENABLED"), True),
      deadlock_min_confidence=float(os.getenv("DEADLOCK_MIN_CONFIDENCE", "0.72")),
      reversal_longs_enabled=_as_bool(os.getenv("REVERSAL_LONGS_ENABLED"), True),
      reversal_long_min_confidence=float(os.getenv("REVERSAL_LONG_MIN_CONFIDENCE", "0.80")),
      reversal_long_require_15m=_as_bool(os.getenv("REVERSAL_LONG_REQUIRE_15M"), True),
      reversal_shorts_enabled=_as_bool(os.getenv("REVERSAL_SHORTS_ENABLED"), True),
      reversal_short_min_confidence=float(os.getenv("REVERSAL_SHORT_MIN_CONFIDENCE", "0.80")),
      reversal_short_require_15m=_as_bool(os.getenv("REVERSAL_SHORT_REQUIRE_15M"), True),
    ),
    langsmith=LangsmithConfig(
      enabled=_as_bool(os.getenv("LANGSMITH_ENABLED"), False),
      api_key=os.getenv("LANGSMITH_API_KEY"),
      project=os.getenv("LANGSMITH_PROJECT"),
      api_url=os.getenv("LANGSMITH_API_URL"),
      tracing=_as_bool(os.getenv("LANGSMITH_TRACING"), False),
      sample_rate=float(os.getenv("LANGSMITH_SAMPLE_RATE", "0.1")),
    ),
    telegram=TelegramConfig(
      enabled=_as_bool(os.getenv("TELEGRAM_ENABLED"), False),
      bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
      chat_id=os.getenv("TELEGRAM_CHAT_ID", ""),
      silent=_as_bool(os.getenv("TELEGRAM_SILENT"), False),
    ),
    supervisor=SupervisorConfig(
      enabled=_as_bool(os.getenv("SUPERVISOR_ENABLED"), True),
      log_file=os.getenv("LOG_FILE", "traide.log"),
      log_max_bytes=int(os.getenv("LOG_MAX_BYTES", "5242880")),
      log_backup_count=int(os.getenv("LOG_BACKUP_COUNT", "3")),
    ),
    dashboard=DashboardConfig(
      enabled=_as_bool(os.getenv("DASHBOARD_PUBLISH_ENABLED"), False),
      connection_string=os.getenv("connection_string", ""),
      table_name=os.getenv("TRAIDE_TABLE_NAME", "traidedashboard"),
      container_name=os.getenv("TRAIDE_BLOB_NAME", "traide-dashboard"),
      publish_interval_sec=float(os.getenv("DASHBOARD_PUBLISH_INTERVAL_SEC", "300")),
      disclosure=os.getenv("DASHBOARD_DISCLOSURE", "normalized").strip().lower(),
      feed_limit=int(os.getenv("DASHBOARD_FEED_LIMIT", "30")),
      index_base=float(os.getenv("DASHBOARD_INDEX_BASE", "100")),
    ),
    tracing_enabled=_as_bool(os.getenv("ENABLE_TRACING"), False),
    console_tracing=_as_bool(os.getenv("ENABLE_CONSOLE_TRACING"), False),
    openai_trace_api_key=os.getenv("OPENAI_TRACE_API_KEY"),
    memory_file=os.getenv("MEMORY_FILE", ".agent_memory.json"),
    retention_days=int(os.getenv("RETENTION_DAYS", "90")),
    agent_max_turns=int(os.getenv("AGENT_MAX_TURNS", "20")),
    jev=JevConfig(
      mode=os.getenv("JEV_MODE", "off").strip().lower() or "off",
      model=os.getenv("JEV_MODEL", "jev-latest").strip() or "jev-latest",
      max_open_positions=int(os.getenv("JEV_MAX_OPEN_POSITIONS", "1")),
      max_entries_per_day=int(os.getenv("JEV_MAX_ENTRIES_PER_DAY", "6")),
      max_symbols_per_run=int(os.getenv("JEV_MAX_SYMBOLS_PER_RUN", "8")),
      timeout_sec=float(os.getenv("JEV_TIMEOUT_SEC", "5")),
      risk_scale=float(os.getenv("JEV_RISK_SCALE", "1.0")),
      manage_positions=_as_bool(os.getenv("JEV_MANAGE_POSITIONS"), True),
    ),
    judge=JudgeConfig(
      mode=os.getenv("JUDGE_MODE", "shadow").strip().lower() or "shadow",
      backend=os.getenv("JUDGE_BACKEND", "openai").strip().lower() or "openai",
      endpoint=os.getenv("JUDGE_ENDPOINT", "").strip(),
      api_key=os.getenv("JUDGE_API_KEY", "").strip(),
      model=os.getenv("JUDGE_MODEL", "").strip(),
      control_backend=os.getenv("JUDGE_CONTROL_BACKEND", "microsoft").strip().lower() or "microsoft",
      control_endpoint=os.getenv("JUDGE_CONTROL_ENDPOINT", "").strip(),
      control_api_key=os.getenv("JUDGE_CONTROL_API_KEY", "").strip(),
      control_model=os.getenv("JUDGE_CONTROL_MODEL", "").strip(),
      timeout_sec=float(os.getenv("JUDGE_TIMEOUT_SEC", "4")),
      call_judge=_as_bool(os.getenv("JUDGE_CALLS"), True),
      triage=_as_bool(os.getenv("JUDGE_TRIAGE"), True),
      chart_images=_as_bool(os.getenv("JUDGE_CHART_IMAGES"), True),
      triage_miss_budget=float(os.getenv("JUDGE_TRIAGE_MISS_BUDGET", "0.10")),
      triage_explore_rate=float(os.getenv("JUDGE_TRIAGE_EXPLORE_RATE", "0.25")),
      triage_max_skip_min=float(os.getenv("JUDGE_TRIAGE_MAX_SKIP_MIN", "60")),
      triage_min_runs=int(os.getenv("JUDGE_TRIAGE_MIN_RUNS", "200")),
      triage_min_useful=int(os.getenv("JUDGE_TRIAGE_MIN_USEFUL", "30")),
    ),
    hedged_carry=HedgedCarryConfig(
      mode=os.getenv("HEDGED_CARRY_MODE", "shadow").strip().lower() or "shadow",
      scan_min=float(os.getenv("HEDGED_CARRY_SCAN_MIN", "15")),
      payments_to_cover=float(os.getenv("HEDGED_CARRY_PAYMENTS_TO_COVER", "10")),
      notional_usdt=float(os.getenv("HEDGED_CARRY_NOTIONAL_USDT", "25")),
      max_open=int(os.getenv("HEDGED_CARRY_MAX_OPEN", "10")),
      live_min_n=int(os.getenv("HEDGED_CARRY_LIVE_MIN_N", "20")),
      live_min_t=float(os.getenv("HEDGED_CARRY_LIVE_MIN_T", "2.0")),
    ),
  )

  validate_config(config)
  return config


def validate_config(cfg: AppConfig) -> None:
  missing: list[str] = []
  if not cfg.azure.endpoint:
    missing.append("AZURE_OPENAI_ENDPOINT")
  if not cfg.azure.deployment:
    missing.append("AZURE_OPENAI_DEPLOYMENT")
  if not cfg.azure.api_key:
    missing.append("AZURE_OPENAI_API_KEY")
  if cfg.apim.subscription_key:
    if not cfg.apim.endpoint:
      missing.append("AZURE_APIM_OPENAI_ENDPOINT")
    if not cfg.apim.deployment:
      missing.append("AZURE_APIM_OPENAI_DEPLOYMENT")
  if not cfg.kucoin.api_key:
    missing.append("KUCOIN_API_KEY")
  if not cfg.kucoin.secret:
    missing.append("KUCOIN_API_SECRET")
  if not cfg.kucoin.passphrase:
    missing.append("KUCOIN_API_PASSPHRASE")
  if not cfg.trading.coins:
    missing.append("COINS (e.g., BTC-USDT)")

  if missing:
    raise ValueError(
      f"Missing required configuration: {', '.join(missing)}. Fill .env or environment variables."
    )

  invalid: list[str] = []
  if not (0.0 <= cfg.trading.min_confidence <= 1.0):
    invalid.append(f"MIN_CONFIDENCE={cfg.trading.min_confidence} (must be 0.0–1.0)")
  if not (0 < cfg.trading.max_leverage <= 125):
    invalid.append(f"MAX_LEVERAGE={cfg.trading.max_leverage} (must be >0 and <=125)")
  if cfg.trading.poll_interval_sec <= 0:
    invalid.append(f"POLL_INTERVAL_SEC={cfg.trading.poll_interval_sec} (must be >0)")
  if cfg.trading.max_position_usd <= 0:
    invalid.append(f"MAX_POSITION_USD={cfg.trading.max_position_usd} (must be >0)")
  if not (0 < cfg.trading.risk_per_trade_pct <= 1.0):
    invalid.append(f"RISK_PER_TRADE_PCT={cfg.trading.risk_per_trade_pct} (must be >0 and <=1.0)")
  if cfg.trading.flat_agent_cooldown_sec < 0 or cfg.trading.active_agent_cooldown_sec < 0:
    invalid.append("FLAT_AGENT_COOLDOWN_SEC and ACTIVE_AGENT_COOLDOWN_SEC must be >=0")
  if not (cfg.trading.flat_backoff_max_multiplier >= 1.0):
    invalid.append(
      f"FLAT_BACKOFF_MAX_MULTIPLIER={cfg.trading.flat_backoff_max_multiplier} (must be >=1.0)"
    )
  if cfg.trading.price_noise_multiplier < 0:
    invalid.append(f"PRICE_NOISE_MULTIPLIER={cfg.trading.price_noise_multiplier} (must be >=0)")
  if cfg.trading.price_trigger_max_multiplier < 1.0:
    invalid.append(f"PRICE_TRIGGER_MAX_MULTIPLIER={cfg.trading.price_trigger_max_multiplier} (must be >=1.0 so the ceiling never drops below the base trigger)")
  if cfg.edge.direction_min_trades < 1:
    invalid.append(f"EDGE_DIRECTION_MIN_TRADES={cfg.edge.direction_min_trades} (must be >=1)")
  if not (0.0 < cfg.edge.negative_expectancy_size_factor <= 1.0):
    invalid.append(
      f"EDGE_NEGATIVE_EXPECTANCY_SIZE_FACTOR={cfg.edge.negative_expectancy_size_factor} (must be >0 and <=1.0)"
    )
  if not (0.0 <= cfg.regime.relative_strength_min_confidence <= 1.0):
    invalid.append(f"RELATIVE_STRENGTH_MIN_CONFIDENCE={cfg.regime.relative_strength_min_confidence} (must be 0.0–1.0)")
  if not (0.0 < cfg.regime.relative_strength_size_factor <= 1.0):
    invalid.append(f"RELATIVE_STRENGTH_SIZE_FACTOR={cfg.regime.relative_strength_size_factor} (must be >0 and <=1.0)")
  if not (0.0 <= cfg.circuit_breaker.max_portfolio_heat_pct <= 100.0):
    invalid.append(f"CB_MAX_PORTFOLIO_HEAT_PCT={cfg.circuit_breaker.max_portfolio_heat_pct} (must be 0–100)")
  jev = cfg.jev
  if jev.mode not in JEV_MODES:
    invalid.append(f"JEV_MODE={jev.mode} (must be one of {', '.join(JEV_MODES)})")
  if jev.max_open_positions < 0 or jev.max_entries_per_day < 0:
    invalid.append("JEV_MAX_OPEN_POSITIONS and JEV_MAX_ENTRIES_PER_DAY must be >=0")
  if jev.max_symbols_per_run < 1:
    invalid.append(f"JEV_MAX_SYMBOLS_PER_RUN={jev.max_symbols_per_run} (must be >=1)")
  if not (0.0 < jev.timeout_sec <= 60.0):
    invalid.append(f"JEV_TIMEOUT_SEC={jev.timeout_sec} (must be >0 and <=60)")
  if not (0.0 < jev.risk_scale <= 1.0):
    invalid.append(f"JEV_RISK_SCALE={jev.risk_scale} (must be >0 and <=1.0 — it can only shrink Jev's risk)")
  judge = cfg.judge
  if judge.mode not in JUDGE_MODES:
    invalid.append(f"JUDGE_MODE={judge.mode} (must be one of {', '.join(JUDGE_MODES)})")
  if judge.backend not in JUDGE_BACKENDS or judge.control_backend not in JUDGE_BACKENDS:
    invalid.append(f"JUDGE_BACKEND / JUDGE_CONTROL_BACKEND must be one of {', '.join(JUDGE_BACKENDS)}")
  if judge.backend == "microsoft" and not (judge.endpoint and judge.model):
    invalid.append("JUDGE_BACKEND=microsoft needs JUDGE_ENDPOINT and JUDGE_MODEL (the Foundry deployment)")
  if judge.control_endpoint and not judge.control_model:
    invalid.append("JUDGE_CONTROL_ENDPOINT needs JUDGE_CONTROL_MODEL (the control deployment name)")
  if not (0.0 < judge.timeout_sec <= 30.0):
    invalid.append(f"JUDGE_TIMEOUT_SEC={judge.timeout_sec} (must be >0 and <=30)")
  if not (0.0 <= judge.triage_miss_budget < 1.0):
    invalid.append(f"JUDGE_TRIAGE_MISS_BUDGET={judge.triage_miss_budget} (must be 0 to <1)")
  if not (0.0 < judge.triage_explore_rate <= 1.0):
    invalid.append(f"JUDGE_TRIAGE_EXPLORE_RATE={judge.triage_explore_rate} (must be >0 and <=1)")
  if judge.triage_max_skip_min <= 0:
    invalid.append(f"JUDGE_TRIAGE_MAX_SKIP_MIN={judge.triage_max_skip_min} (must be >0)")
  if judge.triage_min_runs < 1 or judge.triage_min_useful < 1:
    invalid.append("JUDGE_TRIAGE_MIN_RUNS and JUDGE_TRIAGE_MIN_USEFUL must be >=1")
  hc = cfg.hedged_carry
  if hc.mode not in HEDGED_CARRY_MODES:
    invalid.append(f"HEDGED_CARRY_MODE={hc.mode} (must be one of {', '.join(HEDGED_CARRY_MODES)})")
  if not (1.0 <= hc.scan_min < 60.0):
    invalid.append(f"HEDGED_CARRY_SCAN_MIN={hc.scan_min} (must be >=1 and <60: under the shortest funding interval)")
  if hc.payments_to_cover <= 0:
    invalid.append(f"HEDGED_CARRY_PAYMENTS_TO_COVER={hc.payments_to_cover} (must be >0)")
  if hc.notional_usdt <= 0:
    invalid.append(f"HEDGED_CARRY_NOTIONAL_USDT={hc.notional_usdt} (must be >0)")
  if hc.max_open < 1:
    invalid.append(f"HEDGED_CARRY_MAX_OPEN={hc.max_open} (must be >=1)")
  if hc.live_min_n < 2 or hc.live_min_t <= 0:
    invalid.append("HEDGED_CARRY_LIVE_MIN_N must be >=2 and HEDGED_CARRY_LIVE_MIN_T >0")

  if invalid:
    raise ValueError(
      f"Invalid configuration values: {', '.join(invalid)}."
    )
