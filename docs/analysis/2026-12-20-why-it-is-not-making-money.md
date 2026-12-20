# Why trAIde isn't making money (Dec 20, 2026)

Short version: the bot isn't broken. On its own record, no directional playbook has an edge that survives a stop, and the stand-aside is right to keep it out. The one real defect was the prompt telling the model that an unhedged funding carry "does not require your direction call to be right". That claim is false and it's fixed. Everything below uses % of account and R only.

## What happened

| Month | Closes | R | % of account |
|---|---|---|---|
| Sep 2026 | 94 | +12.3 | -0.27 (only 13 sized) |
| Oct 2026 | 70 | -6.3 | -3.05 |
| Nov 2026 | 28 | -2.2 | -1.02 |
| Dec 2026 (to the 20th) | 5 | -1.9 | -0.93 |

All the profit came from the Sep 16-25 alt rally. Since Sep 26 there were 116 closes, -12.0R, -5.3% of the account. Win rate is about 54%, the average win is +0.55R and the average loss is -0.85R, so it needs about 61% to break even. Fees are small at about 0.04R a trade, so cost is not the leak.

## Where the edge isn't

918 retained calls (Sep 2 to Dec 20), each scored from the price at the call on 1h FUTURES bars, net of 0.14% cost, no stop:

| Family:side | n | 4h | 24h | 72h |
|---|---|---|---|---|
| continuation short | 170 | -0.61% (t -1.9) | -0.90% | -0.08% |
| continuation long | 150 | -0.80% (t -3.5) | -2.90% (t -5.1) | -6.16% (t -8.2) |
| funding_carry long | 152 | -1.43% (t -3.4) | -4.26% | -10.37% (t -6.5) |
| funding_carry short | 149 | -0.15% | -1.24% | +3.74% (t 2.0) |
| fade_extreme short | 131 | +0.68% (t 1.6) | +1.97% (t 3.0) | +2.75% (t 2.2) |
| breakout long | 55 | -0.04% | +0.15% | -3.48% |
| a plain 20-day trend rule, same coins and times | 915 | -0.49% (t -3.4) | -0.62% | -2.36% (t -4.5) |

The model's calls WITH the 20-day trend lost -3.74% at 72h (t -6.3), and its calls AGAINST it were flat. So moving to daily trend following isn't supported by this window. The research says trend following works mostly in bull markets, and this wasn't one.

### Fade shorts: right calls, but the stop kills them

With one call per coin per day (78 independent calls), fade shorts made +0.9% at 4h, +2.5% at 24h (t 2.6) and +5.2% at 72h (t 3.2), positive in Sep, Oct and Nov. With the stop the model planned (median 4% away), 24h drops to 0.0%: 33 of 57 got stopped, and 17 of those would have ended in profit.

In R (risk-based sizing, so a wider stop means a smaller position), every stop width (1x to 3x the planned one), hold (4h to 48h), with or without the target, wick or close-based stop with a disaster stop at 3x, landed between -0.12R and +0.12R, t under 1. October carried every positive cell. The pops that keep going cost a full -1R each, and that eats the reversion. A short with no stop isn't allowed (survival), and sizing one small enough to survive a 2x pop makes it worthless. So fades were NOT widened or held longer.

### Carry: unhedged, the price swamps the transfer

Carry longs collected +0.37% of funding per 4h and still lost -1.13% net per call at 4h. A survivorship-free study of 1.73M settlements on 670 contracts found the same thing: holding across a funding timestamp lost 9.6-23.7bp per settlement after taker fees, and since 2024 the PAYING side has tended to win on price over 1-8h. Funding is extreme because one side is winning and still willing to pay.

The hedged version (long spot + short perp) was replayed on 45 days of real KuCoin settlements across 152 perps that have a spot pair (and over 300k USDT of daily turnover). Entering when the last settled rate was at least 0.1% and exiting when it turned negative, priced with real perp and spot closes, it made +0.32% of notional per trade at 0.32% cost (t 1.3) and +0.12% with slippage (t 0.5). Funding spikes fade within a settlement or two, and one trade lost 11% when the legs came apart. At this account size that's cents a trade, so it wasn't built.

## What the research says

These sources were gathered by a research pass on Dec 20. The GitHub studies are not peer-reviewed.

- **Hedged carry works but is small and regime-bound.** BTC/ETH Sharpe 1.8-2.5 from 2020 to Mar 2024 at low fees, mostly from basis convergence (He, Manela, Ross & von Wachter, arxiv 2212.06888). It was about 4% in 2025, with 79-82% of P&L earned before 2022 (zwmjj/funding-rate-arb). Retail KuCoin pays 0.10-0.30% per spot leg.
- **Time-series momentum works daily to weekly, not intraday.** Zarattini, Pagani & Barbon 2025 report net Sharpe above 1.5 on daily signals across the top 20 coins. An hourly BTC momentum rule went from +31% gross to -46%/yr net (arxiv 2606.00060).
- **LLM trading agents don't beat baselines.** In a crypto benchmark with fees, none of 8 LLM/agent methods were positive in 2025 and live alpha was negative (arxiv 2609.34510). Across 91 runs of 6 models on stocks there was no alpha, and 78% of returns were market exposure (arxiv 2611.19530).
- **Intraday mean reversion is real but tiny.** The gross edge is 0.46bp median per trade on 15m bars and gone by 4h (arxiv 2608.21888).

## What changed

- The prompt's FUNDING CARRY block, the `fundingSetup` note (`regime.funding_carry_setup`) and the order tool's `funding_carry` description now say plainly that an unhedged carry is a DIRECTIONAL trade. It needs a direction case of its own (the crowded side actually starting to unwind), and the funding only adds to a call that is right. `tests/test_prompt_honesty.py::TestFundingCarryIsDirectional` pins it.
- Nothing else. No gate, stop, hold or size was retuned, because none of the variants above survived on more than one month.

## What would actually make money

There's no evidence-backed change inside the directional design. Ranked options:

1. **Hedged cash-and-carry on Class A spot pairs**, run in shadow first (virtual pairs at live bid/ask, actual settled funding, four legs of fees), going live only once its own record is at t >= 2. It's the only edge with multi-year evidence that doesn't need a prediction. It's worth a few % a year in a quiet market and more when alts are hot. In dollars it's small at this account size.
2. **Keep the stand-aside as the referee.** It already zero-stakes continuation, carry and range_edge on their own records, and it will re-open a family the moment its calls start paying. Quiet weeks are the system working.
3. **Re-test a daily trend family after a real bull phase.** The 20-day rule lost here, but it's the best-documented directional edge.

## Update, same day: the hedged carry runs on paper

Option 1 is built as a shadow (`src/hedged_carry.py`, `HEDGED_CARRY_MODE=shadow`). It never places an order. Every 15 minutes it reads three public lists, opens virtual spot+perp pairs at the spot ask and perp bid, closes them at the spot bid and perp ask, charges four taker fees at the exchange's own rates and credits funding only from the settled history. Results go to the dashboard (`hedgedCarry`), the Supervisor and an hourly log line, never to the trading agent.

The first live scan corrected the replay above. The replay charged a fee-only 0.32% round trip. On the live books the coins paying extreme funding were thin: round trips of 2-12% once both spreads are paid (EDU's perp 6.6% wide, 2Z's 7.6%, checked on the depth-20 book, not just the ticker). Out of 448 priced pairs none paid its round trip within 3 settlements; the nearest was about 4. Liquid coins had tight books but ordinary funding (BTC about 0.03% per 8h against a 0.32% round trip, about 11 settlements, and its lot doesn't fit a 25 USDT pair anyway).

The candidates were also thin at the very top, so the shadow reads the depth-20 books for a few of them each scan and fills at the average price of walking them (the first such scan opened ESIM and DEEP that way, at round trips of 2.9% and 1.9%, and turned two others down because walking cost too much). So the shadow's bar is wide (10 settlements) and every pair stores its cover ratio. Its bands will show which range pays, and that's where a live bar would come from. Expect most pairs to open well under water: the spread is paid on day one and the funding has to earn it back. `liveReview.ready` turns true at t >= 2 on >= 20 closed pairs, and it's a flag for a review, not a switch.

## How to reproduce

The scripts used are in the session scratchpad (not committed): `pull_funding.py` (45 days of settled funding), `sim_carry.py` / `basis.py` (hedged carry with real prices), `longer.py` (calls at 4h/24h/72h vs the 20-day rule), and `fade.py`, `sweep.py`, `closestop.py` (short calls de-overlapped, replayed with stops). Futures klines are `[ts, open, high, low, close]`, and each script asserts that high is the row max.
