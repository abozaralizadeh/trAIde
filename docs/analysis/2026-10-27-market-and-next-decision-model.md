# Oct 27: the market, what the bot did in it, and what to try after Jev

Data: `.agent_memory.json` and `traide.log` copied from the VM on Oct 27 (log covers Oct 24 21:27 to Oct 27 13:27).
Every number below was computed on a copy with the bot's own functions (`signal_edge_stats` with the live
holding-time weights, `gate_scoreboard_from_store`, `jev.dual_run_report`), costs at the live probe cost (0.18% round trip).

## 1. The market

What the outside world says (late October 2026):

- BTC slipped back under $80k on Oct 26 (about $79.5k). ETH around $2,300. Alts fell harder than BTC and BTC dominance climbed to about 60%.
- US spot BTC ETFs had about $635M of net outflows on Oct 22, the biggest day since June.
- The selling is tied to the AI-stock sell-off spreading into crypto (QCP Capital). Fear and greed sits at 43 to 50, neutral with a cautious lean.

What our own market-state readings say (hourly, over the screener's ~59 coins):

| Day | BTC range | Breadth (share of coins up 24h) | Basket median 24h | BTC daily ADX | BTC daily bias |
|---|---|---|---|---|---|
| Oct 7 | | 0.12 | −4.8% | 47 | bullish |
| Oct 13 | | 0.23 | −3.0% | 35 | bullish |
| Oct 16 | | 0.74 | +2.8% | 29 | bullish |
| Oct 18 | 80.9k to 81.6k | 0.15 | −2.5% | 25 | bullish |
| Oct 19 | 81.8k to 82.4k | 0.75 | +1.7% | 23 | bearish |
| Oct 21 | 82.7k to 84.7k | 0.82 | +3.0% | 20 | bearish |
| Oct 22 | 81.6k to 84.3k | 0.36 | −1.6% | 19 | bullish |
| Oct 24 | 80.1k to 80.9k | 0.24 | −3.1% | 17 | bearish |
| Oct 27 | 80.1k to 80.3k | 0.35 | −0.7% | 19 | bearish |

In plain words: the September trend is gone (ADX fell from 47 to 17), and what's left is a slow bleed with big
swings both ways. The alt basket moves ±3% in a day and reverses the next. The BTC daily bias flipped four times
between Oct 18 and Oct 23.

## 2. What the bot did in it

- Flat almost the whole week. Three trades since Oct 18, all fade shorts: WLD +0.31R, XMR −0.95R, QNT −0.97R.
- About 162 agent runs a day on Oct 25 and Oct 26, and one order across both days (QNT). 33 of those runs a day were forced Research handoffs ("no trade for 4 flat-book runs"), which get two agents' turn budget.

Luna's direction calls, net of cost, per playbook and side (de-overlapped, each family at its own holding mix):

| Playbook / side | All retained (since Sep 2) | Since Oct 13 | Since Oct 20 |
|---|---|---|---|
| continuation short | n 97, −0.61%, t −2.3 | n 97, −0.61%, t −2.3 | n 72, −0.68%, t −2.0 |
| continuation long | n 77, −0.25%, t −1.0 | n 18, −0.49% | n 1 |
| fade_extreme short | n 63, +0.96%, t 1.4 | n 22, +0.36%, t 0.3 | n 7, −0.37% |
| funding_carry long | n 50, +1.62%, t 1.4 | n 6 | 0 |
| funding_carry short | n 30, +2.40%, t 0.9 | n 6 | n 3 |
| breakout long | n 38, +0.07%, t 0.2 | n 2 | n 2 |

The model kept calling trend shorts after drops, and price bounced: −0.68% per call since Oct 20. That's what a
no-trend tape does to a trend playbook. The code already benches continuation shorts (t below 1, zero stake),
so those were refused calls that got measured, not trades. The playbooks that paid in early October (fade shorts,
carry) have gone quiet: too few calls to say anything.

## 3. Did the gates help or hurt?

- **Correlation gate** (no alt longs while BTC's daily is bearish) refused 73 funding-carry longs and 16
  continuation longs since Oct 13. Four hours later those carry longs were down 1.59% per call on average,
  funding credit included (raw mean, repeats counted). The gate saved money. Leave it alone.
- **Confidence floor** refused 83 continuation shorts. Four hours later: +0.32% raw, about +0.14% after cost. Noise.
- The gate scoreboard reads "not demonstrated" for every gate. Nothing there to act on.

## 4. What I changed and what I left alone

Changed:

- **Jev is archived** (`JEV_MODE=archived`). See section 6.
- **A pass where every call fails is now an error.** Oct 22 to 27, TypeSafe answered 402 (no credits) on every
  call while Jev's status read "ok", because only an exception out of the whole pass counted as a failure. Those
  error rows also pushed every real answer out of the 400-row answer log. Now the status reads `error` with the
  shared reason, there's one WARNING per outage, and a dead pass isn't written to the log. This matters for any
  next decision-model experiment too, since it runs through the same pass code.

Left alone, on purpose:

- No gate, prompt or threshold change. The evidence says the bot is right to stand aside in this tape, and the one
  clear signal (trend shorts lose in a no-trend market) is already handled by the stand-aside. A "low ADX means no
  trend trades" rule would be a hardcoded veto on the model's opportunity call, tuned on one regime. It would
  also slow the re-entry when the next rally starts, which is already the known weak spot (Oct 9 note: the benched
  trend playbook takes 18 to 34h of a new rally to re-open).

## 5. The cost problem

On Oct 25 and Oct 26 the trading agent used about 59M input tokens a day (a third of them cached) and about 0.9M
output tokens on gpt-6-luna. At the list prices third-party sites quote ($0.10 per M input, $0.01 cached, $0.50
output; I couldn't load OpenAI's own pricing page, and Azure's may differ) that's roughly $4.50 a day, about $135 a
month. The account is about $73 and made about −1.4% over the last four weeks.

Almost every run ends without an order (one order from about 327 runs on Oct 25 and 26), and one run in five is a forced Research handoff. If that bill is real money,
the thinking costs more per day than the trading has ever made in a month. This is the strongest reason to pick
the next experiment the way section 7 suggests.

## 6. Jev, the final record

Archived over its own window, Sep 30 15:38 to Oct 22 10:29 UTC (22 days). Luna is judged over the same window.

| | Jev (jev-1.14.0) | Luna (gpt-6-luna) |
|---|---|---|
| Calls | 424 | 343 |
| Net per call after cost, 1h | −0.18% (t −1.9) | −0.24% (t −1.8) |
| Net per call after cost, 4h | −0.48% (t −2.0) | −0.02% (t −0.1) |
| Right direction, 4h | 48% | 50% |
| Calls at confidence 0.6 to 0.7 that went the right way (1h) | 75% (n 20) | 51% (n 119) |
| Calls at confidence 0.8+ that went the right way (1h) | 41% (n 321) | 50% (n 2) |
| Real trades | 17, 10 won | 52, 28 won |
| Average per trade | −0.15R | −0.05R |
| Effect on the account | −1.32% | −1.37% |

Why it's a fail and not "unproven": its calls lost money at both horizons with |t| near 2, its confidence ran
backwards (the more sure it was, the worse it did), and per trade it lost three times what Luna did. Then the
prepaid credits ran out and it went quiet without anyone noticing for five days.

What it taught us: a fast classifier reading the same labels as the LLM didn't find an edge the LLM couldn't
find, and its stated confidence can't be trusted without a calibration check on our own outcomes.

Lost in the outage: the answer log (outcomes, agreement with Luna, latency, option-order spread) was overwritten
by 402 rows before the fix. The Oct 18 snapshot of those numbers is in `docs/story/jev/src/chart-data.json`.

## 7. The next experiment: Microsoft-Decision-1 or the gpt-6-luna Decisions API?

Both are "decision models": you send a state and typed questions, you get probabilities back, no text.

| | Microsoft-Decision-1 | OpenAI Decisions API (gpt-6-luna) |
|---|---|---|
| Released | Oct 9 (GA in Foundry) | Oct 6 beta, GA Oct 22 (also in Foundry) |
| Endpoint on Azure | `<foundry>/providers/microsoft/v1/systemone` | `<resource>/openai/v1/decisions` |
| Request shape | `state` + named `questions` (`noul` / `choice` / `score`, `criteria`). Same shape as TypeSafe's System One | `input` (text, messages, images, JSON) + `questions` array (`predicate` / `choice` / `score`), up to 400 |
| Base model | Post-trained Qwen3.5-9B. Independent of Luna | gpt-6-luna. Same model as our trader |
| Inputs | Text or JSON only, 32k context | Text, JSON, images (up to 128 per call), messages |
| Price per M input (output free) | $0.042 | $0.10 ($0.01 cached) |
| Latency (vendor claims) | 85 ms p50 in Foundry | "up to 10x faster than Responses", ~300 ms on Microsoft's table |
| Microsoft's own table (36 benchmarks) | 83.5% accuracy, calibration 92.2 | 79.4% accuracy, calibration 89.9 |
| Option-order sensitivity | Microsoft claims 0 flips on shuffled options | Not documented |
| Billing | Azure subscription, no prepaid credit cliff | Azure subscription (same bill as the trader) |
| What we'd need | Deploy it in Foundry; small transport adapter in `jev.py` (the question builders already speak its shape) | A gpt-6-luna deployment in a region that has it (not East US 2); `openai>=3.26.0` (we pin 3.16.2) |

All benchmark numbers are Microsoft's own and unverified. Jev scored 82.3% / 93.7 on the same table.

**My pick: the gpt-6-luna Decisions API, used as a cheap judge inside Luna's loop, not as a third trader.**

The reasons:

1. Jev already answered "can a second classifier trade from our labels?" The answer was no. Microsoft-Decision-1 is
   the same idea on a different model, down to the `/systemone` path. I'd expect the same result. It's the right
   tool only if you want to confirm the approach failed and not Jev itself, and it's cheap enough to run as a
   control (below).
2. The biggest leak right now is cost (section 5), not missed trades. A decision call on Luna's own model costs a
   fraction of a cent. A full agent run costs about three cents.
3. Same model as the trader means every answer can be scored against what the full agent did next, a free label
   that arrives in minutes.
4. It reads chart images. That's a genuinely different input from the labels Jev read, which is the only way a
   second opinion can add information.

When Microsoft-Decision-1 is the better pick: you want an independent model (not Luna checking Luna), the lowest
price per token, or a Jev replacement with almost no code.

**The experiment (shadow, report-only, nothing it says can move money at first):**

- **A. Run triage.** Before each agent run, ask the Decisions API "will a full run on this book place an order?"
  (predicate) and "which triggered coin is most worth a look?" (choice). Never skip a run in this phase, only
  record the answer. Score it against what the run did. If it would have skipped 70%+ of runs while missing at
  most 1 order in 10, skipping low-probability runs becomes an owner decision, with a minimum cadence kept so
  probes keep flowing (the Sep 26 starvation lesson).
- **B. Call judge.** For each Luna direction call, ask "is this call in profit after cost 4 hours from now?" and
  score the probability against the settled forward return, next to Luna's own stated confidence (uninformative
  today: 44% right way at 0.7 to 0.8 vs 51% at 0.6 to 0.7). If it ranks calls better, it becomes evidence for
  sizing through the existing stake rules. It never becomes a veto.
- **C. Control (optional).** Send the same questions, as text, to Microsoft-Decision-1. It tells us whether a
  different model reads the same state any better, for about $0.30 a day.

Cost of A and B: about 165 runs × ~6k tokens plus ~20 calls × ~6k tokens, roughly 1.1M input tokens a day, about
$0.11 a day.

**Decisions for you:** answered the same day. Both A and B, built as a helper for Luna (section 8). The archive
deploys itself, no `.env` edit needed.

## 8. What got built (Oct 27)

All three parts are in `src/judge.py`, default `JUDGE_MODE=shadow`: it records and reports, it moves no money. The
Jev write-up (`docs/analysis/2026-09-30-jev-best-practices.md`) shaped every question: labels not floats, every
choice asked in all cyclic orders and averaged, mirrored predicates, a real "flat" option, wording hashed into a
build stamp.

Two things changed from the plan above, on purpose:

- **B asks a blind question.** Instead of "is this call in profit?", the judge reads the coin's state plus three
  candle charts drawn by our own code (15m, 1h, 4h, no text on them) and answers up / down / flat at the call's own
  horizon (the playbook hold, else the family's heaviest scoring horizon). It never sees Luna's side, confidence or
  thesis. Jev's agreement with Luna was mostly echo; a judge that can't see the call can't echo it. The request is
  byte-identical for a buy and a sell (a test pins it). Its score per call is P(Luna's direction) minus P(the
  other one).
- **A dropped the "which coin" choice.** The full run reads every coin anyway, so a pick had nothing to drive.
  Triage is one mirrored predicate: "will this run make a call?" and "will it stay flat?".

How it can touch money in live mode, and nothing more:

- **Sizing (B):** only a shrink. Once the judge's own record is informative (within-day rank t >= 2 on 20+ calls)
  AND its low band has lost (20+ calls, net <= 0, t <= -1), a call in that low band is sized at the explore floor
  (0.4x). It joins the worse-of `min()` with the quality and family factors. It never raises size and never
  refuses an order.
- **Triage (A):** only on quiet runs (flat book, nothing pending, no forced research, no fills, no notes). It arms
  after 200 labelled runs with 30 that made a call, and picks the highest skip threshold that would have missed at
  most 10% of useful runs. One in four would-be skips still runs (and is weighted 4x, so skipping doesn't bias the
  record), and no skip streak lasts past 60 minutes. A skipped run doesn't count as an unproductive run.
- **Control (C):** Microsoft-Decision-1 gets the same questions as text when `JUDGE_CONTROL_ENDPOINT` and
  `JUDGE_CONTROL_MODEL` are set. Report-only, always.

Nothing from the judge reaches the trading prompt. A failed call is skipped with one WARNING per outage.

Where you see it: the dashboard's "Second opinion" panel, the Supervisor's `get_judge_report`, and an hourly
`JUDGE:` log line.

The archive: `setup_service.sh` switches the server `.env` to `JEV_MODE=archived` once (backup `.env.bak-*`,
marker comment, `SKIP_JEV_ARCHIVE=1` to skip). It then runs `scripts/judge_smoke.py`, which sends one call and
prints ok or the reason. It never blocks the deploy.

**Still yours to decide:**

1. If the smoke check says 404, the gpt-6-luna deployment's region doesn't serve `/decisions` (East US 2 doesn't).
   Point `JUDGE_ENDPOINT`, `JUDGE_API_KEY` and `JUDGE_MODEL` at a deployment that does.
2. The control needs Microsoft-Decision-1 deployed in Foundry, then `JUDGE_CONTROL_ENDPOINT` and
   `JUDGE_CONTROL_MODEL` (and `JUDGE_CONTROL_API_KEY` if it isn't the same key).
3. `JUDGE_MODE=live` once the panel says "informative" and the triage line says "armed". Not before.

## Sources

- [KuCoin daily market report, Oct 26](https://www.kucoin.com/news/articles/crypto-daily-market-report-october-26-2026)
- [Pintu: Bitcoin falls below $80K, Oct 26](https://pintu.co.id/en/academy/post/crypto-market-analysis-today-october-26-2026)
- [Koin Bülteni market overview, Oct 24](https://koinbulteni.com/en/bitcoin-and-altcoins-market-overview-october-24-2026-290868.html)
- [Bitcoin Foundation: dominance hits 60%](https://bitcoinfoundation.org/news/bitcoin/bitcoin-dominance-hits-60-as-crypto-sell-off-hammers-altcoins/)
- [Coinstats: ETF outflows](https://coinstats.app/ai/a/latest-news-for-bitcoin)
- [Microsoft Learn: Deploy and use Microsoft-Decision-1](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision)
- [Microsoft Learn: Use the Azure OpenAI Decisions API](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/decisions)
- [OpenAI: Decisions guide](https://developers.openai.com/api/docs/guides/decisions)
- [eesel: Microsoft-Decision-1 explained](https://www.eesel.ai/blog/microsoft-decision-1)
- [Help Net Security: Microsoft-Decision-1](https://www.helpnetsecurity.com/2026/10/12/microsoft-decision-1-model/)
- [GIGAZINE: Microsoft-Decision-1, a decision model similar to Jev](https://gigazine.net/gsc_news/en/20261013-microsoft-decision-1/)
- [eesel: GPT-6 Luna pricing](https://www.eesel.ai/blog/gpt-6-luna-pricing)
