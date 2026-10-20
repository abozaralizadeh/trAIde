"""Charts for the Jev dual-run Medium post (Oct 18 2026).

Input: chart-data.json (frozen from a copy of .agent_memory.json by analyze.py / report.py — ratios, %, R and
counts only, the same disclosure as the public dashboard). Run:

  uv run --with matplotlib python docs/story/jev/src/charts.py
"""
import datetime as dt
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
D = json.load(open(os.path.join(HERE, "chart-data.json")))

JEV, LLM = "#3987e5", "#d95926"          # the dashboard's validated identity hues (--jev / --llm)
INK, MUTED, GRID, FAINT = "#111827", "#6b7280", "#e5e7eb", "#9ca3af"
plt.rcParams.update({
  "font.family": ["Helvetica Neue", "Arial Unicode MS"], "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK,
  "axes.edgecolor": FAINT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
  "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
  "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})
SOURCE = "Source: trAIde's own record, Sep 30 – Oct 17 2026 · github.com/abozaralizadeh/trAIde"


def frame(title, subtitle, h=4.3, w=7.0):
  fig = plt.figure(figsize=(w, h))
  fig.text(0.04, 0.955, title, fontsize=14.5, fontweight="bold", va="top")
  fig.text(0.04, 0.885, subtitle, fontsize=10, color=MUTED, va="top")
  return fig


def finish(fig, name, note=SOURCE):
  fig.text(0.04, 0.025, note, fontsize=7.5, color=FAINT)
  fig.savefig(os.path.join(OUT, name), facecolor="white")
  plt.close(fig)
  print(name)


def legend_marks(ax, items, loc="upper left"):
  from matplotlib.lines import Line2D
  ax.legend(handles=[Line2D([0], [0], marker="s", color="w", markerfacecolor=c, markersize=9, label=l)
                     for l, c in items], loc=loc, frameon=False, fontsize=9.5)


# 1 — the architecture: two traders, one order path ---------------------------------------------------------
def architecture():
  fig = plt.figure(figsize=(7.0, 4.6))
  ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")

  def box(x, y, w, h, title, lines, edge, fill="#ffffff", tcolor=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6", fc=fill, ec=edge, lw=1.4))
    ax.text(x + 1.6, y + h - 2.0, title, fontsize=10.5, fontweight="bold", va="top", color=tcolor)
    for i, line in enumerate(lines):
      ax.text(x + 1.6, y + h - 6.2 - i * 3.5, line, fontsize=8.6, va="top", color=MUTED)

  def arrow(x0, y0, x1, y1, color=FAINT):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3))

  ax.text(3, 63.5, "Two traders, one account, one order path", fontsize=14.5, fontweight="bold", va="top")
  ax.text(3, 58.6, "The model owns opportunity. Code owns survival, for both traders.", fontsize=10, color=MUTED, va="top")

  box(3, 37, 26, 16, "Market analysis (code)", ["candles · indicators", "funding · market state", "one coin at a time"], FAINT)
  box(34.5, 42.5, 31, 13, "Luna  (gpt-6-luna)", ["reasoning LLM agent, tools,", "news, research · ~325k tokens/run"], LLM)
  box(34.5, 26.5, 31, 13, "Jev  (jev-1.13.0)", ["classifier: labels in, probabilities", "out · ~0.3 s, ~4.7k tokens/coin"], JEV)
  arrow(29.6, 47, 33.9, 49); arrow(29.6, 42, 33.9, 33)

  box(71, 24, 26, 31, "ONE order path (code)", ["same gates for both", "stand-aside per trader", "  (t < 1 → zero stake)", "risk cap per trade",
                                               "code-built stop + target", "circuit breakers", "one owner per coin"], INK, fill="#f9fafb")
  arrow(66.1, 49, 70.4, 44); arrow(66.1, 33, 70.4, 35)

  box(71, 5, 26, 12, "KuCoin futures", ["one small real account"], FAINT)
  arrow(84, 23.4, 84, 17.8, INK)

  box(3, 3.5, 61, 17, "Two separate scoreboards", ["every call scored 15 min / 1 h / 4 h later, net of fees", "own probes · own gate log · own holding times · own daily cap",
                                                  "public dashboard: %, R and counts only, never balances"], FAINT)
  arrow(73, 23.4, 64.6, 19.5)
  fig.savefig(os.path.join(OUT, "01-architecture.png"), facecolor="white"); plt.close(fig); print("01-architecture.png")


# 2 — option order moves the answer ----------------------------------------------------------------------------
def order_spread():
  sp = D["spreads"]; n = len(sp); big = sum(v >= 0.1 for v in sp) / n
  fig = frame("Same question, options reordered: different answer",
              f"How far Jev's probabilities moved when only the option ORDER changed · {n} answers, Oct 17")
  ax = fig.add_axes([0.09, 0.17, 0.87, 0.6])
  bins = [i / 100 for i in range(0, 22, 2)]
  _, edges, patches = ax.hist(sp, bins=bins, color=JEV, edgecolor="white", linewidth=1.2)
  for p, lo in zip(patches, edges[:-1]):
    if lo < 0.1:
      p.set_facecolor("#a9c8f2")
  ax.axvline(0.1, color=INK, lw=1, ls="--")
  ax.text(0.103, ax.get_ylim()[1] * 0.92, f"{big:.0%} of answers moved by 0.10 or more\n→ every money question is asked in all\n   orders at once and averaged",
          fontsize=9.5, va="top")
  ax.set_xlabel("widest move of any option's probability across the cyclic orderings")
  ax.set_ylabel("answers")
  finish(fig, "02-option-order.png")


# 3 — an echo, not a second opinion ---------------------------------------------------------------------------
def echo():
  ag = D["agreement"]; a, d = ag["agree"], ag["disagree"]; tot = a + d
  fig = frame("An echo, not a second opinion",
              f"Jev's calls where Luna called the same coin within 30 minutes: {tot} pairs, {a / tot:.0%} picked the same side")
  ax = fig.add_axes([0.04, 0.16, 0.5, 0.64]); ax.axis("off"); ax.set_aspect("equal")
  cols, rows = 13, 9
  for i in range(tot):
    r, c = divmod(i, cols)
    ax.add_patch(FancyBboxPatch((c, rows - 1 - r), 0.78, 0.78, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=JEV if i < a else LLM, ec="none"))
  ax.set_xlim(-0.2, cols); ax.set_ylim(-0.2, rows)
  fig.text(0.6, 0.72, f"{a}", fontsize=30, fontweight="bold", color=JEV)
  fig.text(0.6, 0.655, "same side as Luna", fontsize=10, color=MUTED)
  fig.text(0.6, 0.53, f"{d}", fontsize=30, fontweight="bold", color=LLM)
  fig.text(0.6, 0.465, "opposite side", fontsize=10, color=MUTED)
  fig.text(0.6, 0.36, f"When they agreed, the call was right\n{ag['agreedRight240']:.0%} of the time 4 hours later\n(average {ag['agreedMean240']:+.2f}% before fees, {ag['n']} calls).",
           fontsize=10, va="top")
  fig.text(0.6, 0.19, "Same inputs → the same mistakes.", fontsize=10, fontweight="bold", va="top")
  finish(fig, "03-echo.png")


# 4 — confidence ran backwards -----------------------------------------------------------------------------------
def confidence():
  fig = frame("The surer Jev was, the more often it was wrong",
              "Share of calls that went the right way 4 hours later, by stated confidence (one call per coin per window)")
  ax = fig.add_axes([0.09, 0.2, 0.87, 0.57])
  bands = ["< 0.70", "0.70–0.80", "0.80–0.90", "0.90–0.95", "0.95–1.00"]
  w = 0.38
  for k, (name, color, dx) in enumerate((("llm", LLM, -w / 2), ("jev", JEV, w / 2))):
    rows = D["calib"][name]["240"]["rows"]
    for i, row in enumerate(rows):
      if not row["n"]:
        if name == "llm":
          ax.text(i + dx, 0.015, "never\nthat sure", ha="center", va="bottom", fontsize=7.5, color=FAINT)
        continue
      ax.bar(i + dx, row["right"], w, color=color)
      ax.text(i + dx, row["right"] + 0.012, f"{row['right']:.0%}", ha="center", fontsize=8.5, color=INK)
      ax.text(i + dx, -0.06, f"n={row['n']}", ha="center", fontsize=7.2, color=FAINT)
  ax.axhline(0.5, color=INK, lw=1, ls="--"); ax.text(2.78, 0.508, "coin flip", fontsize=8, color=INK, ha="left", va="bottom")
  ax.set_xticks(range(5)); ax.set_xticklabels(bands); ax.tick_params(axis="x", pad=14)
  ax.set_ylim(0, 0.68); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
  ax.set_xlabel("stated confidence")
  legend_marks(ax, [("Luna (gpt-6-luna)", LLM), ("Jev (jev-1.13.0)", JEV)], loc="upper right")
  c = D["calib"]["jev"]["240"]
  ax.text(-0.45, 0.655, f"Jev: rank correlation {c['rho']:+.2f}, t = {c['t']:+.1f} ({c['n']} calls) · {D['confShare95']['jev']:.0%} of its calls said ≥ 0.95",
          fontsize=8.6, color=MUTED, va="top")
  finish(fig, "04-confidence.png")


# 5 — call quality by horizon -----------------------------------------------------------------------------------
def call_quality():
  fig = frame("Call quality: what each call was worth after fees",
              f"Average move in the call's direction minus ~{D['costPct']:.2f}% round-trip cost; bars ±1 standard error")
  ax = fig.add_axes([0.1, 0.17, 0.86, 0.6])
  hs = ["15m", "60m", "240m"]; labels = ["15 minutes", "1 hour", "4 hours"]; w = 0.36
  for name, color, dx in (("llm", LLM, -w / 2), ("jev", JEV, w / 2)):
    bh = D["traders"][name]["byHorizon"]
    for i, h in enumerate(hs):
      v = bh[h]; net = v["netPct"]; se = abs(net / v["t"]) if v["t"] else 0.0
      ax.bar(i + dx, net, w, color=color, yerr=se, error_kw=dict(ecolor=FAINT, lw=1, capsize=3))
      ax.text(i + dx, (min(net - se, 0) - 0.05), f"{net:+.2f}%\nt {v['t']:+.1f}\nn={v['n']}", ha="center", va="top", fontsize=7.6, color=MUTED)
  ax.axhline(0, color=INK, lw=0.9)
  ax.set_xticks(range(3)); ax.set_xticklabels(labels); ax.set_ylim(-0.95, 0.35)
  ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0%" if abs(v) < 1e-9 else f"{v:+.1f}%"))
  legend_marks(ax, [("Luna", LLM), ("Jev", JEV)], loc="upper right")
  finish(fig, "05-call-quality.png")


# 6 — the playbook mattered more than the model ------------------------------------------------------------------
def playbooks():
  keys = [("continuation:long", "trend long"), ("continuation:short", "trend short"), ("funding_carry:long", "funding carry long"),
          ("fade_extreme:short", "fade the extreme (short)")]
  fig = frame("The playbook mattered more than the model",
              f"Average move after 4 hours, in the call's direction, after ~{D['costPct']:.2f}% fees · labels show calls (n) and share right")
  ax = fig.add_axes([0.3, 0.12, 0.66, 0.68])
  w = 0.38
  for name, color, dy in (("llm", LLM, w / 2), ("jev", JEV, -w / 2)):
    fam = D["fam"][name]["240"]
    for i, (k, _) in enumerate(keys):
      n, mean, right = fam[k]; net = mean - D["costPct"]
      y = len(keys) - 1 - i + dy
      ax.barh(y, net, w, color=color)
      ax.text(net + (0.04 if net >= 0 else -0.04), y, f"{net:+.2f}%  (n={n}, {right:.0%})", va="center",
              ha="left" if net >= 0 else "right", fontsize=8, color=MUTED)
  ax.axvline(0, color=INK, lw=0.9)
  ax.set_yticks(range(len(keys))); ax.set_yticklabels([lbl for _, lbl in reversed(keys)], fontsize=9.5)
  ax.set_xlim(-1.8, 2.0); ax.grid(axis="y", visible=False)
  ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0%" if abs(v) < 1e-9 else f"{v:+.1f}%"))
  legend_marks(ax, [("Luna", LLM), ("Jev", JEV)], loc="upper right")
  finish(fig, "06-playbooks.png")


# 7 — the real-money race ---------------------------------------------------------------------------------------
def race():
  fig = frame("The real-money race", "Each trader's own closed trades, added up as % of the account (never $)")
  ax = fig.add_axes([0.12, 0.15, 0.84, 0.62])
  start = dt.datetime.utcfromtimestamp(D["since"])
  for name, color, label in (("llm", LLM, "Luna"), ("jev", JEV, "Jev")):
    pts = [p for p in D["traders"][name]["curve"] if p["accountPct"] is not None]
    xs, ys, acc = [start], [0.0], 0.0
    for p in pts:
      acc += p["accountPct"]; xs.append(dt.datetime.utcfromtimestamp(p["ts"])); ys.append(acc)
    ax.step(xs, ys, where="post", color=color, lw=2)
    ax.scatter(xs[1:], ys[1:], s=12, color=color, zorder=3)
    t = D["traders"][name]
    ax.annotate(f"{acc:+.2f}%", xy=(xs[-1], ys[-1]), xytext=(7, 0), textcoords="offset points", fontsize=9,
                fontweight="bold", color=color, va="center")
    ax.text(0.02, 0.2 if name == "llm" else 0.1, f"{label}: {acc:+.2f}% of the account · {t['closes']} trades, {t['wins']} won, {t['sumR']:+.1f}R",
            transform=ax.transAxes, fontsize=9, color=color)
  ax.axhline(0, color=INK, lw=0.9)
  ax.set_xlim(start, dt.datetime(2026, 10, 19, 6))
  ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
  ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0%" if abs(v) < 1e-9 else f"{v:+.1f}%"))
  ax.set_ylabel("cumulative % of the account")
  finish(fig, "07-race.png")


# 8 — Jev's trades: small wins, full losses --------------------------------------------------------------------
def jev_trades():
  pts = D["traders"]["jev"]["curve"]
  wins = [p["r"] for p in pts if p["r"] > 0]; losses = [p["r"] for p in pts if p["r"] <= 0]
  fig = frame("Jev's 15 real trades: small wins, full losses",
              f"Result of each trade in R (1R = the amount the stop risked) · average win {sum(wins) / len(wins):+.2f}R, average loss {sum(losses) / len(losses):+.2f}R")
  ax = fig.add_axes([0.09, 0.2, 0.88, 0.57])
  for i, p in enumerate(pts):
    ax.bar(i, p["r"], 0.7, color=JEV if p["r"] > 0 else "#9aa4b2")
    day = dt.datetime.utcfromtimestamp(p["ts"]).strftime("%b %d")
    ax.text(i, -1.12, f"{p['symbol'].split('-')[0]}\n{day}", ha="center", va="top", fontsize=6.8, color=MUTED)
  ax.axhline(0, color=INK, lw=0.9); ax.axhline(-1, color=FAINT, lw=0.8, ls=":")
  ax.text(3.5, -0.95, "−1R = the stop was hit", fontsize=7.5, color=MUTED, ha="center")
  ax.set_xticks([]); ax.set_ylim(-1.15, 1.0); ax.set_ylabel("R")
  ax.text(0.2, 0.92, "Jev's position check answered \"hold\" in all 98 checks reviewed;\nevery trade closed on an exchange stop, none at its target.",
          fontsize=8.6, color=INK, va="top")
  finish(fig, "08-jev-trades.png")


# 9 — where the answers went -------------------------------------------------------------------------------------
def funnel():
  f = D["funnel"]; ref = f["refused"]
  names = {"tf_conflict": "refused: timeframes disagree", "stand_aside(no edge/unproven)": "refused: playbook has no measured edge",
           "daily_opposing": "refused: against the daily trend", "confidence_floor": "refused: below confidence floor",
           "h1_align": "refused: against the 1h trend", "no_chase": "refused: chasing a move"}
  rows = [(names[k], v, "#9aa4b2") for k, v in sorted(ref.items(), key=lambda kv: -kv[1])]
  rows.insert(0, ("Jev said: stand aside", f["stand_aside"], "#a9c8f2"))
  rows.append(("orders placed", f["placed"], JEV))
  a = dt.datetime.utcfromtimestamp(f["from"]).strftime("%H:%M"); b = dt.datetime.utcfromtimestamp(f["to"]).strftime("%H:%M")
  total = sum(v for _, v, _ in rows)
  fig = frame("Where Jev's answers went", f"{total} entry answers, Oct 17 {a}–{b} UTC · the shared safety rules did most of the work")
  ax = fig.add_axes([0.38, 0.12, 0.58, 0.68])
  for i, (lbl, v, c) in enumerate(rows):
    ax.barh(len(rows) - 1 - i, v, 0.66, color=c)
    ax.text(v + 2, len(rows) - 1 - i, str(v), va="center", fontsize=9, color=INK)
  ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=9)
  ax.grid(axis="y", visible=False); ax.set_xlim(0, max(v for _, v, _ in rows) * 1.15)
  finish(fig, "09-funnel.png")


if __name__ == "__main__":
  architecture(); order_spread(); echo(); confidence(); call_quality(); playbooks(); race(); jev_trades(); funnel()
