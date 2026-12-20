"""Compact health report of the live bot: log health, trades, edge, exits, judge. Read-only.

Prints a few kilobytes of plain text, small enough for Azure run-command (which returns only the last 4 KB of
output) and for the recurring check-up. It reads a COPY of the memory file (``--memory`` is copied to a temp
file first), so a running bot's writes never race with it, and it never writes anything.

    TRAIDE_WSGI_AUTOSTART=0 .venv/bin/python scripts/health_report.py --days 7
    TRAIDE_WSGI_AUTOSTART=0 .venv/bin/python scripts/health_report.py --section trades --days 14

Each section is total: one that fails prints its error and the rest still run. Never $, balances or sizes:
account effect is a % of the account (``edge.account_pct``), trade outcomes are R.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict

os.environ.setdefault("TRAIDE_WSGI_AUTOSTART", "0")   # importing src.wsgi would start live trading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
SECTIONS = ("log", "trades", "edge", "exits", "judge", "carry")


def _day(ts: float) -> str:
  return time.strftime("%m-%d", time.gmtime(ts))


def _norm(line: str, width: int = 72) -> str:
  body = line.split(": ", 1)[-1] if ": " in line else line
  return re.sub(r"\d+(\.\d+)?", "#", body).strip()[:width]


def _first_ts(path: str) -> str:
  """The first timestamp in a log file ('' when it has none). Files are ordered by this, never by mtime: scp and
  cp give every copy the same mtime, which put traide.log before traide.log.3 and hid any gap at a rotation."""
  try:
    with open(path, errors="replace") as fh:
      for line in fh:
        m = TS.match(line)
        if m:
          return m.group(1)
  except OSError:
    pass
  return ""


def section_log(logs, since: dt.datetime, out) -> None:
  files = sorted(glob.glob(logs), key=_first_ts)
  first = last = prev = None
  gaps, starts, fires = [], [], []
  runs, errs, warns = Counter(), Counter(), Counter()
  for path in files:
    with open(path, errors="replace") as fh:
      for line in fh:
        m = TS.match(line)
        if not m:
          continue
        t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        first = first or t
        if prev and (t - prev).total_seconds() > 900 and t >= since:
          gaps.append(f"{prev:%m-%d %H:%M}+{(t - prev).total_seconds() / 3600:.1f}h")
        prev = last = t
        if t < since:
          continue
        if "Starting trading loop..." in line:
          starts.append(f"{t:%m-%d %H:%M}")
        if "LOOP WATCHDOG: no poll" in line:
          fires.append(f"{t:%m-%d %H:%M}")
        if "Agent run tokens" in line:
          runs[f"{t:%m-%d}"] += 1
        if " ERROR " in line or " CRITICAL " in line:
          errs[_norm(line)] += 1
        elif " WARNING " in line:
          warns[_norm(line)] += 1
  out(f"LOG {first:%m-%d %H:%M} .. {last:%m-%d %H:%M} UTC ({len(files)} files)" if first else "LOG none")
  out(f" loop starts: {' '.join(starts) or 'none'} | watchdog fires: {' '.join(fires) or 'none'}")
  out(f" gaps>15m: {' '.join(gaps) or 'none'}")
  out(f" runs/day: {' '.join(f'{d}:{n}' for d, n in sorted(runs.items()))}")
  out(f" errors: {sum(errs.values())}" + "".join(f"\n  {n:4d} {k}" for k, n in errs.most_common(4)))
  out(" warnings:" + "".join(f"\n  {n:4d} {k}" for k, n in warns.most_common(7)))


def _fam(r):
  return ((r.get("entryContext") or {}).get("setupFamily")) or "unknown"


def _side(r):
  return ((r.get("entryContext") or {}).get("positionSide")) or r.get("positionSide") or "?"


def section_trades(mem, since_ts: float, out) -> None:
  from src import edge
  closes = [r for r in mem.realized_closes(limit=2000) if float(r.get("ts") or 0) >= since_ts]

  def row(rows):
    rr = [float(r["realizedR"]) for r in rows if r.get("realizedR") is not None]
    ap = [a for a in (edge.account_pct(r) for r in rows) if a is not None]
    w = [x for x in rr if x > 0]
    l = [x for x in rr if x <= 0]
    return (f"n={len(rows)} win={len(w) / max(len(rr), 1):.0%} R={sum(rr):+.2f} "
            f"avgW={statistics.mean(w) if w else 0:+.2f} avgL={statistics.mean(l) if l else 0:+.2f} acct={sum(ap):+.2f}%")

  out(f"TRADES {row(closes)}")
  groups = defaultdict(list)
  for r in closes:
    groups[f"{_fam(r)}:{_side(r)}"].append(r)
  for k, rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    out(f" {k:22s} {row(rows)}")
  probes = [p for p in mem.signal_probes(limit=5000) if float(p.get("ts") or 0) >= since_ts]
  per_day = Counter(_day(float(p["ts"])) for p in probes)
  mix = Counter(f"{_fam(p)}:{_side(p)}" for p in probes)
  out(f" calls/day: {' '.join(f'{d}:{n}' for d, n in sorted(per_day.items()))}")
  out(f" call mix: {' '.join(f'{k}={n}' for k, n in mix.most_common(6))}")
  for r in closes[-6:]:
    out(f"  {time.strftime('%m-%d %H:%M', time.gmtime(r['ts']))} {r.get('symbol', '?'):11s} {_side(r):5s} "
        f"{_fam(r)[:12]:12s} R={float(r.get('realizedR') or 0):+.2f}")


def section_edge(mem, cfg, out) -> float:
  from src import supervisor
  sb = supervisor.edge_scoreboard(mem, cfg)
  se = sb.get("signalEdge") or {}
  cost = float(se.get("cost_pct") or 0.0014)
  out(f"EDGE n={se.get('n')} verdict={se.get('verdict')} cost={cost * 100:.2f}%")
  for fam, r in sorted((se.get("by_family") or {}).items()):
    stake = r.get("stakeBySide") or {}
    out(f" {fam:14s} n={r.get('n')} net={float(r.get('net_of_cost_pct') or 0):+.2f}% t={r.get('t_stat')} "
        f"stake L={stake.get('long')} S={stake.get('short')}")
  return cost


def section_exits(mem, out) -> None:
  from src import edge
  xd = edge.exit_discipline_stats(mem.exit_probes(limit=200))
  prot = ((xd.get("otherExits") or {}).get("protection") or {})
  by = prot.get("byResolution") or {}
  out(f"EXITS hand closes n={xd.get('n')} deltaR={xd.get('deltaR')} verdict={xd.get('verdict')} | "
      f"trail vs bracket n={prot.get('n')} deltaR={prot.get('deltaR')} "
      f"(stop {(by.get('stop') or {}).get('deltaR')}, tp {(by.get('take_profit') or {}).get('deltaR')}, "
      f"expired {(by.get('expired') or {}).get('deltaR')})")


def section_judge(mem, cfg, cost: float, out) -> None:
  from src import judge
  rep = judge.judge_report(mem, cfg, cost_pct=cost)
  c = rep.get("calls") or {}
  rk, lc = c.get("ranking") or {}, c.get("lunaConfidence") or {}
  out(f"JUDGE mode={rep.get('mode')} n={c.get('n')} verdict={c.get('verdict')} rho={rk.get('rho')} t={rk.get('t')} "
      f"| luna conf t={lc.get('t')} | agree={c.get('agreeShare')}")
  tr = rep.get("triage") or {}
  pol = tr.get("policy") or {}
  out(f" triage useful={(tr.get('all') or {}).get('usefulShare')} auc={pol.get('auc')} t={pol.get('aucT')} "
      f"armed={pol.get('armed')} control auc={(tr.get('control') or {}).get('auc')}")
  ctl = rep.get("controlCalls") or {}
  if ctl:
    cr = ctl.get("ranking") or {}
    out(f" control {rep.get('controlModel')} n={ctl.get('n')} verdict={ctl.get('verdict')} rho={cr.get('rho')} t={cr.get('t')}")


def section_carry(mem, cfg, out) -> None:
  """The hedged-carry shadow (paper pairs only): the same line the bot logs hourly."""
  from src import hedged_carry
  rep = hedged_carry.report_from_store(mem, cfg)
  if not rep.get("closed"):
    out(f"CARRY (paper) mode={rep.get('mode')}")
    return
  out(f"CARRY (paper) {hedged_carry.log_line(rep)}")
  for p in (rep.get("open") or {}).get("pairs") or []:
    out(f" open {p['symbol']} {p['holdH']}h settled={p['settlements']} funding={p['fundingPct']} net={p['netPct']}")


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--memory", default=".agent_memory.json")
  ap.add_argument("--logs", default="traide.log*")
  ap.add_argument("--days", type=float, default=7.0)
  ap.add_argument("--section", choices=SECTIONS, action="append")
  args = ap.parse_args(argv)
  wanted = args.section or list(SECTIONS)
  now = time.time()
  since_ts = now - args.days * 86400
  since = dt.datetime.fromtimestamp(since_ts, dt.timezone.utc).replace(tzinfo=None)
  print(f"HEALTH {time.strftime('%Y-%m-%d %H:%M', time.gmtime(now))} UTC, last {args.days:g}d")

  def run(name, fn):
    try:
      fn()
    except Exception as exc:   # one broken section never hides the rest
      print(f"{name.upper()} failed: {type(exc).__name__}: {str(exc)[:160]}")

  if "log" in wanted:
    run("log", lambda: section_log(args.logs, since, print))
  if not set(wanted) - {"log"}:
    return 0
  import logging
  logging.disable(logging.WARNING)   # report-only: keep library warnings out of the 4 KB
  from src.config import load_config
  from src.memory import MemoryStore
  tmpdir = tempfile.mkdtemp(prefix="health-")
  try:
    copy = os.path.join(tmpdir, "mem.json")
    shutil.copyfile(args.memory, copy)
    mem = MemoryStore(copy)
    cfg = load_config()
    cost = [0.0014]
    if "trades" in wanted:
      run("trades", lambda: section_trades(mem, since_ts, print))
    if "edge" in wanted:
      run("edge", lambda: cost.__setitem__(0, section_edge(mem, cfg, print)))
    if "exits" in wanted:
      run("exits", lambda: section_exits(mem, print))
    if "judge" in wanted:
      run("judge", lambda: section_judge(mem, cfg, cost[0], print))
    if "carry" in wanted:
      run("carry", lambda: section_carry(mem, cfg, print))
  finally:
    shutil.rmtree(tmpdir, ignore_errors=True)
  return 0


if __name__ == "__main__":
  sys.exit(main())
