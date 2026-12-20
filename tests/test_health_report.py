"""scripts/health_report.py: the read-only report the recurring check-up and run-command read (4 KB budget)."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_log(path):
  lines = [
    "2026-12-01 10:00:00,000 INFO src.main: Starting trading loop...",
    "2026-12-01 10:01:00,000 INFO src.agent: Agent run tokens: input=1 output=1 cached=0 (0%) requests=1",
    "2026-12-01 10:02:00,000 WARNING src.agent: STAND ASIDE: futures limit BTC-USDT sell, no edge",
    "2026-12-01 10:40:00,000 ERROR src.main: Agent run failed: BadRequestError 400",
  ]
  with open(path, "w") as fh:
    fh.write("\n".join(lines) + "\n")


def test_the_report_runs_on_an_empty_store_never_touches_it_and_stays_small(tmp_path):
  mem = tmp_path / "mem.json"
  mem.write_text(json.dumps({}))
  before = mem.read_bytes()
  _write_log(tmp_path / "traide.log")
  env = dict(os.environ, TRAIDE_WSGI_AUTOSTART="0", PYTHONPATH=ROOT)
  out = subprocess.run(
    [sys.executable, "-W", "ignore", os.path.join(ROOT, "scripts", "health_report.py"),
     "--memory", str(mem), "--logs", str(tmp_path / "traide.log*"), "--days", "100000"],
    capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=120,
  )
  assert out.returncode == 0, out.stderr
  text = out.stdout
  assert "loop starts: 12-01 10:00" in text and "gaps>15m: 12-01 10:02+0.6h" in text
  assert "runs/day: 12-01:1" in text and "errors: 1" in text
  for section in ("TRADES", "EDGE", "EXITS", "JUDGE", "CARRY"):
    assert section in text            # a section either reports or says it failed, never kills the rest
  assert len(text.encode()) < 4096    # Azure run-command returns only the last 4 KB
  assert mem.read_bytes() == before   # it reads a copy; the live file is never written
  assert "$" not in text              # % of account and R only, never money


def test_rotated_logs_are_read_oldest_first_even_with_equal_mtimes(tmp_path):
  # Dec 14 2026: after scp every file had the same mtime, so the base log was read before .3 and the range
  # printed backwards (12-09 .. 11-30). A gap across a rotation was invisible.
  old = tmp_path / "traide.log.1"
  new = tmp_path / "traide.log"
  old.write_text("2026-12-01 10:00:00,000 INFO src.main: Starting trading loop...\n"
                 "2026-12-01 10:05:00,000 INFO src.main: Agent idle/throttled. Idle polls: 1/30\n")
  new.write_text("2026-12-01 11:00:00,000 INFO src.main: Agent idle/throttled. Idle polls: 2/30\n")
  os.utime(old, (1_000_000, 1_000_000))
  os.utime(new, (1_000_000, 1_000_000))
  sys.path.insert(0, ROOT)
  import importlib.util
  spec = importlib.util.spec_from_file_location("health_report", os.path.join(ROOT, "scripts", "health_report.py"))
  hr = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(hr)
  import datetime as dt
  lines = []
  hr.section_log(str(tmp_path / "traide.log*"), dt.datetime(2026, 1, 1), lines.append)
  assert lines[0].startswith("LOG 12-01 10:00 .. 12-01 11:00")
  assert "gaps>15m: 12-01 10:05+0.9h" in lines[2]   # the gap across the rotation is seen


def test_the_carry_section_prints_the_shadow_line(tmp_path):
  row = {"symbol": "SOLUSDTM", "spot": "SOL-USDT", "openTs": 1_800_000_000, "closeTs": 1_800_086_400,
         "parts": {"netPct": 0.2, "fundingPct": 0.6, "feesPct": 0.32, "spreadPct": 0.1, "basisPct": 0.02, "pricePct": -0.08},
         "coverPayments": 3, "peakAdversePct": 1.0, "mmr": 0.01, "due": [], "credited": [], "reason": "funding_turned"}
  mem = tmp_path / "mem.json"
  mem.write_text(json.dumps({"hedged_carry": {"version": 1, "since": 1_800_000_000, "open": {},
                                               "closed": [row, dict(row, parts=dict(row["parts"], netPct=0.4))],
                                               "lastScan": {}}}))
  env = dict(os.environ, TRAIDE_WSGI_AUTOSTART="0", PYTHONPATH=ROOT, HEDGED_CARRY_MODE="shadow")
  out = subprocess.run(
    [sys.executable, "-W", "ignore", os.path.join(ROOT, "scripts", "health_report.py"),
     "--memory", str(mem), "--section", "carry"],
    capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=120,
  )
  assert out.returncode == 0, out.stderr
  assert "CARRY (paper) open 0" in out.stdout and "closed 2 net +0.300%/pair" in out.stdout
