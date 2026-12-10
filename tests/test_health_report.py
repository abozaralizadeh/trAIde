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
  for section in ("TRADES", "EDGE", "EXITS", "JUDGE"):
    assert section in text            # a section either reports or says it failed, never kills the rest
  assert len(text.encode()) < 4096    # Azure run-command returns only the last 4 KB
  assert mem.read_bytes() == before   # it reads a copy; the live file is never written
  assert "$" not in text              # % of account and R only, never money
