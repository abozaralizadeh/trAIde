"""Dual-run report over a memory COPY (argv[1]); writes report.json beside it. See analyze.py for the steps."""
import json, os, sys, time
os.environ["TRAIDE_WSGI_AUTOSTART"]="0"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../..")))
from src.memory import MemoryStore
from src.config import load_config
from src import jev
m = MemoryStore(sys.argv[1])
cfg = load_config()
print("jev mode", cfg.jev.mode, cfg.jev.model)
from src.edge import probe_cost_pct; c=probe_cost_pct(m,cfg); print("cost",c); rep = jev.dual_run_report(m, cfg, cost_pct=c); rep["costPct"] = 100 * c
for k in ("traders",):
  for name,t in rep[k].items():
    t2={kk:v for kk,v in t.items() if kk!="curve"}
    print(name, json.dumps(t2, indent=1, default=str))
print({k:rep.get(k) for k in ("since","recentSince","recentN","outcomes","managed","orderStability","medianLatencyMs","agreement","model")})
json.dump(rep, open(os.path.dirname(sys.argv[1])+"/report.json","w"), default=str)
