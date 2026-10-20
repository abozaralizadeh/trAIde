"""Rebuild chart-data.json for the Jev Medium post from a COPY of the bot's memory (never the live file).

  mkdir -p /tmp/jev && cp .agent_memory.json /tmp/jev/mem.json
  TRAIDE_WSGI_AUTOSTART=0 .venv/bin/python docs/story/jev/src/report.py /tmp/jev/mem.json
  TRAIDE_WSGI_AUTOSTART=0 .venv/bin/python docs/story/jev/src/analyze.py /tmp/jev
  uv run --with matplotlib python docs/story/jev/src/charts.py

Writes ratios, %, R and counts only (the public dashboard's disclosure) — no balance, size or $.
"""
import json, sys, time, math, collections, statistics as st, os
os.environ["TRAIDE_WSGI_AUTOSTART"]="0"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../..")))
from src.memory import MemoryStore
from src.edge import _probe_observations
SP=sys.argv[1]
m = MemoryStore(SP+"/mem.json")
rep = json.load(open(SP+"/report.json"))
since = rep["since"]
out = {}
fmt = lambda t: time.strftime("%m-%d %H:%M", time.gmtime(t))
P = {n: [p for p in m.signal_probes(limit=0, trader=n) if int(p.get("ts") or 0) >= since] for n in ("llm","jev")}
for n,ps in P.items():
  print(n, "probes", len(ps), fmt(ps[0]["ts"]), "->", fmt(ps[-1]["ts"]))
  c = collections.Counter(str((p.get("entryContext") or {}).get("setupFamily")) for p in ps); print(" families", c.most_common())
  s = collections.Counter(str((p.get("entryContext") or {}).get("positionSide")) for p in ps); print(" sides", s.most_common())
  mdl = collections.OrderedDict()
  for p in ps:
    k = (p.get("entryContext") or {}).get("model")
    if k not in mdl: mdl[k] = fmt(p["ts"])
  print(" models first seen", dict(mdl))
  conf = [float((p.get("entryContext") or {}).get("confidence")) for p in ps if (p.get("entryContext") or {}).get("confidence") is not None]
  print(" conf n", len(conf), "median", st.median(conf) if conf else None, ">=0.95 share", sum(c>=0.95 for c in conf)/len(conf) if conf else None)
  out.setdefault("conf", {})[n] = conf
  # fine calibration
  for H in (60, 240):
    bands = [(0.0,0.7),(0.7,0.8),(0.8,0.9),(0.9,0.95),(0.95,1.01)]
    b = {x: [] for x in bands}; pairs=[]
    for row, ctx, h, sig in _probe_observations(ps, (H,)):
      cc = ctx.get("confidence")
      if cc is None: continue
      cc=float(cc); pairs.append((cc, sig))
      for lo,hi in bands:
        if lo <= cc < hi: b[(lo,hi)].append(sig); break
    rows=[]
    for (lo,hi),v in b.items():
      rows.append({"band": f"{lo:.2f}-{min(hi,1):.2f}", "n": len(v), "right": round(sum(x>0 for x in v)/len(v),3) if v else None, "mean": round(100*st.mean(v),3) if v else None})
    # spearman
    def rank(a):
      idx = sorted(range(len(a)), key=lambda i: a[i]); r=[0]*len(a); i=0
      while i < len(a):
        j=i
        while j+1 < len(a) and a[idx[j+1]] == a[idx[i]]: j+=1
        for k in range(i,j+1): r[idx[k]] = (i+j)/2
        i=j+1
      return r
    if len(pairs) > 5:
      rx = rank([p[0] for p in pairs]); ry = rank([p[1] for p in pairs])
      mx, my = st.mean(rx), st.mean(ry)
      rho = sum((a-mx)*(b2-my) for a,b2 in zip(rx,ry))/math.sqrt(sum((a-mx)**2 for a in rx)*sum((b2-my)**2 for b2 in ry))
      tt = rho*math.sqrt((len(pairs)-2)/(1-rho*rho))
    else: rho=tt=None
    print(f" calib@{H}", rows, "rho", round(rho,3) if rho is not None else None, "t", round(tt,2) if tt else None, "n", len(pairs))
    out.setdefault("calib", {}).setdefault(n, {})[H] = {"rows": rows, "rho": rho, "t": tt, "n": len(pairs)}
  # by family/side @ 240 and 60
  for H in (60,240):
    fam = collections.defaultdict(list)
    for row, ctx, h, sig in _probe_observations(ps, (H,)):
      fam[(ctx.get("setupFamily"), ctx.get("positionSide"))].append(sig)
    out.setdefault("fam", {}).setdefault(n, {})[H] = {f"{k[0]}:{k[1]}": [len(v), 100*st.mean(v), sum(x>0 for x in v)/len(v)] for k,v in fam.items()}
    print(f" fam@{H}", {f"{k[0]}:{k[1]}": (len(v), round(100*st.mean(v),3), round(sum(x>0 for x in v)/len(v),2)) for k,v in sorted(fam.items(), key=lambda kv:-len(kv[1]))})

# agreement over the whole window
llm_idx = collections.defaultdict(list)
for p in P["llm"]:
  llm_idx[p["symbol"]].append((int(p["ts"]), str((p.get("entryContext") or {}).get("positionSide")), p))
agree=dis=0; dis_rows=[]; agree_rows=[]
for p in P["jev"]:
  ctx=p.get("entryContext") or {}; side=str(ctx.get("positionSide")); ts=int(p["ts"])
  near=[(abs(t-ts),s,q) for (t,s,q) in llm_idx.get(p["symbol"],[]) if abs(t-ts)<=1800]
  if not near: continue
  near.sort(key=lambda x:x[0]); s2=near[0][1]; q=near[0][2]
  def sig(pp, side, H=240):
    c=pp.get("entryContext") or {}; base=c.get("marketPriceAtSignal"); px=(c.get("signalProbe") or {}).get(f"m{H}")
    if not base or not px: return None
    r=(px-base)/base; return r if side=="long" else -r
  if s2==side: agree+=1; agree_rows.append(sig(p,side))
  else: dis+=1; dis_rows.append((p["symbol"], fmt(ts), side, sig(p,side), s2, sig(q,s2)))
print("agreement whole window: agree", agree, "disagree", dis, "jev probes with an LLM call nearby", agree+dis, "of", len(P["jev"]))
ar=[x for x in agree_rows if x is not None]; print(" agreed calls mean@240", round(100*st.mean(ar),3) if ar else None, "right", round(sum(x>0 for x in ar)/len(ar),2) if ar else None, len(ar))
for r in dis_rows: print(" DIS", r)
out["agreement"]={"agree":agree,"disagree":dis,"agreedMean240": 100*st.mean(ar) if ar else None,"agreedRight240": round(sum(x>0 for x in ar)/len(ar),2) if ar else None,"n":len(ar)}

# decisions log
d = m.jev_decisions(limit=0)
print("decisions", len(d), fmt(d[0]["ts"]), "->", fmt(d[-1]["ts"]))
oc = collections.Counter((r.get("kind"), r.get("outcome")) for r in d); print(" outcomes", oc.most_common())
gates = collections.Counter()
for r in d:
  if r.get("outcome")=="refused":
    det=str(r.get("detail") or "")
    gates["stand_aside(no edge/unproven)" if det.startswith("Stand aside") else det[:40]]+=1
print(" refusal reasons", gates.most_common(15)); out["funnel"]={"refused":dict(gates),"stand_aside":oc[("entry","stand_aside")],"placed":oc[("entry","placed")],"shadow":oc[("entry","shadow")],"hold":oc[("manage","held")],"from":d[0]["ts"],"to":d[-1]["ts"]}
mg = collections.Counter((r.get("action") or r.get("decision") or r.get("outcome")) for r in d if r.get("kind")=="manage"); print(" manage", mg)
sp=[r["orderSpread"] for r in d if r.get("kind")!="manage" and isinstance(r.get("orderSpread"),(int,float))]
out["spreads"]=sp
print(" spread n", len(sp), "median", st.median(sp), ">=0.1", sum(x>=0.1 for x in sp)/len(sp), ">=0.2", sum(x>=0.2 for x in sp)/len(sp), "max", max(sp))
lat=[r["latencyMs"] for r in d if isinstance(r.get("latencyMs"),(int,float))]; print(" latency median", st.median(lat), "p90", sorted(lat)[int(.9*len(lat))])
tok=[r["inputTokens"] for r in d if isinstance(r.get("inputTokens"),(int,float))]; print(" input tokens median", st.median(tok) if tok else None, "n", len(tok))
dirs=collections.Counter(r.get("direction") for r in d if r.get("kind")!="manage"); print(" directions", dirs)
cs=[r.get("confidence") for r in d if r.get("kind")!="manage" and r.get("direction") in ("long","short")]
print(" conf of directional answers: >=0.95", sum(c>=0.95 for c in cs)/len(cs), "==1.0", sum(c>=0.995 for c in cs)/len(cs))
# gate probes per gate for jev
try:
  g = m.gate_probes(trader="jev")
  print("jev gate probes", len(g), collections.Counter(str(x.get("gate") or (x.get("entryContext") or {}).get("gate")) for x in g).most_common())
except Exception as e: print("gate probes err", e)
# closes
for n,t in rep["traders"].items():
  print(n, "curve")
  for c in t["curve"]: print("  ", fmt(c["ts"]), c["symbol"], c["accountPct"], c["r"], c["win"])
json.dump({k:v for k,v in out.items()}, open(SP+"/analysis.json","w"), default=str)

# Freeze the chart inputs next to charts.py (public: ratios / % / R / counts only).
data = {"since": rep["since"],
        "traders": {n: {k: t[k] for k in ("model", "calls", "byHorizon", "closes", "wins", "sumR", "accountPctSum", "curve")}
                    for n, t in rep["traders"].items()},
        "calib": out["calib"], "fam": out["fam"], "agreement": out["agreement"], "funnel": out["funnel"], "spreads": out["spreads"],
        "confShare95": {n: sum(c >= 0.95 for c in v) / len(v) for n, v in out["conf"].items()},
        "confMedian": {n: sorted(v)[len(v) // 2] for n, v in out["conf"].items()},
        "costPct": round(rep.get("costPct") or 0.14, 2)}
json.dump(json.loads(json.dumps(data, default=str)), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "chart-data.json"), "w"), indent=1)
