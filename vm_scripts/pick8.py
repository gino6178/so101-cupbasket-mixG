import json
E={e["ep"]:e for e in map(json.loads,open("/home/USER/v4w/wx/v4rec_e8_s7/episodes.jsonl"))}
C={e["ep"]:e for e in map(json.loads,open("/home/USER/v4w/wx/v4rec_c6_s7/episodes.jsonl"))}
ok=sorted([e for e in E.values() if e["ok"]],key=lambda e:e["t"])
print("fast ok:",[(e["ep"],e["t"]) for e in ok[:6]])
print("fail, mixC ok:",[(k,E[k]["t"],[E[k]["arms"][a]["fail"] for a in "LR"]) for k in E if not E[k]["ok"] and C.get(k,{}).get("ok")][:8])
