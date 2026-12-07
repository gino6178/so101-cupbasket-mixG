import json
E=[json.loads(l) for l in open("/home/USER/v4w/wx/v4rec_c6_s7/episodes.jsonl")]
for e in sorted(E,key=lambda e:e["ep"]):
    k=sum(not all(e["arms"][a]["ok"]) for a in "LR")
    if k or e["t"]<30: print(e["ep"],k,e["t"],e["aegis"],e.get("minclr"),[e["arms"][a]["fail"] for a in "LR"])
