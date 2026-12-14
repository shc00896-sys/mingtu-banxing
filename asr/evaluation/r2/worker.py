"""Minimal subprocess. Only this file, correction.py, terms.json and (except DICT) sounds.tsv are staged."""
import json,sys,time
sys.path.insert(0,sys.argv[1])
from correction import propose,pronunciations
mode=sys.argv[2]
phones=None if mode=="DICT" else pronunciations()
fields={"raw","snapshot"} if mode=="FULL" else {"raw"}
for line in sys.stdin.buffer:
    msg=json.loads(line)
    if not isinstance(msg,dict) or set(msg)!=fields:raise ValueError("unexpected inference fields")
    raw=msg["raw"]
    state=msg.get("snapshot")
    start=time.perf_counter_ns()
    result=propose(raw,state,mode,phones=phones)
    elapsed=time.perf_counter_ns()-start
    print(json.dumps([result,elapsed],ensure_ascii=True,separators=(",",":")),flush=True)
