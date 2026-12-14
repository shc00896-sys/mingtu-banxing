"""Replay text only. There is no decoder, board or microphone entry point here."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"correction"))
import argparse,contextlib,json,tempfile
from audit import verify
from bundle import (DATA,MODES,dialogue,atom,need,prepare_dialogue,worker,
                    load,rows,view,event)
from adapter import build_request
import contracts

def transact(engine,bridge,turn,decision,offer):
    sid=turn["session_id"]
    pre=view(engine,sid)
    req=build_request(turn,decision,offer=offer,pending=pre["pending"])
    r=bridge.deliver(engine,req)
    now=view(engine,sid)
    need(r["turn_id"]==req["turn_id"] and r["session_id"]==sid,"response mismatch")
    need(now["items"]==r["checklist"],"response snapshot mismatch")
    return dict(before=pre,request=req,response=r,after=now,
                extra=int("confirmation" in r),clarify=int(r["status"]=="clarify"))

def dataset():
    # Deliberately discard all original references, state, scoring and responses here.
    input_map={(x["uid"],x["route"]):(x["B17_EP_raw"],x["B17_EP_asr_status"],int(x["B17_EP_ns"]))
               for x in rows(DATA/"aligned_turns.csv")}
    clocks={(x["uid"],x["base"]):x for x in load(DATA/"aligned_clocks.json")["rows"]}
    groups=sorted({r["uid"] for r in rows(DATA/"groups.csv")})
    need(len(groups)==24 and len(input_map)==len(clocks)==144,"wrong input counts")
    for group in groups:
        for order in "123":
            v=[clocks[group+order,k] for k in ("P0","P3")]
            for name in ("pcm_sha256","sample_start","sample_stop"):
                need(v[0][name]==v[1][name],"different PCM")
            for i,k in enumerate(("P0","P3")):
                need(v[i]["stop_ns"]-v[i]["start_ns"]==input_map[group+order,k][2],"clock mismatch")
    return groups,input_map,clocks

def main_tracks(directory,fp):
    groups,source,timing=dataset()
    with dialogue(directory) as (d,bridge),contextlib.ExitStack() as stack:
        # Each variant has independent D sessions. All FULL contexts come ONLY
        # from the no-candidate direct arm of that same run, before its turn.
        one={v:d.DialogueEngine(confirmation_policy="direct") for v in MODES}
        two={v:d.DialogueEngine(confirmation_policy="selective") for v in MODES}
        infer={k:stack.enter_context(worker(m)) for k,m in MODES.items() if m}
        for g,group in enumerate(groups):
            for j in range(3):
                uid=group+str(1+j)
                # Rotate running order deterministically. All variants see the same turn.
                keys=list(MODES)
                off=(3*g+j)%len(keys)
                for v in keys[off:]+keys[:off]:
                    base=v.split("_")[0]
                    original,status,historical=source[uid,base]
                    sid="m%02d"%g
                    sid_tid=f"{sid}-{j+1}"
                    pre=view(one[v],sid)
                    ok=status=="ok" and bool(original.strip())
                    decision=dict(raw_text=original,scored_text=original,candidates=[],
                                  reason="off" if not MODES[v] else "blocked",conflict=False,
                                  mode=MODES[v],slots=[])
                    ns=None
                    if MODES[v] and ok:
                        decision,ns=infer[v](original,pre["items"])
                    turn=event(sid,sid_tid,original,status)
                    # No scored_text substitution. Two conversations with different D policies.
                    direct=transact(one[v],bridge,turn,decision,False)
                    offered=transact(two[v],bridge,turn,decision,True)
                    e=dict(uid=uid,variant=v,base=base,raw=original,status=status,asr_ns=historical,
                           pcm_sha256=timing[uid,base]["pcm_sha256"],observed_before=pre,
                           input_fields=["raw","snapshot"] if MODES[v]=="FULL" else ["raw"] if MODES[v] else [],
                           post_ns=ns,proposal=decision,direct=direct,selective=offered,exception=None)
                    fp.write(atom(e)+"\n");fp.flush()

def written(fp):
    # These explicit snapshots are test fixtures only, never real histories in main_tracks.
    cases=load(DATA/"stress_cases.json")
    for mode in ("DICT","NOCTX","FULL"):
        with worker(mode) as ask:
            for item in cases:
                raw=item["text"]
                if item["pending"]:
                    # Pending-confirmation answers bypass all three scorers.
                    out=dict(raw_text=raw,scored_text=raw,reason="pending",slots=[],
                             mode=mode,candidates=[],conflict=False)
                    ns=None
                else:out,ns=ask(raw,item["items"])
                fp.write(atom(dict(id=item["id"],mode=mode,raw=raw,fixture=item["items"],
                                   pending=item["pending"],post_ns=ns,proposal=out))+"\n")
                fp.flush()

def without_runtime(obj):
    # Only newly measured costs are nondeterministic. Keep the original ASR clock.
    if isinstance(obj,dict):
        return {k:without_runtime(v) for k,v in obj.items() if k not in ("post_ns","dialogue_ms")}
    if isinstance(obj,list):
        return [without_runtime(x) for x in obj]
    return obj

def compare(filename,path):
    def logs(p):
        with p.open(encoding="utf8") as stream:
            return [json.loads(s) for s in stream]
    first=logs(DATA/filename)
    measured=logs(path)
    need(len(first)==len(measured),filename+" row count")
    for n,(before,now) in enumerate(zip(first,measured),1):
        need(without_runtime(before)==without_runtime(now),f"{filename} row {n} changed")
    print("Matched",filename,len(measured),"events")

def check_proposals():
    # An inexpensive, D-free reproduction with the original observed pre-turn snapshots.
    count=0
    with contextlib.ExitStack() as stack:
        ask={k:stack.enter_context(worker(k)) for k in ("DICT","FULL","NOCTX")}
        for filename in ("events.jsonl","stress.jsonl"):
            with (DATA/filename).open(encoding="utf8") as f:
                for n,line in enumerate(f,1):
                    e=json.loads(line)
                    mode=e["proposal"]["mode"]
                    if not mode or e.get("pending") or e.get("status","ok")!="ok":
                        continue
                    state=e["observed_before"]["items"] if "observed_before" in e else e["fixture"]
                    proposal,_=ask[mode](e["raw"],state)
                    need(proposal==e["proposal"],f"changed proposal in {filename} at {n}")
                    count+=1
    print("Matched",count,"frozen eligible proposals, no dialogue service loaded")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d-repo",type=Path,help="local repository containing BOTH pinned public D revisions")
    parser.add_argument("--out",type=Path,help="new output directory for an actual D replay")
    args=parser.parse_args()
    if bool(args.out)!=bool(args.d_repo):
        parser.error("use --d-repo and --out together")
    verify()
    check_proposals()
    if args.d_repo is None:
        return
    with tempfile.TemporaryDirectory(prefix="r2_d_") as name:
        directory=Path(name)
        prepare_dialogue(args.d_repo.resolve(strict=True),directory)
        args.out.mkdir(exist_ok=False,parents=True)
        for log,action in (("events",lambda f:main_tracks(directory,f)), ("stress",written),
                           ("contracts",lambda f:contracts.run(directory,f))):
            path=args.out/(log+".jsonl")
            with path.open("x",encoding="utf8",newline="\n") as writer:
                action(writer)
            compare(path.name,path)
    print("PASS: paired replay matches all events apart from recomputed post_ns and dialogue_ms.")

if __name__=="__main__":
    main()
