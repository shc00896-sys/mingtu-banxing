"""Actual isolated calls through the pinned B bridge. No live services, audio or hardware."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"correction"))
from adapter import build_request
from bundle import dialogue,view,event,need,atom
from correction import propose

def check(directory,version,policy,log):
    with dialogue(directory,version) as (d,bridge):
        engine=d.DialogueEngine(confirmation_policy=policy)
        def send(case,idx,raw,*,alt=None,status="ok",predict=False):
            sid="sandbox-"+case
            obs=view(engine,sid)
            ev=event(sid,sid+"-"+str(idx),raw,status)
            if status!="ok":
                ev["text"]=""
                ev["partial_text"]=raw
            pred=(propose(raw,obs["items"],pending=obs["pending"]) if predict else
                  {"raw_text":raw,"scored_text":raw,"candidates":alt or []})
            req=build_request(ev,pred,offer=True,pending=obs["pending"])
            need(req["text"]==(raw if status=="ok" else ""),"text changed")
            reply=bridge.deliver(engine,req)
            after=view(engine,sid)
            tag="B_FULL" if predict else "controlled" if alt else "literal"
            log.append(dict(version=version,policy=policy,case=case,sequence=len(log)+1,
                            source=tag,request=req,response=reply,before=obs,after=after,
                            decision=pred if predict else None))
            need(reply["session_id"]==sid and reply["turn_id"]==req["turn_id"],"wrong receipt")
            return reply,after
        def start(case):
            r,a=send(case,1,"创建出门清单")
            need(a=={"items":[],"pending":False},"create")
            r,a=send(case,2,"添加水杯")
            need(a=={"items":["水杯"],"pending":False},"add")
        def expect(a,items,pending=False):
            need(a==dict(items=items,pending=pending),f"{case} expected {items}/{pending}, got {a}")
        for case,choice,expected in [("confirm","确认",["雨伞"]),("cancel","取消",["水杯"])]:
            start(case)
            r,a=send(case,3,"把水杯换成雨伞",predict=True)
            if policy=="direct":
                expect(a,["雨伞"])
                # Explicit negative control: query the observed (already changed) list.
                r,a=send(case,4,choice);expect(a,["雨伞"])
                r,a=send(case,5,"查询清单");expect(a,["雨伞"])
                continue
            expect(a,["水杯"],True)
            need(r["status"]=="clarify","no confirmation prompt")
            once,a=send(case,4,choice);expect(a,expected)
            again,a=send(case,4,choice);expect(a,expected)
            need(once==again,"request was not cached")
            r,a=send(case,5,"查询清单");expect(a,expected)
            need(r["reply_text"]=="清单里有"+expected[0]+"。","query after choice")
            changes=sum(x["before"]["items"]!=x["after"]["items"] for x in log
                        if x["case"]==case and x["policy"]==policy and x["version"]==version
                        and x["request"]["turn_id"].endswith("-4"))
            need(changes==int(case=="confirm"),"wrong write count")
        case="different_session"
        r,a=send(case,1,"查询清单");expect(a,None)
        case="ambiguous"
        start(case)
        r,a=send(case,3,"添加水北",predict=True)
        need("添加水杯" in log[-1]["request"].get("candidates",[]),"proposal not forwarded")
        # The target already exists. This is a write vs. non-write conflict.
        if policy=="direct":expect(a,["水杯","水北"])
        else:
            expect(a,["水杯"],True)
            r,a=send(case,4,"取消");expect(a,["水杯"])
        case="two_writes"
        send(case,1,"创建清单")
        r,a=send(case,2,"添加水北",predict=True)
        if policy=="direct":expect(a,["水北"])
        else:
            expect(a,[],True)
            need(len(r["confirmation"]["options"])==2,"missing options")
            r,a=send(case,3,"第二项");expect(a,["水杯"])
        case="equivalent"
        send(case,1,"创建清单")
        r,a=send(case,2,"添加雨伞",alt=["把雨伞加到清单里"])
        expect(a,["雨伞"])
        case="timeout_retry"
        start(case)
        r,a=send(case,3,"把水杯换成雨伞")
        base=["雨伞"] if policy=="direct" else ["水杯"]
        r,a=send(case,4,"确认",status="timeout")
        expect(a,base)
        need(r["status"]=="skipped" and "candidates" not in log[-1]["request"],"partial text leaked")
        r,a=send(case,5,"确认");expect(a,base)
        r,a=send(case,6,"查询清单");expect(a,base)
        case="retry_add"
        send(case,1,"创建清单")
        r,a=send(case,2,"添加水杯",status="error");expect(a,[])
        r,a=send(case,3,"添加水杯");expect(a,["水杯"])
        old,a=send(case,3,"添加水杯");need(r==old,"retry")
        r,a=send(case,4,"添加雨伞");expect(a,["水杯","雨伞"])
        case="alternative_only"
        r,a=send(case,1,"见一份出门清单",predict=True)
        need(log[-1]["request"].get("candidates")==["建一份出门清单"],"verb not forwarded")
        expect(a,None,policy!="direct")
        if policy!="direct":
            r,a=send(case,2,"确认");expect(a,[])
        if policy=="risk":
            case="risk_item"
            r,a=send(case,1,"创建清单")
            r,a=send(case,2,"添加蓝牙寻物贴");expect(a,[],True)
            r,a=send(case,3,"取消");expect(a,[])
        class Old:
            def handle_turn(self,sid,text,perception=None):
                return dict(status="ok",observed=text,session=sid)
        req=build_request(event("back","back-t1","添加水北"),propose("添加水北",[]),offer=True)
        resp=bridge.deliver(Old(),req)
        need(resp["observed"]=="添加水北" and "candidates" in req,"old bridge fallback")
        log.append(dict(version=version,case="handle_turn_only",sequence=len(log)+1,policy=policy,
                        source="stub_legacy",request=req,response=resp,before=None,after=None))
        # Direct evidence of policy limits, not success of an end-to-end system.
        return dict(version=version,policy=policy,protected=policy!="direct")

def run(directory,writer=None):
    count=0
    for ver,pol in (("frozen","direct"),("frozen","selective"),("current","direct"),
                    ("current","selective"),("current","risk")):
        stream=[]
        try:
            result=check(directory,ver,pol,stream)
        finally:
            if writer:
                for e in stream:writer.write(atom(e)+"\n")
                writer.flush()
        print(ver,pol,len(stream),"events", "asked before replace" if result["protected"]
              else "NEGATIVE CONTROL: direct writes before confirmation")
        count+=len(stream)
    print("Contract checks passed; events:",count)
