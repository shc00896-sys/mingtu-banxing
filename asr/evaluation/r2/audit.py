"""Independent receiver auditor. No imports from the model, scorer, bridge or D.
Rebuilds the metrics from event logs and pinned references; checks all exported rows.
"""
from pathlib import Path
import argparse,csv,hashlib,json,re,statistics,sys,unicodedata,collections,math
import xml.etree.ElementTree as ET
from functools import lru_cache

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[1]
H=SRC/"data"
V=("P0","P3","P3_DICT","P3_FULL","P3_NOCTX","P0_FULL")
def ok(flag,why):
    if not flag:raise ValueError(why)
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def jlines(p):
    with p.open(encoding="utf-8") as f:return [json.loads(i) for i in f]
def ix(seq,*cols):
    a={tuple(x[k] for k in cols):x for x in seq}
    ok(len(a)==len(seq),"duplicate key "+str(cols))
    return a

def characters(t):
    t=unicodedata.normalize("NFKC",t).casefold()
    return "".join(x for x in t if not x.isspace() and unicodedata.category(x)[0]!="P")
def distance(x,y):
    @lru_cache(None)
    def one(i,j):
        if min(i,j)==0:return max(i,j)
        if x[i-1]==y[j-1]:return one(i-1,j-1)
        return 1+min(one(i-1,j-1),one(i-1,j),one(i,j-1))
    return one(len(x),len(y))

def meaning(text):
    # Independent recognition of the command forms in the frozen two-template population.
    # This checks the benchmark only, and is not a new production command parser.
    t="".join(unicodedata.normalize("NFKC",text).strip(" ，,。！？!?.；;").split())
    if re.fullmatch(r"(?:请|帮我)?(?:查询|查看|念一下|读一下|读一遍)(?:出门)?清单",t) or re.fullmatch(
            r"(?:现在)?(?:出门)?清单[里上]?(?:有|还剩)(?:些)?什么",t):return 3,None
    if re.match(r"^(?:请|麻烦)?(?:别|不要|取消|怎么|能否|怎样|不用)",t):return 0,None
    if re.fullmatch(r"(?:请|麻烦)?(?:给我|帮我|我想)?(?:列|建|新建|准备|创建).{0,32}清单",t):return 1,None
    m=re.fullmatch(r"(?:帮我|请)?(?:添加|加上|加个)(.+)",t) or re.fullmatch(
        r"[把将](.+?)(?:也)?(?:加进去|加上|加到(?:出门)?清单里?)",t)
    if m and m[1] not in ("东西","它","那个","这个","物品"):return 2,m[1]
    return 0,None

def quant(v,q):
    if not v:return None
    return round(statistics.median(v) if q==50 else statistics.quantiles(v,n=100,method="inclusive")[q-1],6)
def samecsv(row,k,expected,tag):
    value=row[k]
    if isinstance(expected,(list,dict)) or expected is None:valid=json.loads(value)==expected
    elif isinstance(expected,float):valid=abs(float(value)-expected)<0.00000051
    else:valid=value==str(expected)
    ok(valid,(tag,k,expected,value))

def bench(logs,sc):
    ref=ix(table(H/"aligned_turns.csv"),"uid","route")
    sources=ix(table(H/"groups.csv"),"uid","route")
    clocks=ix(read(H/"aligned_clocks.json")["rows"],"uid","base")
    ids=sorted(set(u for u,r in ref));groups=sorted({u[:-1] for u in ids})
    ok(len(groups)==24 and len(ids)==72 and len(sources)==48 and len(ref)==144,"reference coverage")
    ok(len({v["pcm_sha256"] for v in clocks.values()})==72 and set(clocks)==set(ref),"input pairing")
    first=ix(jlines(logs/"events.jsonl"),"uid","variant")
    grid={(u,v)for u in ids for v in V}
    ok(set(first)==grid,"missing variant in raw log")
    mx=ix(table(sc/"main.csv"),"uid","variant");aux=ix(table(sc/"diagnostic.csv"),"uid","variant")
    ok(set(mx)=={(u,v)for u in ids for v in V[:-1]},"360 rows including P3_NOCTX required")
    ok(set(aux)=={(u,V[-1])for u in ids},"P0 auxiliary required");mx.update(aux)
    task=ix(table(sc/"groups_scored.csv"),"group","variant")
    ok(set(task)=={(g,v)for g in groups for v in V},"tasks missing")
    summary=ix(table(sc/"metrics.csv"),"variant")
    options=ix(table(sc/"downstream.csv"),"variant")
    ok(set(summary)==set(options)=={(v,) for v in V},"variant coverage")
    results={};outcomes={}
    for v in V:
        base=v.split("_")[0]; tally=collections.Counter(); a=[];b=[];together=set()
        route="FULL" if v.endswith("FULL") else v.split("_")[1] if "_" in v else None
        for g in groups:
            current={policy:dict(items=None,pending=False) for policy in ("direct","selective")}
            failures={"direct":[],"selective":[]};valid_top=True
            item=meaning(ref[g+"2",base]["target"])[1]
            ok(item and meaning(ref[g+"1",base]["target"])[0]==1 and
               meaning(ref[g+"3",base]["target"])[0]==3,"script grammar")
            for t in (1,2,3):
                uid=g+str(t);key=uid,v
                e=first[key];s=ref[uid,base];clk=clocks[uid,base]
                src=s["B17_EP_raw"];p=e["proposal"];z=p["scored_text"];c=p["candidates"]
                check=mx[key]
                ok((e["raw"],e["status"],e["base"])==(src,s["B17_EP_asr_status"],base),key)
                ok(e["exception"] is None and p["raw_text"]==src and p["mode"]==route,key)
                ok(clk["pcm_sha256"]==e["pcm_sha256"],key)
                for col in ("sample_start","sample_stop","pcm_sha256"):
                    ok(clocks[uid,"P0"][col]==clocks[uid,"P3"][col],key)
                ok(e["asr_ns"]==int(s["B17_EP_ns"])==clk["stop_ns"]-clk["start_ns"],key)
                ok(e["observed_before"]==current["direct"] and
                   e["observed_before"]==first[uid,base]["observed_before"],"snapshot "+str(key))
                inputs=[] if not route else ["raw","snapshot"] if route=="FULL" else ["raw"]
                ok(e["input_fields"]==inputs,"inference field leakage")
                ok(len(c)<=3 and len(c)==len(set(c)) and all(isinstance(x,str) and x.strip() for x in c)
                   and src not in c and (z==src or z in c),key)
                if not route:ok(not c and z==src and e["post_ns"] is None,key)
                else:ok(type(e["post_ns"]) is int and e["post_ns"]>=0,key);b.append(e["post_ns"]/1e6)
                if route!="FULL":
                    for sl in p["slots"]:
                        for rr in sl["ranking"]:
                            ok(not rr["state_delta"] and (route!="DICT" or rr["sound"] is None),key)
                a.append(e["asr_ns"]/1e6)
                gold=characters(s["target"])
                pre=meaning(src);post=meaning(z);want=(t,item if t==2 else None)
                r0=distance(gold,characters(src));r1=distance(gold,characters(z))
                live=e["status"]=="ok"
                m0=pre==want and live;m1=post==want and live
                ch=src!=z;valid_top&=m1
                action=int(post[0]==t and live);obj=int(post[1]==item and live) if t==2 else ""
                risk=any(pre[i]==want[i]!=post[i] for i in ([0,1] if t==2 else [0]))
                hit=any(meaning(x)==want for x in c)
                flip=("good" if m0 else "bad")+"_to_"+("good" if m1 else "bad") if ch else "unchanged"
                ok(int(s["B17_EP_key"])==int(m0),key)
                test=dict(raw_text=src,scored_text=z,candidates=c,base=base,script=s["target"],
                   asr_ms=a[-1],post_ms=b[-1] if route else "",reference_chars=len(gold),
                   edits_raw=r0,edits=r1,status=e["status"],semantic_raw=int(m0),semantic=int(m1),
                   action=action,item=obj,change=flip,conflict_keep=int(p["conflict"] and not ch),
                   worse=int(r1>r0 or risk),candidate_hit=int(hit),rescue_candidate=int(hit and not m0),
                   backup_only=int(not m1 and hit),reason=p["reason"],snapshot=current["direct"]["items"])
                tally.update({flip:1,"n":1,"chars":len(gold),"edits":r1,"action":action,
                    "action_n":1,"item":obj or 0,"item_n":int(t==2),"key_slots":action+(obj or 0),
                    "slots_n":1+int(t==2),"semantic":int(m1),"base_ok":int(m0),"worse":int(r1>r0 or risk),
                    "conflict_keep":test["conflict_keep"],"with_candidates":int(bool(c)),
                    "rescue_candidate":int(not m0 and hit),"baseline_misses":int(not m0),
                    "backup_only":int(not m1 and hit),"exceptions":int(not live)})
                prior=[None,[],[item]][t-1];target=[] if t==1 else [item]
                answer=["已创建出门清单。你想带什么？","已把"+item+"加到清单里。","清单里有"+item+"。"][t-1]
                for policy in current:
                    tr=e[policy];req=tr["request"];res=tr["response"]
                    before=tr["before"]["items"];after=tr["after"]["items"]
                    ok(tr["before"]==current[policy] and after==res["checklist"],("state",key))
                    ok(req["text"]==src and req["status"]==e["status"],key)
                    expected=c if policy=="selective" and not current[policy]["pending"] else []
                    ok(req.get("candidates",[])==expected and
                       set(req)==({"session_id","turn_id","text","status"}|({"candidates"} if expected else set())),key)
                    ok(req["turn_id"]==res["turn_id"] and req["session_id"]==res["session_id"],key)
                    current[policy]=tr["after"]
                    passed=live and before==prior and after==target and res["status"]=="ok" and res["route"]=="task" and res["reply_text"]==answer
                    if not passed:failures[policy].append(t)
                    wrong=before!=after and (after!=target or t==3)
                    calc=dict(before=before,after=after,code=res["status"],step=int(passed),
                         wrong_write=int(wrong),extra=int("confirmation" in res),clarify=int(res["status"]=="clarify"),
                         reply=res["reply_text"],request=req)
                    for k,w in calc.items():
                        name=policy+"_"+k;test[name]=w
                        if type(w)==int:tally[name]+=w
                    if policy=="direct":
                        ok(int(passed)==int(s["B17_EP_step"]) and before==json.loads(s["B17_EP_before"]) and
                           after==json.loads(s["B17_EP_after"]) and res["status"]==s["B17_EP_d_status"] and
                           res["reply_text"]==s["B17_EP_reply"],("historical",key))
                ok(set(check)==set("uid variant raw_text scored_text candidates asr_ms post_ms script edits semantic_raw semantic action item change worse rescue_candidate direct_step selective_step".split()),key)
                for col in set(check)-{"uid","variant"}:samecsv(check,col,test[col],key)
            tally["groups"]+=1;tally["top_all"]+=int(valid_top)
            line=task[g,v]
            samecsv(line,"top_all",int(valid_top),g)
            for policy,errors in failures.items():
                tally[policy+"_complete"]+=int(not errors)
                samecsv(line,policy+"_complete",int(not errors),g)
                samecsv(line,policy+"_first_error",min(errors) if errors else "",g)
                samecsv(line,policy+"_final",current[policy]["items"],g)
                if policy=="direct":
                    ok(int(not errors)==int(sources[g,base]["B17_EP_complete"]),g)
                    if not errors:together.add(g)
        out={k:tally[k] for k in ("n chars edits action action_n item item_n key_slots slots_n semantic base_ok top_all groups good_to_bad worse bad_to_good bad_to_bad good_to_good unchanged conflict_keep with_candidates rescue_candidate baseline_misses backup_only exceptions direct_step direct_wrong_write direct_extra direct_clarify direct_complete selective_step selective_wrong_write selective_extra selective_clarify selective_complete").split()}
        out["cer_pct"]=round(tally["edits"]*100/tally["chars"],4)
        for name,sample in (("asr",a),("post",b)):
            out[name+"_n"]=len(sample)
            for q in (50,95):out[name+"_p%d_ms"%q]=quant(sample,q) if sample else ""
        ok(set(out)==set(summary[v,])-{"variant"},"summary column mismatch")
        for k,val in out.items():samecsv(summary[v,],k,val,v)
        for k in options[v,]:
            if k!="variant":samecsv(options[v,],k,out[k],v)
        results[v]=out;outcomes[v]=together
    pairs=ix(table(sc/"paired_time.csv"),"uid");ok(len(pairs)==72,"paired deltas")
    pairs_all=collections.defaultdict(list)
    for uid in ids:
        def num(v,m="post_ns"):return first[uid,v][m]
        delta=dict(asr_delta_ms=(num("P3","asr_ns")-num("P0","asr_ns"))/1e6,
            full_minus_noctx_ms=(num("P3_FULL")-num("P3_NOCTX"))/1e6,
            full_minus_dict_ms=(num("P3_FULL")-num("P3_DICT"))/1e6)
        for k,f in (("full_text_diff","scored_text"),("full_cand_diff","candidates")):
            delta[k]=int(first[uid,"P3_FULL"]["proposal"][f]!=first[uid,"P3_NOCTX"]["proposal"][f])
        for k,x in delta.items():
            pairs_all[k].append(x);samecsv(pairs[uid,],k,x,uid)
    pairs_all={k:[quant(v,50),quant(v,95)] if k.endswith("_ms") else sum(v) for k,v in pairs_all.items()}
    both=outcomes["P0"]&outcomes["P3"]
    return dict(metrics=results,pairs=pairs_all,
       paired_tasks=dict(both=len(both),only_P3=len(outcomes["P3"]-both),only_P0=len(outcomes["P0"]-both),
                         neither=sorted(set(groups)-outcomes["P0"]-outcomes["P3"])))

def stress(logs,sc):
    tests=ix(read(H/"stress_cases.json"),"id")
    seq=ix(jlines(logs/"stress.jsonl"),"id","mode")
    sheet=ix(table(sc/"stress_detail.csv"),"case","mode")
    totals=ix(table(sc/"stress_summary.csv"),"mode")
    modes=("DICT","FULL","NOCTX")
    ok(set(seq)==set(sheet)=={(c[0],m) for c in tests for m in modes},"stress missing")
    output={}
    for m in modes:
        bad=[];fixed=[];s=collections.Counter()
        for ident, in tests:
            orig=tests[ident,];e=seq[ident,m];p=e["proposal"];z=sheet[ident,m]
            a=orig["text"];b=p["scored_text"];r=orig["reference"]
            ok(e["raw"]==a and e["fixture"]==orig["items"] and p["raw_text"]==a,"stress input")
            ok(e["pending"]==orig["pending"] and b in [a]+p["candidates"],ident)
            if a==r and b!=r:bad.append(ident)
            if a!=r and b==r:fixed.append(ident)
            check=dict(was_ok=int(a==r),top=int(b==r),repaired=int(a!=r==b),
                     damaged=int(a==r!=b),candidate_hit=int(a!=r and r in p["candidates"]),
                     only_option=int(b!=r and r in p["candidates"]),conflict_keep=int(p["conflict"] and b==a))
            s.update(check);s["n"]+=1
            check.update(category=orig["category"],state=e["fixture"],pending=int(e["pending"]),
                  raw_text=a,scored_text=b,reference=r,candidates=p["candidates"],reason=p["reason"],
                  post_ms="" if e["post_ns"] is None else e["post_ns"]/1e6)
            for col,val in check.items():samecsv(z,col,val,ident)
        for k,val in s.items():samecsv(totals[m,],k,val,m)
        output[m]={**s,"new_errors":bad,"repairs":fixed}
    return output

def contracts(logs):
    events=jlines(logs/"contracts.jsonl")
    runs=collections.defaultdict(list)
    for row in events:
        runs[row["version"]+"/"+row["policy"]].append(row)
    ok(set(runs)=={"frozen/direct","frozen/selective","current/direct","current/selective","current/risk"},
       "D versions incomplete")
    result={}
    for tag,run in runs.items():
        protected=not tag.endswith("/direct")
        cases=collections.defaultdict(list)
        for x in run:
            cases[x["case"]].append(x)
            if x["source"]=="B_FULL":
                ok(x["request"]["text"]==x["decision"]["raw_text"],tag)
            if x["request"]["status"]!="ok":
                ok(not x["request"]["text"] and "candidates" not in x["request"] and
                   x["response"]["status"]=="skipped" and x["after"]["items"]==x["before"]["items"]
                   and not x["after"]["pending"],"timeout")
        for case in ("confirm","cancel"):
            seq=cases[case]
            ok(seq[2]["before"]["items"]==["水杯"] and seq[2]["after"]["pending"]==protected,case)
            end=["雨伞"] if case=="confirm" or not protected else ["水杯"]
            ok(seq[-1]["after"]["items"]==end and end[0] in seq[-1]["response"]["reply_text"],case)
            delta=[i for i,x in enumerate(seq) if i>=2 and x["before"]["items"]!=x["after"]["items"]]
            ok(delta==([2] if not protected else [3] if case=="confirm" else []),case)
            if protected:
                ok(seq[3]["request"]==seq[4]["request"] and seq[3]["response"]==seq[4]["response"],case)
        conflict=cases["two_writes"]
        ok(conflict[1]["request"].get("candidates")==["添加水杯"] and
           conflict[-1]["after"]["items"]==(["水杯"] if protected else ["水北"]),"conflict")
        ok(cases["retry_add"][-1]["after"]["items"]==["水杯","雨伞"],tag)
        ok(cases["different_session"][0]["after"]["items"] is None,"session isolation")
        ok(cases["equivalent"][-1]["after"]["items"]==["雨伞"],tag)
        ok(cases["handle_turn_only"][0]["response"]["observed"]=="添加水北",tag)
        result[tag]=dict(events=len(run),cases=len(cases),prompt_before_replace=protected,
                         cancel_retained_original=cases["cancel"][-1]["after"]["items"]==["水杯"])
    return result

def draw(result,out):
    """Standalone statistical plot generated from recomputed values. No external resources."""
    out.mkdir(parents=True,exist_ok=False)
    root=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="2160",height="1200",viewBox="0 0 2160 1200")
    def rect(x,y,w,h,fill):
        ET.SubElement(root,"rect",x=str(x),y=str(y),width=str(w),height=str(h),fill=fill)
    def label(x,y,s,size=39,color="#233548",weight="400"):
        ET.SubElement(root,"text",x=str(x),y=str(y),fill=color,style="font:"+weight+" "+
                      str(size)+"px 'Microsoft YaHei','Noto Sans CJK SC',sans-serif").text=s
    rect(0,0,2160,1200,"#FFFFFF")
    label(95,122,"同一批合成命令，多少组能连续完成三步？",65,"#763400","700")
    label(95,207,"电脑冻结转写重放    B17_EP    12 种音色，72 条命令，24 组三轮    MT-B-1214-R2.1",37)
    label(95,332,"路径",38);label(510,332,"D 实收原文，三轮均成功的组数",38)
    label(1310,332,"首选语义",38);label(1600,332,"改坏 / 原对",38);label(1880,332,"附加耗时",38)
    for n,v in enumerate(V[:-1]):
        y=452+n*120;r=result["metrics"][v];val=r["direct_complete"]
        label(95,y,v,41,"#793500","600")
        rect(510,y-39,510,40,"#F6EDE6")
        rect(510,y-39,510*val/r["groups"],40,"#B24A10" if v=="P0" else "#14685E")
        label(1060,y,str(val)+"/"+str(r["groups"]))
        label(1310,y,str(r["semantic"])+"/"+str(r["n"]))
        label(1600,y,str(r["good_to_bad"])+"/"+str(r["base_ok"]) if r["post_n"] else "未启用")
        label(1880,y,str(r["post_p50_ms"]) if r["post_n"] else "未启用")
    label(95,1054,"附加耗时为本机规则处理 P50（毫秒）。去掉清单的消融只改变状态输入。",36)
    label(95,1125,"按组对齐原始事件复算。一次会话从空状态开始，直接执行与候选验证分别记录。",35)
    (out/"paired.svg").write_bytes(ET.tostring(root,encoding="utf-8",xml_declaration=True))
    (out/"report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def verify():
    """Check original R2 rows, then recompute paired results. No native libraries needed."""
    release=read(SRC/"public.json")
    for rel,h in release["sha256_lf"].items():
        src=ROOT/rel
        ok(src.resolve().is_relative_to(ROOT) and src.is_file(),"missing: "+rel)
        got=hashlib.sha256(src.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        ok(got==h,"file mismatch: "+rel)
    report=bench(H,H)
    report.update(stress=stress(H,H),interfaces=contracts(H))
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,help="write report.json and paired.svg in a NEW directory")
    args=parser.parse_args()
    report=verify()
    if args.out:
        draw(report,args.out)
    for path,row in report["metrics"].items():
        print(path, "semantic",row["semantic"],"/",row["n"],"edits",row["edits"],"/",row["chars"],
              "direct",row["direct_complete"],"selective",row["selective_complete"],"of",row["groups"])
    print("Text stress:", {k:v["top"] for k,v in report["stress"].items()})
    print("PASS: 360 main + 72 diagnostic, 138 stress, 173 interface events")
