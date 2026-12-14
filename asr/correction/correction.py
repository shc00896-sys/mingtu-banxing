"""MT-B-1214-R2.1. Deterministic *text* proposals. No ASR, D, network or user state."""
from pathlib import Path
import json
import re
import unicodedata

HERE=Path(__file__).resolve().parent
LEX=json.loads((HERE/"terms.json").read_text(encoding="utf-8"))
R=LEX["rules"]
ONSET=r"(?:请|麻烦)?(?:帮我|给我|我想)?"
CREATE=re.compile(ONSET+r"(?P<action>[\u4e00-\u9fff]{1,2}?)(?:个|一[个份])?(?:出门|出行|旅行|购物|明天出门)?清单[。！!]?")
ADD=re.compile(ONSET+r"(?P<action>[\u4e00-\u9fff]{2})(?P<item>[\u4e00-\u9fff]{1,16})[。！!]?")
SUFFIX=re.compile(ONSET+r"(?:把|将)(?P<item>[\u4e00-\u9fff]{1,16}?)(?:也)?(?:加上|加进去|加到(?:出门)?清单(?:里)?)[。！!]?")
REPLACE=re.compile(ONSET+r"(?:把|将)(?P<old>[\u4e00-\u9fff]{1,16}?)(?:换成|改成)(?P<new>[\u4e00-\u9fff]{1,16})[。！!]?")
QUERY=re.compile(ONSET+r"(?P<action>[\u4e00-\u9fff]{2,3}?)(?:出门)?清单[。！!]?")
GUARD=re.compile(r'[?？“”「」『』‘’"《》、,，;；:：]|不要|不|没|勿|别|取消|算了|停止|确认|确定|第[一二三]|听说|说过|他说|她说|转述|台词|举例|例如|提到|能否|是否|如何|怎么|什么|哪|为何|吗|么|呢|请问|还是|然后|并且|以及|或者|同时|再加|和')
CONTROL={"好","对","是","是的","对的","可以","重读","慢一点","再读一遍"}
NAMES=("村","站","区","县","镇","市","省","路","街","公园","广场","公司","车票")
EXACT={s:k for k,v in LEX["actions"].items() for s in v}

def pronunciations():
    table={}
    for line in (HERE/"sounds.tsv").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"): continue
        sound,chars=line.split("\t")
        for ch in chars: table.setdefault(ch,set()).add(sound)
    return {c:tuple(sorted(v)) for c,v in table.items()}

def _slots(t):
    match=REPLACE.fullmatch(t)
    if match: return "replace", [(x,*match.span(x)) for x in ("old","new")]
    match=SUFFIX.fullmatch(t)
    if match: return "add",[("item",*match.span("item"))]
    # An action is reconsidered only inside a closed command frame. Keep valid verbs.
    for pattern in (QUERY,CREATE):
        match=pattern.fullmatch(t)
        if match:
            verb=match["action"]
            role=EXACT.get(verb)
            if role in ("query","create"): return role,[]
            if pattern is QUERY and CREATE.fullmatch(t): continue
            return "list",[("list",*match.span("action"))]
    match=ADD.fullmatch(t)
    if match:
        a,x=match["action"],match["item"]
        if a not in LEX["actions"]["add"]:
            # Require a recognized right-hand object and lexical support for the verb.
            if x not in LEX["items"] or not any(len(a)==len(v) and sum(i!=j for i,j in zip(a,v))==1
                                                for v in LEX["actions"]["add"]): return "",[]
            return "add",[("add",*match.span("action"))]
        return "add",[("item",*match.span("item"))]
    return "",[]

def _rank(token,role,mode,state,phones):
    isverb=role in ("add","list")
    choices=(LEX["actions"]["create"]+LEX["actions"]["query"] if role=="list"
             else LEX["actions"]["add"] if role=="add" else LEX["items"])
    if token in choices: return [],"in_dictionary"
    if not isverb and (len(token)<2 or token.endswith(NAMES)):return [],"outside_item_scope"
    if role=="old" and mode=="FULL" and state is not None and token in state:
        return [],"exact_existing_item"
    rows=[]
    skip="no_lexical_neighbor"
    for suggestion in choices:
        if len(token)!=len(suggestion):continue
        diff=[(a,b) for a,b in zip(token,suggestion) if a!=b]
        if len(diff)!=1:continue
        text=1-1/len(token)
        sound=None
        support=0.0
        if mode=="DICT":
            if text<R["min_text"]:continue
            score=text
        else:
            a,b=diff[0]
            x,y=phones.get(a,()),phones.get(b,())
            if len(x)!=1 or len(y)!=1:
                skip="unknown_or_polyphonic"
                continue
            # Compare the changed syllable itself. A common prefix alone is insufficient.
            sound=1.0 if x==y else 0.93 if x[0][:-1]==y[0][:-1] else 0.0
            if sound<R["min_phonetic"]:continue
            if mode=="FULL" and role=="old":
                support=R["old_match"] if state is not None and suggestion in state else R["old_absent"]
            w=R["text_weight"]
            score=w*text+(1-w)*sound+support+(R["action_anchor"] if isverb else 0)
        rows.append(dict(word=suggestion,role=role,text_sim=round(text,6),sound=sound,
                         state_delta=support,score=round(score,6),source=mode))
    rows.sort(key=lambda row:(-row["score"],row["word"]))
    return rows,("ranked" if rows else skip)

def propose(raw,snapshot=None,mode="FULL",*,pending=False,phones=None):
    """Read-only pre-turn snapshot. None = no active list. [] = active but empty.
    FULL uses a pre-turn match on the OLD slot. DICT and NOCTX never examine snapshot.
    Passing pending=True is a routing safeguard, not a feature of the comparator.
    """
    if not isinstance(raw,str) or mode not in ("DICT","NOCTX","FULL"):raise ValueError("bad input")
    out=dict(raw_text=raw,scored_text=raw,candidates=[],mode=mode,slots=[],conflict=False,
             reason="out_of_scope",intent="",margin=None)
    if pending:return dict(out,reason="pending")
    if not raw.strip() or len(raw)>R["max_len"]:return dict(out,reason="length")
    t=raw.strip()
    if GUARD.search(unicodedata.normalize("NFKC",t)) or t.rstrip("。!！") in CONTROL:
        return dict(out,reason="guard")
    if mode=="FULL" and snapshot is not None:
        if not isinstance(snapshot,(list,tuple)) or any(type(i)!=str for i in snapshot):
            raise TypeError("read-only list expected")
        snapshot=tuple(snapshot)
    else:snapshot=None
    op,spans=_slots(t)
    if not op:return out
    out["intent"]=op
    out["reason"]="matched"
    if not spans:return out
    if mode!="DICT" and phones is None:phones=pronunciations()
    offset=len(raw)-len(raw.lstrip())
    ranked=[]
    for name,a,b in spans:
        tok=t[a:b]
        rows,why=_rank(tok,name,mode,snapshot,phones)
        out["slots"].append(dict(span=[a+offset,b+offset],heard=tok,role=name,ranking=rows,reason=why))
        for row in rows:
            if row["score"] >= (R["min_text"] if mode=="DICT" else R["min_rank"]):
                line=raw[:a+offset]+row["word"]+raw[b+offset:]
                ranked.append((row["score"],line,name,row["word"]))
    if not ranked:
        out["reason"]=";".join(x["reason"] for x in out["slots"])
        return out
    ranked.sort(key=lambda ent:(-ent[0],ent[1]))
    out["candidates"]=list(dict.fromkeys(row[1] for row in ranked))[:R["case_limit"]]
    best,line,role,word=ranked[0]
    gap=round(best-ranked[1][0],6) if len(ranked)>1 else None
    out["margin"]=gap
    # One proposed edit per alternative. Never silently overrule a possible new item.
    reason=None
    if len(set(z[2] for z in ranked))>1: reason="multiple_slots"
    elif gap is not None and gap<R["min_margin"]:reason="close_scores"
    elif role in ("item","new"):reason="open_item_conflict"
    elif role=="old":
        other=next(s["heard"] for s in out["slots"] if s["role"]=="new")
        if mode!="FULL" or snapshot is None or word not in snapshot:reason="unconfirmed_source"
        elif other in snapshot:reason="target_exists"
        elif other not in LEX["items"]:reason="unknown_target"
    elif mode=="FULL" and EXACT.get(word)=="create" and snapshot is not None:
        reason="already_active"
    if reason:out.update(reason=reason,conflict=True)
    elif best<R["keep_below"]:out["reason"]="weak"
    else:out.update(reason="recommend_only",scored_text=line)
    return out
