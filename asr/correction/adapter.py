"""B 只交原文与建议。默认不发备选，绝不向 D 发送 partial_text。"""
def build_request(event, decision=None, *, offer=False, pending=False):
    if event.get("event") != "turn":
        return None
    sid, tid = event.get("session_id"), event.get("turn_id")
    if any(not isinstance(v, str) or not v.strip() for v in (sid, tid)):
        raise ValueError("missing session_id/turn_id")
    status = event.get("status")
    text = event.get("text")
    ok = (event.get("deliver_to_d") is True and status == "ok"
          and event.get("d_status", "ok") == "ok" and isinstance(text,str) and text.strip())
    if not ok:
        code = event.get("d_status",status)
        if not isinstance(code,str) or not code.strip() or code=="ok":
            code = "empty" if status == "ok" and not text else "error"
        return dict(session_id=sid,turn_id=tid,status=code,text="")
    req=dict(session_id=sid,turn_id=tid,status="ok",text=text)
    if event.get("perception") is not None:
        req["perception"]=event["perception"]
    if offer and decision and not pending:
        if decision.get("raw_text") != text:
            raise ValueError("decision is for a different turn text")
        source=decision["candidates"]
        if not isinstance(source,(list,tuple)):
            raise ValueError("candidates must be an array")
        out=[]
        for line in source:
            if not isinstance(line,str) or not line.strip(): raise ValueError("empty suggestion")
            if line!=text and line not in out: out.append(line)
        if len(out)>3 or decision.get("scored_text",text) not in [text]+out:
            raise ValueError("unsafe candidate list")
        if out: req["candidates"]=out
    return req
