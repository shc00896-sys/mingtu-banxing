"""Map B events to the formal D handle_turn interface and preserve the older request API."""

import time


def deliver(engine, request):
    sid = request["session_id"]
    status = request.get("status", "ok")
    if hasattr(engine, "handle_request"):
        return engine.handle_request(request)
    start = time.perf_counter()
    if status == "ok":
        result = engine.handle_turn(
            sid, request["text"], perception=request.get("perception")
        )
    else:
        session = engine.sessions.get(sid)
        result = dict(
            status="skipped",
            route=None,
            action=None,
            reply_text=None,
            repeat_text=None,
            checklist=None
            if session is None or session.checklist is None
            else list(session.checklist),
            speech_rate=getattr(session, "speech_rate", "normal"),
        )
    return dict(
        result,
        asr_status=status,
        turn_id=request.get("turn_id"),
        session_id=sid,
        dialogue_ms=round((time.perf_counter() - start) * 1000, 3),
    )
