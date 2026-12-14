"""Task-keyword timing, independent of the unchanged learned/native baseline."""
import re

from .text import chinese_number

KEYWORD_RATIO = 1.35
KEYWORD_VERSION = "task-keyword-wsola-v1"
_CLOCK = re.compile(r"(?<![\d.A-Za-z])([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
_TIME = re.compile(r"(?:上午|下午|晚上|中午|早上)?[零〇一二两三四五六七八九十0-9]{1,3}点(?:整|半|[零〇一二两三四五六七八九十0-9]{1,3}分)?")


def spoken_time(text):
    for candidate in re.finditer(r'(?<![\d.A-Za-z])(\d{1,2}):(\d{2})(?!\d)', text):
        if int(candidate[1]) > 23 or int(candidate[2]) > 59:
            raise ValueError('invalid 24-hour clock time')
    def replace(m):
        hour, minute = map(int, m.groups())
        tail = "整" if minute == 0 else ("零" if minute < 10 else "") + chinese_number(minute) + "分"
        return chinese_number(hour) + "点" + tail
    return _CLOCK.sub(replace, text)


def has_time(text):
    return bool(_CLOCK.search(text) or _TIME.search(text))


def time_pieces(canonical):
    pieces, offset, number = [], 0, 0
    for m in _TIME.finditer(canonical):
        if m.start() > offset:
            pieces.append({"unit_id": f"time-context-{number+1}", "text": canonical[offset:m.start()], "kind": "context", "critical": False})
        number += 1
        pieces.append({"unit_id": f"time-{number}", "text": m.group(), "kind": "time", "critical": True})
        offset = m.end()
    if canonical[offset:]:
        if pieces and not re.search(r"[\u3400-\u9fffA-Za-z0-9]", canonical[offset:]):
            pieces[-1]["text"] += canonical[offset:]
        else:
            pieces.append({"unit_id": "time-tail", "text": canonical[offset:], "kind": "context", "critical": False})
    if not pieces:
        pieces = [{"unit_id": "time-1", "text": canonical, "kind": "time", "critical": True}]
    return pieces


def keyword_units(prepared, task_type):
    """Separate step markers from actions; other existing task units are retained."""
    if task_type != "steps":
        return prepared
    pieces = []
    for u in prepared:
        match = re.match(r"(第[一二三四五六七八九十百0-9]+步[,，]?)(.+)", u['text'], re.S)
        if u['kind'] == 'step' and match:
            pieces.append({**u, 'unit_id': u['unit_id']+'-marker', 'text': match[1], 'kind': 'context', 'critical': False})
            pieces.append({**u, 'text': match[2]})
        else:
            pieces.append(u)
    offset = 0
    for u in pieces:
        u['start_char'], offset = offset, offset+len(u['text'])
        u['end_char'] = offset
    if len(pieces) > 64:
        raise ValueError('keyword refinement exceeds 64 units')
    return pieces
