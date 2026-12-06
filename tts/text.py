"""Conservative Chinese text preparation; retain raw text in the response."""
import re
import unicodedata

_DIGITS = "零一二三四五六七八九"
_PHONE = re.compile(r"(?<![\d.A-Za-z])(?:1\d{10}|0\d{2,3}[- ]?\d{7,8}|(?:电话|热线)\s*[:：]?\s*\d{3,5})(?![\dA-Za-z])")
_STEP = re.compile(r"(?m)(^|[。；;\n])\s*(\d{1,2})[.、)）](?!\d)\s*")


def chinese_number(number: int) -> str:
    if not 0 <= number < 100:
        raise ValueError("only two-digit step numbers are supported")
    if number < 10:
        return _DIGITS[number]
    tens, ones = divmod(number, 10)
    return ("" if tens == 1 else _DIGITS[tens]) + "十" + (_DIGITS[ones] if ones else "")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip()
    text = _STEP.sub(lambda m: m[1] + "第" + chinese_number(int(m[2])) + "步，", text)
    text = _PHONE.sub(lambda m: re.sub(r"\d", lambda d: _DIGITS[int(d[0])], m[0]), text)
    text = re.sub(r"(?<![\d.A-Za-z])(?:12306|12345|110|119|120)(?![\d.A-Za-z])",
                  lambda m: " ".join(_DIGITS[int(x)] for x in m[0]), text)
    text = re.sub(r"(?<![\d.])(\d{1,2})(?=件|个|步|分钟|秒)", lambda m: chinese_number(int(m[1])), text)
    text = text.replace("#", "井号")
    return re.sub(r"[ \t]+", " ", text)


def prepare(text: str, *, optimized: bool = True, max_chars: int = 48) -> list[dict]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if len(text) > 4000:
        raise ValueError("text is limited to 4000 characters per request")
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 8:
        raise ValueError("max_chars must be an integer of at least 8")
    if not optimized:
        return [{"text": text.strip(), "pause_ms": 0}]
    normalized = normalize(text)
    if not re.search(r"[\u3400-\u9fffA-Za-z0-9]", normalized):
        raise ValueError("text contains no speakable content")
    # Real silence is inserted after synthesis; '#' is never used as a pause token.
    chunks = re.findall(r"[^。！？!?；;\n、]+[。！？!?；;\n、]?", normalized)
    result = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        punctuation = chunk[-1]
        pause = 320 if punctuation in "。！？!?；;\n" else 180 if punctuation == "、" else 0
        while len(chunk) > max_chars:
            split = max(chunk.rfind("，", 0, max_chars + 1), chunk.rfind(",", 0, max_chars + 1))
            cut = split + 1 if split >= max_chars // 2 else max_chars
            result.append({"text": chunk[:cut], "pause_ms": 150})
            chunk = chunk[cut:].strip()
        if chunk:
            result.append({"text": chunk, "pause_ms": pause})
    if not result:
        raise ValueError("text contains no speakable content")
    result[-1]["pause_ms"] = 0
    return result
