"""Route one ASR text turn to checklist, playback control, or FAQ."""
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .faq import DEFAULT_FAQ, FaqIndex

_CREATE = re.compile(r"(?:请|麻烦)?(?:帮我|给我|我想)?(?:准备|创建|新建|建|列)(?:个|一[个份])?[^，,。！？!?]{0,28}(?:出门)?清单")
_END = re.compile(r"(?:请|帮我)?(?:结束|关闭)(?:这个|当前)?(?:出门)?清单")
_LIST = re.compile(
    r"(?:(?:请|帮我)?(?:查询|查看|念一下|读一下|读一遍)(?:出门)?清单"
    r"|(?:现在)?(?:出门)?清单(?:里|上)?(?:有|还剩)(?:些)?什么)"
)
_ADD = re.compile(
    r"(?:(?:请|帮我)?(?:加上|加个|添加)(?P<prefix>.+)"
    r"|(?:把|将)(?P<suffix>.+?)(?:也)?(?:加上|加进去|加到(?:出门)?清单(?:里)?))"
)
_REPLACE = re.compile(r"(?:请|帮我)?(?:把|将)(?P<old>.+?)(?:换成|改成)(?P<new>.+)")
_SLOW_COMMANDS = ("慢一点", "慢点", "说慢一点", "放慢语速", "用慢速")
_NORMAL_COMMANDS = ("正常语速", "恢复正常语速")
_REPEAT_COMMANDS = ("再读一遍", "重读", "再说一遍", "再说一次", "重新播放")
_PLAYBACK = {
    **dict.fromkeys(_SLOW_COMMANDS, "slow"),
    **dict.fromkeys(_NORMAL_COMMANDS, "normal"),
    **dict.fromkeys(_REPEAT_COMMANDS, "repeat"),
    "停止播报": "stop",
    "别读了": "stop",
}
_RATE_AND_REPEAT = re.compile(
    "(" + "|".join(_SLOW_COMMANDS + _NORMAL_COMMANDS)
    + r")[,;、]*(" + "|".join(_REPEAT_COMMANDS) + ")"
)
_AMBIGUOUS_ITEMS = {"它", "那个", "这个", "东西", "物品"}
_GENTLE_EMOTIONS = {"anxious", "fear", "fearful", "sad", "angry", "frustrated", "紧张", "焦虑", "害怕", "难过", "生气", "沮丧"}


@dataclass
class Session:
    checklist: list[str] | None = None
    last_reply: str | None = None
    last_reply_style: str = "neutral"
    speech_rate: str = "normal"


class DialogueEngine:
    """Keep active checklists, speech rates, and spoken replies per session."""

    def __init__(
        self, faq_path: Path = DEFAULT_FAQ, *,
        speaker_names: Mapping[str, str] | None = None,
        emotion_threshold: float = 0.75,
        speaker_threshold: float = 0.85,
    ):
        if not self._confident(emotion_threshold, 0) or not self._confident(speaker_threshold, 0):
            raise ValueError("perception thresholds must be numbers between 0 and 1")
        self.faq = FaqIndex(faq_path)
        self.speaker_names = dict(speaker_names or {})
        self.emotion_threshold = emotion_threshold
        self.speaker_threshold = speaker_threshold
        self.sessions: dict[str, Session] = {}

    def handle_turn(
        self, session_id: str, text: str, *,
        perception: Mapping[str, object] | None = None,
    ) -> dict:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        if not isinstance(text, str):
            raise ValueError("text must be a string")

        session = self.sessions.setdefault(session_id, Session())
        result = self._respond(session, text)
        self._adapt_reply(result, perception)
        if result["status"] == "ok" and result["reply_text"] is not None:
            session.last_reply = result["reply_text"]
            session.last_reply_style = result["reply_style"]
        return result

    def _adapt_reply(self, result: dict, perception: Mapping[str, object] | None) -> None:
        if not isinstance(perception, Mapping):
            return
        speaker = perception.get("speaker")
        name = None
        if isinstance(speaker, str) and self._confident(
            perception.get("speaker_confidence"), self.speaker_threshold,
        ):
            name = self.speaker_names.get(speaker)
            if name:
                result["speaker_status"] = "registered"

        if result["route"] not in {"task", "faq"} or result["reply_text"] is None:
            return

        emotion = perception.get("emotion")
        if (
            isinstance(emotion, str)
            and emotion.strip().casefold() in _GENTLE_EMOTIONS
            and self._confident(perception.get("emotion_confidence"), self.emotion_threshold)
        ):
            result["reply_style"] = "gentle"
            result["speech_rate"] = "slow"
            result["reply_text"] = "我们慢慢来。" + result["reply_text"]
        if name:
            result["reply_text"] = f"{name}，{result['reply_text']}"

    @staticmethod
    def _confident(value: object, threshold: float) -> bool:
        return isinstance(value, (float, int)) and not isinstance(value, bool) and threshold <= value <= 1

    def _respond(self, session: Session, text: str) -> dict:
        utterance = unicodedata.normalize("NFKC", text).strip(" \t\r\n，,。！？!?.；;")
        compact = re.sub(r"\s+", "", utterance)

        if not compact:
            return self._result(session, None, "我没听清，请再说一遍。", clarify=True)

        playback = self._playback(session, compact)
        if playback is not None:
            return playback
        checklist = self._checklist(session, compact)
        if checklist is not None:
            return checklist

        entry, score = self.faq.match(utterance)
        if entry is None:
            return self._result(
                session, "faq", "我没找到可靠的答案。请补充要问的设备、车站或服务名称。",
                clarify=True, faq_score=round(score, 4),
            )
        return self._result(
            session, "faq", entry.answer, faq_score=round(score, 4),
            faq={
                "id": entry.id,
                "source": entry.source,
                "source_url": entry.source_url,
                "scope": entry.scope,
                "verified_on": entry.verified_on,
            },
        )

    def _playback(self, session: Session, text: str) -> dict | None:
        text = text.removeprefix("请")
        combined = _RATE_AND_REPEAT.fullmatch(text)
        phrases = combined.groups() if combined else re.split(r"[,;、]+", text)
        actions = [_PLAYBACK.get(phrase) for phrase in phrases]
        if None in actions:
            return None
        if actions == ["stop"]:
            return self._result(session, "playback", action="stop")
        if actions == ["repeat"]:
            return self._repeat(session)
        if actions[0] in {"slow", "normal"} and actions[1:] in ([], ["repeat"]):
            session.speech_rate = actions[0]
            if len(actions) == 2:
                return self._repeat(session)
            return self._result(session, "playback", action="set_rate")
        return self._result(
            session, "playback", "请一次说一个播报指令，或者说慢一点，再读一遍。", clarify=True,
        )

    def _repeat(self, session: Session) -> dict:
        if session.last_reply is None:
            return self._result(
                session, "playback", "目前没有可以重读的回复。", clarify=True,
            )
        return self._result(
            session, "playback", action="repeat", repeat_text=session.last_reply,
            reply_style=session.last_reply_style,
        )

    def _checklist(self, session: Session, text: str) -> dict | None:
        if _CREATE.fullmatch(text):
            if session.checklist is not None:
                return self._result(
                    session, "task", "已有一份出门清单，你可以继续添加物品。", clarify=True,
                )
            session.checklist = []
            return self._result(session, "task", "已创建出门清单。你想带什么？")

        end = _END.fullmatch(text)
        show = _LIST.fullmatch(text)
        add = _ADD.fullmatch(text)
        replace = _REPLACE.fullmatch(text)
        if not any((end, show, add, replace)):
            return None

        items = session.checklist
        if items is None:
            return self._result(
                session, "task", "现在没有打开的清单。你可以说，帮我建个出门清单。",
                clarify=True,
            )
        if end:
            session.checklist = None
            return self._result(session, "task", "已结束出门清单。")
        if show:
            reply = f"清单里有{'、'.join(items)}。" if items else "清单现在是空的。"
            return self._result(session, "task", reply)
        if add:
            item = add["prefix"] or add["suffix"]
            if not self._valid_item(item):
                return self._result(session, "task", "请一次说出一个具体物品。", clarify=True)
            if item in items:
                return self._result(session, "task", f"清单里已经有{item}。")
            items.append(item)
            return self._result(session, "task", f"已把{item}加到清单里。")

        old, new = replace["old"], replace["new"]
        if not self._valid_item(old) or not self._valid_item(new):
            return self._result(session, "task", "请说清原物品和替换后的物品。", clarify=True)
        if old not in items:
            return self._result(session, "task", f"清单里没有{old}，请确认物品名称。", clarify=True)
        if old == new:
            return self._result(session, "task", f"清单里已经有{new}。")
        if new in items:
            return self._result(session, "task", f"清单里已经有{new}，请确认要怎样修改。", clarify=True)
        items[items.index(old)] = new
        return self._result(session, "task", f"已把{old}换成{new}。")

    @staticmethod
    def _valid_item(item: str) -> bool:
        return 0 < len(item) <= 24 and item not in _AMBIGUOUS_ITEMS and not re.search(
            r"[、,，;；:：。?!！？]|(?:和|以及).+|换成|改成", item,
        )

    @staticmethod
    def _result(
        session: Session, route: str | None, reply: str | None = None, *,
        clarify: bool = False, action: str | None = None, repeat_text: str | None = None,
        faq: dict | None = None, faq_score: float | None = None, reply_style: str = "neutral",
    ) -> dict:
        return {
            "route": route,
            "status": "clarify" if clarify else "ok",
            "reply_text": reply,
            "action": action,
            "repeat_text": repeat_text,
            "speech_rate": session.speech_rate,
            "reply_style": reply_style,
            "speaker_status": "unknown",
            "checklist": list(session.checklist) if session.checklist is not None else None,
            "faq": faq,
            "faq_score": faq_score,
        }
