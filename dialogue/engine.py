"""Route one ASR text turn to checklist, playback control, or FAQ."""
import re
import time
import unicodedata
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from .checklist import (
    COMMON_CHECKLIST_ITEMS, ChecklistPlan, is_compound_change, is_non_command, plan_checklist,
)
from .faq import DEFAULT_FAQ, FaqIndex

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
_GENTLE_EMOTIONS = {"anxious", "fear", "fearful", "sad", "angry", "frustrated", "紧张", "焦虑", "害怕", "难过", "生气", "沮丧"}


CONFIRMATION_POLICIES = ("direct", "always", "selective", "risk")
_MAX_ALTERNATIVES = 3
_RECENT_TURNS = 16
_CONFIRM = {"确认", "确定", "是", "是的", "对", "对的"}
_CANCEL = {"取消", "不", "不是", "否", "不对", "不用了", "不确认"}
_OPTION_NUMBERS = {"第一项": 0, "第一种": 0, "第二项": 1, "第二种": 1}
# Same-tone characters observed in the board recordings. Use spoken hints to
# distinguish the spellings when the confirmation is read by TTS.
_ITEM_HOMOPHONE_GROUPS = ({"帽": "帽子的帽", "冒": "冒险的冒"},)


def _normalize(text: str) -> tuple[str, str]:
    utterance = unicodedata.normalize("NFKC", text).strip(" \t\r\n，,。！？!?.；;")
    return utterance, re.sub(r"\s+", "", utterance)


def _item_homophone_hint(heard: str, item: str) -> str | None:
    if len(heard) != len(item):
        return None
    differences = [(a, b) for a, b in zip(heard, item) if a != b]
    if len(differences) != 1:
        return None
    heard_character, item_character = differences[0]
    return next(
        (group[item_character] for group in _ITEM_HOMOPHONE_GROUPS
         if heard_character in group and item_character in group),
        None,
    )


@dataclass(frozen=True)
class PendingEdit:
    before: tuple[str, ...] | None
    options: tuple[ChecklistPlan, ...]
    ask_for_item: bool = False
    require_explicit_confirmation: bool = False


@dataclass
class Session:
    checklist: list[str] | None = None
    last_reply: str | None = None
    last_reply_style: str = "neutral"
    speech_rate: str = "normal"
    pending_edit: PendingEdit | None = None
    recent_results: dict[str, dict] = field(default_factory=dict)

    def snapshot(self) -> tuple[str, ...] | None:
        return None if self.checklist is None else tuple(self.checklist)


class DialogueEngine:
    """Keep active checklists, speech rates, and spoken replies per session."""

    def __init__(
        self, faq_path: Path = DEFAULT_FAQ, *,
        speaker_names: Mapping[str, str] | None = None,
        emotion_threshold: float = 0.75,
        speaker_threshold: float = 0.85,
        confirmation_policy: str = "direct",
        slot_recovery: bool = True,
    ):
        if confirmation_policy not in CONFIRMATION_POLICIES:
            raise ValueError(f"unknown confirmation policy: {confirmation_policy}")
        self.confirmation_policy = confirmation_policy
        self.slot_recovery = slot_recovery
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
        candidates: Sequence[str | Mapping[str, object]] | None = None,
    ) -> dict:
        self._validate_session_id(session_id)
        if not isinstance(text, str):
            raise ValueError("text must be a string")

        session = self.sessions.setdefault(session_id, Session())
        alternatives = () if self.confirmation_policy == "direct" else self._alternatives(candidates)
        result = self._respond(session, text, alternatives)
        self._adapt_reply(result, perception)
        if result["status"] == "ok" and result["reply_text"] is not None:
            session.last_reply = result["reply_text"]
            session.last_reply_style = result["reply_style"]
        return result

    def handle_request(self, request: Mapping[str, object]) -> dict:
        """Accept the B-to-D event without executing text from failed ASR turns."""
        started = time.perf_counter()
        session_id = request["session_id"]
        self._validate_session_id(session_id)
        status = request.get("asr_status", request.get("status", "ok"))
        if not isinstance(status, str) or ("status" in request and request["status"] != status):
            raise ValueError("ASR status must be a string and agree with status")
        turn_id = request.get("turn_id")
        cache_key = turn_id if isinstance(turn_id, str) and turn_id else None
        session = self.sessions.get(session_id)
        if cache_key and session is not None and cache_key in session.recent_results:
            return deepcopy(session.recent_results[cache_key])

        if status == "ok":
            result = self.handle_turn(
                session_id, request["text"], perception=request.get("perception"),
                candidates=request.get("candidates"),
            )
        else:
            if session is not None:
                session.pending_edit = None
            result = self._result(session or Session(), None)
            result["status"] = "skipped"
        result.update(
            asr_status=status, session_id=session_id, turn_id=turn_id,
            dialogue_ms=round((time.perf_counter() - started) * 1000, 3),
        )
        if cache_key:
            recent = self.sessions.setdefault(session_id, Session()).recent_results
            recent[cache_key] = deepcopy(result)
            if len(recent) > _RECENT_TURNS:
                del recent[next(iter(recent))]
        return result

    @staticmethod
    def _validate_session_id(session_id: object) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")

    @staticmethod
    def _alternatives(
        candidates: Sequence[str | Mapping[str, object]] | None,
    ) -> tuple[str, ...]:
        if candidates is None:
            return ()
        if not isinstance(candidates, (list, tuple)):
            raise ValueError("candidates must be an array of strings or objects with text")
        alternatives = []
        for candidate in candidates[:_MAX_ALTERNATIVES]:
            value = candidate.get("text") if isinstance(candidate, Mapping) else candidate
            if not isinstance(value, str):
                raise ValueError("each candidate must have string text")
            if value:
                alternatives.append(value)
        return tuple(alternatives)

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

    def _respond(self, session: Session, text: str, alternatives: tuple[str, ...]) -> dict:
        utterance, compact = _normalize(text)
        if not compact:
            session.pending_edit = None
            return self._result(session, None, "我没听清，请再说一遍。", clarify=True)

        pending = session.pending_edit
        session.pending_edit = None
        if pending is not None:
            resolution = self._resolve_pending(session, pending, text, compact, alternatives)
            if resolution is not None:
                return resolution

        playback = self._playback(session, compact)
        if playback is not None:
            return playback

        before = session.snapshot()
        protect = self.confirmation_policy != "direct"
        primary = plan_checklist(before, compact)
        read_only = primary is not None and primary.operation is None and not primary.clarify
        if protect and not read_only and (is_non_command(text, compact) or is_compound_change(compact)):
            return self._result(session, "task", "要修改清单，请一次说出一个操作和物品。", clarify=True)
        if primary is not None:
            if primary.operation is not None and protect:
                decision = self._select_edit(session, before, primary, alternatives)
                if decision is not None:
                    return decision
            return self._apply_plan(session, primary)

        entry, score = self.faq.match(utterance)
        if entry is not None:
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
        if protect:
            decision = self._select_edit(session, before, None, alternatives)
            if decision is not None:
                return decision
        return self._result(
            session, "faq", "我没找到可靠的答案。请补充要问的设备、车站或服务名称。",
            clarify=True, faq_score=round(score, 4),
        )

    def _select_edit(
        self, session: Session, before: tuple[str, ...] | None,
        primary: ChecklistPlan | None, alternatives: tuple[str, ...],
    ) -> dict | None:
        options = [primary] if primary is not None else []
        conflicts_with_write = False
        for raw in alternatives:
            _, compact = _normalize(raw)
            if is_non_command(raw, compact) or is_compound_change(compact):
                conflicts_with_write = True
                continue
            plan = plan_checklist(before, compact)
            if plan is None:
                continue
            if plan.operation is None:
                conflicts_with_write = True
            elif plan not in options:
                options.append(plan)

        if not options:
            return None
        if len(options) > 2:
            if self.confirmation_policy == "risk" and self.slot_recovery and all(
                plan.operation == "add" for plan in options
            ):
                return self._ask_edit(session, before, options, "multiple_items", ask_for_item=True)
            return self._result(session, "task", "我听到多种可能，请重新说出清单操作和物品。", clarify=True)

        unfamiliar_add = (
            self.confirmation_policy == "risk" and len(options) == 1
            and options[0].operation == "add" and options[0].item not in COMMON_CHECKLIST_ITEMS
        )
        if primary is None:
            reason = "alternative_only"
        elif len(options) > 1 or conflicts_with_write:
            reason = "candidate_conflict"
        elif self.confirmation_policy == "always":
            reason = "all_writes"
        elif primary.operation in {"replace", "end"}:
            reason = "high_impact"
        elif unfamiliar_add:
            reason = "unfamiliar_item"
        else:
            return None
        return self._ask_edit(
            session, before, options, reason, ask_for_item=unfamiliar_add and self.slot_recovery,
        )

    def _ask_edit(
        self, session: Session, before: tuple[str, ...] | None,
        options: list[ChecklistPlan], reason: str, *, ask_for_item: bool = False,
        item_hint: str | None = None,
    ) -> dict:
        session.pending_edit = PendingEdit(
            before, tuple(options), ask_for_item, require_explicit_confirmation=item_hint is not None,
        )
        if item_hint is not None:
            reply = f"你说的是{options[0].item}吗？是{item_hint}。请说确认或取消。"
        elif ask_for_item and len(options) == 1:
            reply = (
                f"我听到的物品是{options[0].item}。"
                "说确认，或直接说正确的物品名。也可以说取消。"
            )
        elif ask_for_item:
            reply = "我没听清物品名。请只说要添加的物品，或者说取消。"
        elif len(options) == 1:
            reply = f"你是要{options[0].description}吗？请说确认或取消。"
        else:
            first, second = options
            reply = (
                f"第一项，{first.description}。第二项，{second.description}。"
                "请说第一项、第二项或取消。"
            )
        result = self._result(session, "task", reply, clarify=True)
        result["confirmation"] = {"reason": reason, "options": [plan.description for plan in options]}
        if ask_for_item:
            result["confirmation"]["mode"] = "item"
        return result

    def _resolve_pending(
        self, session: Session, pending: PendingEdit, raw_text: str, compact: str,
        alternatives: tuple[str, ...],
    ) -> dict | None:
        if compact in _CANCEL:
            return self._result(session, "task", "已取消本次修改。", clarify=True)
        plan = self._confirmation_plan(pending, compact)
        if plan is None and compact not in _CONFIRM and compact not in _OPTION_NUMBERS:
            return self._recover_item_homophone(session, pending, raw_text, compact, alternatives)
        check_questions = self.confirmation_policy == "risk"
        if (
            plan is None or session.snapshot() != pending.before
            or (check_questions and raw_text.rstrip().endswith(("?", "？")))
            or any(
                self._confirmation_plan(pending, candidate) != plan
                or (check_questions and raw.rstrip().endswith(("?", "？")))
                for raw in alternatives
                if (candidate := _normalize(raw)[1])
            )
        ):
            return self._result(session, "task", "这次没有确认成功，请重新说出清单指令。", clarify=True)
        return self._apply_plan(session, plan)

    def _recover_item_homophone(
        self, session: Session, pending: PendingEdit, raw_text: str, compact: str,
        alternatives: tuple[str, ...],
    ) -> dict | None:
        if (
            not pending.ask_for_item or len(pending.options) < 2
            or session.snapshot() != pending.before or raw_text.rstrip().endswith(("?", "？"))
        ):
            return None
        matches = [
            (plan, hint) for plan in pending.options
            if plan.item is not None and (hint := _item_homophone_hint(compact, plan.item))
        ]
        if not matches:
            return None
        if len(matches) == 1:
            plan, hint = matches[0]
            if all(
                candidate in (compact, plan.item) and not raw.rstrip().endswith(("?", "？"))
                for raw in alternatives if (candidate := _normalize(raw)[1])
            ):
                return self._ask_edit(session, pending.before, [plan], "item_homophone", item_hint=hint)
        return self._result(
            session, "task", "我还不能确定物品名，请重新说出添加指令。", clarify=True,
        )

    def _confirmation_plan(self, pending: PendingEdit, text: str) -> ChecklistPlan | None:
        if pending.require_explicit_confirmation and text not in _CONFIRM:
            return None
        if pending.ask_for_item:
            if len(pending.options) == 1 and text in _CONFIRM:
                return pending.options[0]
            if text in COMMON_CHECKLIST_ITEMS or any(plan.item == text for plan in pending.options):
                return plan_checklist(pending.before, f"添加{text}")
            return None

        index = self._confirmation_choice(text, len(pending.options))
        return None if index is None else pending.options[index]

    @staticmethod
    def _confirmation_choice(text: str, option_count: int) -> int | None:
        if option_count == 1 and text in _CONFIRM:
            return 0
        index = _OPTION_NUMBERS.get(text)
        return index if index is not None and index < option_count else None

    def _apply_plan(self, session: Session, plan: ChecklistPlan) -> dict:
        if plan.operation is not None:
            session.checklist = None if plan.after is None else list(plan.after)
        return self._result(session, "task", plan.reply, clarify=plan.clarify)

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
