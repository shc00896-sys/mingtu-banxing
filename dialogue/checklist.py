"""Interpret checklist instructions against a snapshot without changing a session."""
import re
from dataclasses import dataclass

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

_AMBIGUOUS_ITEMS = {"它", "那个", "这个", "东西", "物品"}
_CHECKLIST_TERMS = re.compile(r"清单|添加|加上|加进|加到|加个|换成|改成")
_NON_COMMAND = re.compile(
    r"^(?:请|麻烦)?(?:不要|别|不用|不想|先不|不必|无需|取消|怎么|怎样|如何|能不能|可不可以|能否)"
    r"|(?:不要|不用|先不|不想|别再)(?:再)?(?:添加|加到|加上|加进去|替换|结束|关闭)"
    r"|(?:吗|行不行|可不可以|好不好|算了|不用了|不加了)$"
)
_COMPOUND_ITEM = re.compile(r"然后|接着|(?:再|并)(?:加上|加入|添加|替换|结束|关闭)")


@dataclass(frozen=True)
class ChecklistPlan:
    reply: str
    clarify: bool = False
    operation: str | None = None
    after: tuple[str, ...] | None = None
    description: str = ""


def is_non_command(raw: str, compact: str) -> bool:
    """Spot explicit questions and negations before trying a write candidate."""
    return bool(_CHECKLIST_TERMS.search(compact)) and (
        raw.rstrip().endswith(("?", "？")) or bool(_NON_COMMAND.search(compact))
    )


def is_compound_change(compact: str) -> bool:
    return bool(_CHECKLIST_TERMS.search(compact) and _COMPOUND_ITEM.search(compact))


def plan_checklist(items: tuple[str, ...] | None, text: str) -> ChecklistPlan | None:
    if _CREATE.fullmatch(text):
        if items is not None:
            return ChecklistPlan("已有一份出门清单，你可以继续添加物品。", clarify=True)
        return ChecklistPlan(
            "已创建出门清单。你想带什么？", operation="create", after=(), description="创建出门清单",
        )

    end = _END.fullmatch(text)
    show = _LIST.fullmatch(text)
    add = _ADD.fullmatch(text)
    replace = _REPLACE.fullmatch(text)
    if not any((end, show, add, replace)):
        return None

    if items is None:
        return ChecklistPlan(
            "现在没有打开的清单。你可以说，帮我建个出门清单。", clarify=True,
        )
    if end:
        return ChecklistPlan("已结束出门清单。", operation="end", description="结束当前出门清单")
    if show:
        reply = f"清单里有{'、'.join(items)}。" if items else "清单现在是空的。"
        return ChecklistPlan(reply)
    if add:
        item = add["prefix"] or add["suffix"]
        if not _valid_item(item):
            return ChecklistPlan("请一次说出一个具体物品。", clarify=True)
        if item in items:
            return ChecklistPlan(f"清单里已经有{item}。")
        return ChecklistPlan(
            f"已把{item}加到清单里。", operation="add",
            after=(*items, item), description=f"把{item}加到清单里",
        )

    old, new = replace["old"], replace["new"]
    if not _valid_item(old) or not _valid_item(new):
        return ChecklistPlan("请说清原物品和替换后的物品。", clarify=True)
    if old not in items:
        return ChecklistPlan(f"清单里没有{old}，请确认物品名称。", clarify=True)
    if old == new:
        return ChecklistPlan(f"清单里已经有{new}。")
    if new in items:
        return ChecklistPlan(f"清单里已经有{new}，请确认要怎样修改。", clarify=True)
    index = items.index(old)
    return ChecklistPlan(
        f"已把{old}换成{new}。", operation="replace",
        after=(*items[:index], new, *items[index + 1:]),
        description=f"把{old}换成{new}",
    )


def _valid_item(item: str) -> bool:
    return 0 < len(item) <= 24 and item not in _AMBIGUOUS_ITEMS and not re.search(
        r"[、,，;；:：。?!！？]|(?:和|以及).+|换成|改成", item,
    )
