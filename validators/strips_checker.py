# -*- coding: utf-8 -*-
"""
validators/strips_checker.py  —  برنامه‌ریز پشتیبان خالص پایتون
===============================================================
چرا این ماژول وجود دارد؟
    در محیط کاربر، Fast Downward گاهی در دسترس نیست یا فراخوانی‌اش به‌دلیل
    تفاوت نسخه/محیط شکست می‌خورد. در آن حالت، خط لوله نباید همه‌ی نمونه‌ها را
    «حل‌ناپذیر» علامت بزند؛ باید یک بررسی مستقل داشته باشد.

این ماژول یک زیرمجموعه‌ی کوچک از STRIPS را پشتیبانی می‌کند:
    - :strips ، :typing ، :negative-preconditions
    - :predicates ، :action/:parameters/:precondition/:effect
    - :objects ، :init ، :goal (and)
    - محمولات بدوی و ترکیب‌های and / or / not

محدودیت‌های آگاهانه
    - سلسله‌مراتب انواع پشتیبانی نمی‌شود (انواع مسطح).
    - :fluents ، :conditional-effects ، :durative-actions پشتیبانی نمی‌شوند.
    - جست‌وجو سطح‌اول با سقف حالت و سقف زمان است؛ در صورت عبور از سقف،
      نتیجه «نامشخص» (None) گزارش می‌شود، نه «حل‌ناپذیر».

این ابزار «تأییدِ کمکی» است؛ معیار رسمی پروژه همان Fast Downward است.
"""
from __future__ import annotations

import itertools
import re
import time
from collections import deque
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Set, Tuple


# ==================================================================
#  پارس PDDL
# ==================================================================
def _tokenize(text: str) -> List[str]:
    text = re.sub(r";[^\n]*", "", text)          # حذف کامنت
    text = text.replace("(", " ( ").replace(")", " ) ")
    return text.split()


def _parse(tokens: List[str]) -> List[Any]:
    """ساخت درخت s-expression."""
    root: List[Any] = []
    stack = [root]
    for tok in tokens:
        if tok == "(":
            new: List[Any] = []
            stack[-1].append(new)
            stack.append(new)
        elif tok == ")":
            if len(stack) == 1:
                raise ValueError("پرانتز بسته‌ی اضافی")
            stack.pop()
        else:
            stack[-1].append(tok)
    if len(stack) != 1:
        raise ValueError("پرانتز بازِ باقی‌مانده")
    return root


def _typed_list(items: List[str]) -> List[Tuple[str, Optional[str]]]:
    """['a','b','-','t','c','-','u'] → [('a','t'),('b','t'),('c','u')]"""
    out: List[Tuple[str, Optional[str]]] = []
    buf: List[str] = []
    i = 0
    while i < len(items):
        if items[i] == "-":
            if i + 1 >= len(items):
                raise ValueError("نوع پس از '-' نیامده است")
            typ = items[i + 1]
            out.extend((name, typ) for name in buf)
            buf = []
            i += 2
        else:
            buf.append(items[i])
            i += 1
    out.extend((name, None) for name in buf)
    return out


class _Domain:
    def __init__(self) -> None:
        self.name: Optional[str] = None
        self.actions: List[Tuple[str, List[Tuple[str, Optional[str]]], Any, Any]] = []


def parse_domain(text: str) -> _Domain:
    tree = _parse(_tokenize(text))
    if not tree or not isinstance(tree[0], list) or tree[0][0] != "define":
        raise ValueError("بلوک (define ...) یافت نشد")

    dom = _Domain()
    for node in tree[0][1:]:
        if not isinstance(node, list) or not node:
            continue
        head = node[0]
        if head == "domain":
            dom.name = node[1]
        elif head == ":action":
            name = node[1]
            params: List[Tuple[str, Optional[str]]] = []
            pre = eff = None
            i = 2
            while i < len(node):
                key = node[i]
                if key == ":parameters":
                    params = [(v[1:], t) for v, t in _typed_list(node[i + 1])]
                    i += 2
                elif key == ":precondition":
                    pre = node[i + 1]
                    i += 2
                elif key == ":effect":
                    eff = node[i + 1]
                    i += 2
                else:
                    i += 1
            dom.actions.append((name, params, pre, eff))
    return dom


def parse_problem(text: str) -> Tuple[Dict[str, Optional[str]], Set[Tuple[str, ...]], Any]:
    tree = _parse(_tokenize(text))
    if not tree or not isinstance(tree[0], list) or tree[0][0] != "define":
        raise ValueError("بلوک (define ...) یافت نشد")

    objects: Dict[str, Optional[str]] = {}
    init: Set[Tuple[str, ...]] = set()
    goal = None
    for node in tree[0][1:]:
        if not isinstance(node, list) or not node:
            continue
        head = node[0]
        if head == ":objects":
            for name, typ in _typed_list(node[1:]):
                objects[name] = typ
        elif head == ":init":
            for atom in node[1:]:
                if isinstance(atom, list):
                    init.add(tuple(atom))
        elif head == ":goal":
            goal = node[1]

    if goal is None:
        raise ValueError("بلوک (:goal ...) یافت نشد")
    return objects, init, goal


# ==================================================================
#  ارزیابی
# ==================================================================
def _ground(atom: List[str], binding: Dict[str, str]) -> Tuple[str, ...]:
    """جایگزینی متغیرها؛ فقط توکن‌های آغازشده با '?' متغیرند."""
    return tuple(
        binding[x[1:]] if isinstance(x, str) and x.startswith("?") else x
        for x in atom
    )


def _holds(cond: Any, state: FrozenSet[Tuple[str, ...]], binding: Dict[str, str]) -> bool:
    if not isinstance(cond, list) or not cond:
        return True
    op = cond[0]
    if op == "and":
        return all(_holds(c, state, binding) for c in cond[1:])
    if op == "or":
        return any(_holds(c, state, binding) for c in cond[1:])
    if op == "not":
        return not _holds(cond[1], state, binding)
    return _ground(cond, binding) in state


def _apply_effect(eff: Any, state: Set[Tuple[str, ...]], binding: Dict[str, str]) -> None:
    if not isinstance(eff, list) or not eff:
        return
    op = eff[0]
    if op == "and":
        for c in eff[1:]:
            _apply_effect(c, state, binding)
    elif op == "not":
        state.discard(_ground(eff[1], binding))
    else:
        state.add(_ground(eff, binding))


def _ground_actions(
    dom: _Domain, objects: Dict[str, Optional[str]]
) -> Iterator[Tuple[str, Any, Any, Dict[str, str]]]:
    for name, params, pre, eff in dom.actions:
        candidates: List[List[str]] = []
        feasible = True
        for _, typ in params:
            pool = [o for o, t in objects.items() if t == typ]
            if not pool:
                feasible = False
                break
            candidates.append(pool)
        if not feasible:
            continue
        for combo in itertools.product(*candidates) if candidates else [()]:
            binding = {p[0]: v for p, v in zip(params, combo)}
            yield name, pre, eff, binding


# ==================================================================
#  جست‌وجو
# ==================================================================
def is_solvable(
    domain_path: str,
    problem_path: str,
    time_budget: float = 25.0,
    max_states: int = 300_000,
) -> Tuple[Optional[bool], str]:
    """
    بررسی حل‌پذیری با جست‌وجوی سطح‌اول.

    خروجی سه‌حالته: (True, plan) / (False, دلیل) / (None, «نامشخص»)
    """
    try:
        with open(domain_path, "r", encoding="utf-8", errors="replace") as f:
            dom_text = f.read()
        with open(problem_path, "r", encoding="utf-8", errors="replace") as f:
            prb_text = f.read()
        dom = parse_domain(dom_text)
        objects, init, goal = parse_problem(prb_text)
    except Exception as exc:  # noqa: BLE001
        return None, f"STRIPS: پارس ناموفق — {type(exc).__name__}: {exc}"

    goal_atoms = [
        tuple(a) for a in (goal[1:] if isinstance(goal, list) and goal[0] == "and" else [goal])
    ]

    def satisfied(state: FrozenSet[Tuple[str, ...]]) -> bool:
        return all(a in state for a in goal_atoms)

    start = frozenset(init)
    if satisfied(start):
        return True, "STRIPS: هدف در وضعیت اولیه برقرار است."

    actions = list(_ground_actions(dom, objects))
    if not actions:
        return None, "STRIPS: هیچ اقدام قابل‌نمونه‌سازی وجود ندارد (بررسی انواع)."

    deadline = time.time() + time_budget
    frontier: deque = deque([(start, ())])
    seen: Set[FrozenSet[Tuple[str, ...]]] = {start}

    while frontier:
        if time.time() > deadline:
            return None, f"STRIPS: سقف زمان ({time_budget}s) — نتیجه نامشخص."
        if len(seen) > max_states:
            return None, f"STRIPS: سقف حالت ({max_states}) — نتیجه نامشخص."

        state, plan = frontier.popleft()
        for name, pre, eff, binding in actions:
            if pre is not None and not _holds(pre, state, binding):
                continue
            nxt_set = set(state)
            _apply_effect(eff, nxt_set, binding)
            nxt = frozenset(nxt_set)
            if nxt in seen:
                continue
            new_plan = plan + (name,)
            if satisfied(nxt):
                return True, "STRIPS: پلن یافت شد → " + " → ".join(new_plan)
            seen.add(nxt)
            frontier.append((nxt, new_plan))

    return False, "STRIPS: فضای حالت کامل جست‌وجو شد و هدف دست‌نیافتنی است."
