#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_pddl.py — ارزیابی خروجی مدل با برنامه‌ریز (بدون مدل، بدون API).

این اسکریپت یک فایل «پیش‌بینی» می‌گیرد که هر خطش یک آبجکت با کلیدهای
`meta` و `prediction` است (خروجی finetune.py --mode predict) و سه معیار را
حساب می‌کند:

    معیار ۱ — نرخ تجزیه (Parse Rate)         : خروجی به جفت PDDL تبدیل شد؟
    معیار ۲ — نرخ صحت نحوی (Syntax Rate)     : هر ۹ بررسی نحوی گذشت؟
    معیار ۳ — نرخ حل‌پذیری (Solvability)     : برنامه‌ریز پلن پیدا کرد؟

نکتهٔ مهم: معیار حل‌پذیری بر پایهٔ Fast Downward است؛ اگر نصب نباشد، برنامه‌ریز
پشتیبان سبک (جست‌وجوی سطح‌اول روی STRIPS) به‌کار می‌رود و این در گزارش صریحاً
با فیلد `validated_by` مشخص می‌شود. اعتبارسنجی پشتیبان هرگز به‌جای اصلی گزارش نمی‌شود.

اجرا:
    python evaluate_pddl.py predictions.jsonl --out results.json
    python evaluate_pddl.py predictions.jsonl --planner fast-downward
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pddl_utils import extract_pair, strip_wrapping, syntax_report

# ------------------------------------------------------------ برنامه‌ریزها


def fd_available() -> Tuple[bool, str]:
    """آیا Fast Downward در دسترس است؟"""
    exe = shutil.which("fast-downward")
    if exe:
        return True, exe
    try:
        import fast_downward  # noqa: F401

        return True, "python -m fast_downward"
    except Exception:  # noqa: BLE001
        return False, ""


def run_fast_downward(domain: str, problem: str, timeout: int = 120) -> Dict[str, object]:
    """اجرای Fast Downward با پیکربندی کامل astar(lmcut())."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        df, pf = td / "domain.pddl", td / "problem.pddl"
        df.write_text(domain, encoding="utf-8")
        pf.write_text(problem, encoding="utf-8")

        cmd = [
            "python", "-m", "fast_downward",
            "--alias", "lama-first",  # سریع‌تر برای screening
            "--plan-file", str(td / "plan"),
            str(df), str(pf),
        ]
        # اگر alias موجود نبود، جست‌وجوی کامل دستی
        alt = [
            "python", "-m", "fast_downward",
            "--search", "astar(lmcut())",
            "--plan-file", str(td / "plan"),
            str(df), str(pf),
        ]
        for command in (cmd, alt):
            try:
                proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return {"validated_by": "fast-downward", "solution_found": False, "reason": "timeout"}
            out = (proc.stdout or "") + (proc.stderr or "")
            plan_file = td / "plan"
            if plan_file.exists() and plan_file.stat().st_size > 0:
                plan = [ln for ln in plan_file.read_text().splitlines() if ln.strip() and not ln.startswith(";")]
                return {
                    "validated_by": "fast-downward",
                    "solution_found": True,
                    "plan_cost": len(plan),
                    "planner_log_tail": out[-400:],
                }
            if "Solution found" in out or "Plan found" in out:
                return {"validated_by": "fast-downward", "solution_found": True, "plan_cost": None}
        return {"validated_by": "fast-downward", "solution_found": False, "planner_log_tail": out[-400:]}


# --- برنامه‌ریز پشتیبان سبک: پارسر S-expression + جست‌وجوی سطح‌اول ------


def _tokenize(text: str) -> list:
    """توکن‌سازی PDDL: پرانتز و اتم."""
    return re.findall(r"\(|\)|[^\s()]+", text)


def _parse_sexp(tokens: list):
    """تبدیل توکن‌ها به درخت تودرتو."""
    stack, current = [], []
    for t in tokens:
        if t == "(":
            stack.append(current)
            current = []
        elif t == ")":
            if not stack:
                raise ValueError("پرانتز نامتوازن")
            done = current
            current = stack.pop()
            current.append(done)
        else:
            current.append(t)
    return current[0] if current else []


def _typed_names(items: list) -> dict:
    """تجزیهٔ فهرست نوع‌دار: ['a','b','-','t','c','-','u'] → {'a':'t','b':'t','c':'u'}"""
    out, buf = {}, []
    i = 0
    while i < len(items):
        x = items[i]
        if x == "-" and i + 1 < len(items):
            t = items[i + 1]
            for b in buf:
                out[b] = t
            buf = []
            i += 2
        else:
            if isinstance(x, str):
                buf.append(x)
            i += 1
    for b in buf:
        out[b] = "object"
    return out


def _as_list(x):
    return x if isinstance(x, list) else []


def _parse_pddl(domain: str, problem: str) -> dict:
    """تجزیهٔ ساختاری دامنه و مسئلهٔ STRIPS."""
    dt = _parse_sexp(_tokenize(domain))
    pt = _parse_sexp(_tokenize(problem))

    # --- دامنه
    if isinstance(dt, list) and dt and dt[0] == "define":
        body = dt[2:]          # ['define', ['domain','x'], section...]
    else:
        body = dt[1:] if isinstance(dt, list) else []
    types: dict = {"object": None}
    actions: dict = {}
    preds: set = set()
    for node in body:
        if not isinstance(node, list) or not node:
            continue
        head = node[0]
        if head == ":types":
            for name, t in _typed_names([x for x in node[1:] if isinstance(x, str)]).items():
                types[name] = t
                types.setdefault(t, None)
        elif head == ":predicates":
            for pr in node[1:]:
                if isinstance(pr, list) and pr:
                    preds.add(pr[0])
        elif head == ":action":
            name = node[1]
            params, pre, eff = [], [], []
            i = 2
            while i < len(node):
                key = node[i]
                if key == ":parameters":
                    pnode = _as_list(node[i + 1])
                    # هر پارامتر: ?x - type  یا  ?x
                    j = 0
                    while j < len(pnode):
                        if isinstance(pnode[j], str) and pnode[j].startswith("?"):
                            ptype = "object"
                            if j + 2 < len(pnode) and pnode[j + 1] == "-":
                                ptype = pnode[j + 2]
                            params.append((pnode[j], ptype))
                            j += 3 if (j + 2 < len(pnode) and pnode[j + 1] == "-") else 1
                        else:
                            j += 1
                    i += 2
                elif key == ":precondition":
                    pre = _as_list(node[i + 1])
                    i += 2
                elif key == ":effect":
                    eff = _as_list(node[i + 1])
                    i += 2
                else:
                    i += 1
            actions[name] = {"params": params, "pre": pre, "eff": eff}

    # --- مسئله
    if isinstance(pt, list) and pt and pt[0] == "define":
        pbody = pt[2:]
    else:
        pbody = pt[1:] if isinstance(pt, list) else []
    objects: dict = {}
    init, goal = [], []
    for node in pbody:
        if not isinstance(node, list) or not node:
            continue
        head = node[0]
        if head == ":objects":
            for name, t in _typed_names([x for x in node[1:] if isinstance(x, str)]).items():
                objects[name] = t
        elif head == ":init":
            init = [n for n in node[1:] if isinstance(n, list)]
        elif head == ":goal":
            g = _as_list(node[1])
            if g and g[0] == "and":
                goal = [n for n in g[1:] if isinstance(n, list)]
            elif g:
                goal = [g]
    return {"types": types, "actions": actions, "preds": preds, "objects": objects, "init": init, "goal": goal}


def _flatten(node, neg=False):
    """تبدیل فرمول به فهرست (نماد، منفی؟)."""
    out = []
    if not isinstance(node, list) or not node:
        return out
    if node[0] == "and":
        for c in node[1:]:
            out.extend(_flatten(c, neg))
    elif node[0] == "not":
        out.extend(_flatten(node[1] if len(node) > 1 else [], not neg))
    else:
        out.append((node, neg))
    return out


def _ground_atom(atom: list, binding: dict) -> tuple:
    pred = atom[0]
    args = tuple(binding.get(a, a) for a in atom[1:])
    return (pred, args)


def run_strips_fallback(domain: str, problem: str, max_depth: int = 30) -> dict:
    """جست‌وجوی سطح‌اول (BFS) روی مدل STRIPS؛ فقط برای اطمینان حداقلی از حل‌پذیری."""
    try:
        m = _parse_pddl(domain, problem)
    except Exception as e:  # noqa: BLE001
        return {"validated_by": "strips-fallback", "solution_found": False, "reason": f"parse: {e}"}

    if not m["actions"] or not m["objects"] or not m["goal"]:
        return {"validated_by": "strips-fallback", "solution_found": False,
                "reason": "دامنه/مسئله ناقص (اقدام، شیء یا هدف یافت نشد)"}

    # اشیا به تفکیک نوع + سلسله‌مراتب نوع
    parents = {t: p for t, p in m["types"].items() if p}
    by_type: dict = {}
    for name, t in m["objects"].items():
        by_type.setdefault(t, []).append(name)

    def candidates(ptype: str) -> list:
        out, cur, guard = [], ptype, 0
        while cur and guard < 10:
            out.extend(by_type.get(cur, []))
            cur = parents.get(cur)
            guard += 1
        return out or list(m["objects"])

    # ساخت اقدامات زمینی
    grounded = []
    from itertools import product

    for aname, act in m["actions"].items():
        params = act["params"]
        pools = [candidates(t) for _, t in params]
        if any(not p for p in pools):
            continue
        count = 0
        for combo in product(*pools) if params else [()]:
            count += 1
            if count > 800:
                break
            b = {pn: val for (pn, _), val in zip(params, combo)}
            pre = [(a, neg) for a, neg in _flatten(act["pre"])]
            adds, dels = [], []
            for a, neg in _flatten(act["eff"]):
                (dels if neg else adds).append(_ground_atom(a, b))
            grounded.append({
                "label": f"{aname}({','.join(combo)})",
                "pre": [( _ground_atom(a, b), neg) for a, neg in pre],
                "add": adds, "del": dels,
            })

    if not grounded:
        return {"validated_by": "strips-fallback", "solution_found": False, "reason": "اقدام زمینی ساخته نشد"}

    start = frozenset(_ground_atom(a, {}) for a in m["init"])
    goal_atoms = frozenset(_ground_atom(g, {}) for g in m["goal"])

    # جست‌وجوی حریصانهٔ هدف‌محور: BFS ساده روی این مسائل منفجر می‌شود
    # (ضریب انشعاب ~۲۰۰)؛ اولویت = تعداد اتم‌های ارضانشدهٔ هدف، سپس عمق.
    from heapq import heappush, heappop

    MAX_NODES = 30000
    if goal_atoms <= start:
        return {"validated_by": "strips-fallback", "solution_found": True, "plan_cost": 0, "nodes": 0}

    def h(facts):
        return sum(1 for g in goal_atoms if g not in facts)

    best = {start: 0}
    heap = [(h(start), 0, start)]
    nodes = 0
    while heap and nodes < MAX_NODES:
        _, depth, facts = heappop(heap)
        nodes += 1
        if goal_atoms <= facts:
            return {"validated_by": "strips-fallback", "solution_found": True,
                    "plan_cost": depth, "nodes": nodes}
        if depth >= max_depth:
            continue
        for g in grounded:
            ok = True
            for atom, neg in g["pre"]:
                if (atom in facts) == neg:
                    ok = False
                    break
            if not ok:
                continue
            new = set(facts)
            new.update(g["add"])
            new.difference_update(g["del"])
            nf = frozenset(new)
            if nf in best and best[nf] <= depth + 1:
                continue
            best[nf] = depth + 1
            heappush(heap, (h(nf), depth + 1, nf))
    return {"validated_by": "strips-fallback", "solution_found": False,
            "nodes": nodes, "reason": "پایان جست‌وجو بدون یافتن پلن"}


# ------------------------------------------------------------ اصلی


def planner_available(prefer: str) -> str:
    ok, _ = fd_available()
    if prefer == "fast-downward" and ok:
        return "fast-downward"
    if ok:
        return "fast-downward"
    return "strips-fallback"


def evaluate(records: List[dict], prefer: str, limit: int = 0) -> dict:
    planner = planner_available(prefer)
    rows, parse_ok, syntax_ok, solved = [], 0, 0, 0

    for i, rec in enumerate(records):
        if limit and i >= limit:
            break
        pred = strip_wrapping(rec.get("prediction") or "")
        pair = extract_pair(pred)
        row = {"i": i, "meta": rec.get("meta", {}), "parsed": False, "syntax": None, "solved": None}

        if pair:
            parse_ok += 1
            row["parsed"] = True
            syn = syntax_report(*pair)
            row["syntax"] = syn
            if syn.get("all_pass"):
                syntax_ok += 1
            if planner == "fast-downward":
                res = run_fast_downward(*pair)
            else:
                res = run_strips_fallback(*pair)
            row["planner"] = res
            if res.get("solution_found"):
                solved += 1
                row["solved"] = True
            else:
                row["solved"] = False
        rows.append(row)

    n = len(rows)
    return {
        "n": n,
        "planner": planner,
        "metrics": {
            "parse_rate": round(parse_ok / n, 4) if n else 0,
            "syntax_rate": round(syntax_ok / n, 4) if n else 0,
            "solvability_rate": round(solved / n, 4) if n else 0,
            "parse_ok": parse_ok,
            "syntax_ok": syntax_ok,
            "solved": solved,
        },
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ارزیابی خروجی مدل با برنامه‌ریز")
    ap.add_argument("predictions", type=Path, help="فایل JSONL با کلیدهای meta و prediction")
    ap.add_argument("--out", type=Path, default=Path("eval_results.json"))
    ap.add_argument("--planner", choices=["auto", "fast-downward", "strips-fallback"], default="auto")
    ap.add_argument("--limit", type=int, default=0, help="فقط N نمونهٔ اول (۰ = همه)")
    args = ap.parse_args()

    records = [json.loads(l) for l in args.predictions.read_text(encoding="utf-8").splitlines() if l.strip()]
    prefer = "fast-downward" if args.planner in ("auto", "fast-downward") else "strips-fallback"
    result = evaluate(records, prefer, args.limit)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    m, n = result["metrics"], result["n"]
    print(f"برنامه‌ریز: {result['planner']}  |  نمونه: {n}")
    print(f"  تجزیه    : {m['parse_ok']}/{n} = {m['parse_rate']:.0%}")
    print(f"  نحو      : {m['syntax_ok']}/{n} = {m['syntax_rate']:.0%}")
    print(f"  حل‌پذیری : {m['solved']}/{n} = {m['solvability_rate']:.0%}")
    print(f"خروجی: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
