#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pddl_utils.py — استخراج و اعتبارسنجی سبک PDDL (بدون وابستگی به خط‌لوله اصلی).

این ماژول خودبسنده است تا ارزیابی فاین‌تیون، مستقل از کد تولید داده اجرا شود.
منطق استخراج، همان رویکرد مقاوم خط‌لوله است: اول تگ، بعد JSON، بعد اسکن متوازن پرانتز.
"""

from __future__ import annotations

import json
import re
from typing import Optional, Tuple

DOMAIN_RE = re.compile(r"<domain>\s*(.*?)\s*</domain>", re.S | re.I)
PROBLEM_RE = re.compile(r"<problem>\s*(.*?)\s*</problem>", re.S | re.I)
DEFINE_DOMAIN = re.compile(r"\(\s*define\s*\(\s*domain\b", re.I)
DEFINE_PROBLEM = re.compile(r"\(\s*define\s*\(\s*problem\b", re.I)


def balanced_slices(text: str) -> list[str]:
    """همهٔ گروه‌های پرانتزی متوازن سطح‌بالا را برمی‌گرداند."""
    out, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start : i + 1])
                start = None
    return out


def classify(block: str) -> Optional[str]:
    if DEFINE_DOMAIN.search(block):
        return "domain"
    if DEFINE_PROBLEM.search(block):
        return "problem"
    return None


def extract_pair(text: str) -> Optional[Tuple[str, str]]:
    """جفت (domain, problem) را از خروجی مدل استخراج می‌کند."""
    if not text:
        return None

    # ۱) تگ‌های صریح
    d, p = DOMAIN_RE.search(text), PROBLEM_RE.search(text)
    if d and p:
        return d.group(1).strip(), p.group(1).strip()

    # ۲) JSON (درست یا با گیومهٔ ناقص)
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                dv = obj.get("domain") or obj.get("Domain")
                pv = obj.get("problem") or obj.get("Problem")
                if isinstance(dv, str) and isinstance(pv, str):
                    return dv.strip(), pv.strip()
                # هر دو در یک کلید
                for v in obj.values():
                    if isinstance(v, str):
                        inner = extract_pair(v)
                        if inner:
                            return inner
        except Exception:  # noqa: BLE001
            fixed = re.sub(r'(\{|,)\s*([A-Za-z_]+)\s*:', r'\1"\2":', stripped)
            try:
                obj = json.loads(fixed)
                if isinstance(obj, dict):
                    dv, pv = obj.get("domain"), obj.get("problem")
                    if isinstance(dv, str) and isinstance(pv, str):
                        return dv.strip(), pv.strip()
            except Exception:  # noqa: BLE001
                pass

    # ۳) اسکن متوازن پرانتز
    found: dict[str, str] = {}
    for block in balanced_slices(text):
        kind = classify(block)
        if kind and kind not in found:
            found[kind] = block
    if "domain" in found and "problem" in found:
        return found["domain"].strip(), found["problem"].strip()
    return None


def parens_balanced(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def syntax_report(domain: str, problem: str) -> dict:
    """بررسی‌های نحوی سبک؛ جایگزین اعتبارسنج کامل نیست، اما خطاهای رایج را می‌گیرد."""
    checks = {
        "domain_define": bool(DEFINE_DOMAIN.search(domain)),
        "problem_define": bool(DEFINE_PROBLEM.search(problem)),
        "domain_balanced": parens_balanced(domain),
        "problem_balanced": parens_balanced(problem),
        "has_predicates": ":predicates" in domain.lower(),
        "has_action": ":action" in domain.lower(),
        "has_init": ":init" in problem.lower(),
        "has_goal": ":goal" in problem.lower(),
    }
    # نام دامنه در مسئله باید با دامنه هم‌خوان باشد
    dm = re.search(r"\(\s*define\s*\(\s*domain\s+([^\s\)]+)", domain, re.I)
    pm = re.search(r":domain\s+([^\s\)]+)", problem, re.I)
    checks["domain_name_match"] = bool(
        dm and pm and dm.group(1).strip().lower() == pm.group(1).strip().lower()
    )
    checks["all_pass"] = all(checks.values())
    return checks


def strip_wrapping(text: str) -> str:
    """حذف بلوک کد مارک‌داون در صورت وجود."""
    t = text.strip()
    m = re.match(r"^```[a-zA-Z]*\s*(.*?)\s*```$", t, re.S)
    return m.group(1).strip() if m else t
