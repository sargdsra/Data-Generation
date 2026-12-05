# -*- coding: utf-8 -*-
"""
validators/sanitizer.py  —  پاک‌سازی و استخراج خروجی مدل (نسخه ۲)
==================================================================
هدف این ماژول، خنثی‌سازی خطاهای «سطحی» مدل زبانی پیش از رسیدن متن به
اعتبارسنج نحوی است. در پایلوت ۱، بیش از ۳۰ خطای نحوی ریشه در همین موارد
داشتند: code fence، متن مقدماتی، کلیدواژه‌های بزرگ‌نویسی، و جمع‌شدن کلمات
کلیدی (:EFFECTS به‌جای :effect).

اجزای اصلی:
    - extract_pddl_pair(text)  → استخراج جفت (domain, problem) از خروجی آزاد
    - sanitize_pddl(text)      → اصلاح خطاهای سطحی
    - paren_balanced(text)     → بررسی توازن پرانتزها
    - structural_precheck(...) → بازرسی ساختاری سریع و بدون وابستگی خارجی
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple

# ------------------------------------------------------------------
# جدول اصلاح کلیدواژه‌ها (شکل‌های رایج خطای مدل)
# ------------------------------------------------------------------
_KEYWORD_FIXES = [
    # جمع‌های نامعتبر
    (r":PRECONDITIONS\b", ":precondition"),
    (r":EFFECTS\b", ":effect"),
    (r":POSTCONDITIONS\b", ":effect"),
    # سینتکس‌های اختراعی که مدل‌ها می‌سازند
    (r":PRE\b", ":precondition"),
    (r":POST\b", ":effect"),
    (r":STATE\b", ":predicates"),
    (r":ACTIONS\b", ":action"),
    # مفردها (فقط برای یکسان‌سازی بزرگ/کوچک)
    (r":PRECONDITION\b", ":precondition"),
    (r":EFFECT\b", ":effect"),
]

# کلیدواژه‌های معتبر PDDL که باید lowercase شوند
_VALID_KEYWORDS = [
    "define", "domain", "problem", "requirements", "types", "constants",
    "predicates", "action", "parameters", "precondition", "effect",
    "objects", "init", "goal", "metric", "functions", "durative-action",
    "duration", "condition", "derived", "either", "and", "or", "not",
    "imply", "forall", "exists", "when",
]


# ==================================================================
#  ۱) توازن پرانتز
# ==================================================================
def paren_balanced(text: str) -> bool:
    """True اگر همه‌ی پرانتزها متوازن و به‌ترتیب درست باشند."""
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def paren_depth_delta(text: str) -> int:
    """اختلاف پرانتز باز و بسته (۰ یعنی متوازن)."""
    return text.count("(") - text.count(")")


# ==================================================================
#  ۲) استخراج بلوک‌های متوازن s-expression
# ==================================================================
def balanced_slices(text: str) -> list[str]:
    """
    همه‌ی زیررشته‌های متوازنی که با '(' شروع می‌شوند را برمی‌گرداند.
    برای جداکردن بلوک (define (domain ...)) از متن اطراف استفاده می‌شود.
    """
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "(":
            i += 1
            continue
        depth = 0
        j = i
        closed = False
        while j < n:
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
                if depth == 0:
                    out.append(text[i:j + 1])
                    i = j + 1
                    closed = True
                    break
            j += 1
        if not closed:
            break
    return out


def _strip_fences(text: str) -> str:
    """حذف ``` و ```json از ابتدا/انتهای متن."""
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
    t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


# ==================================================================
#  ۳) استخراج جفت domain/problem از خروجی آزاد مدل
# ==================================================================
def _find_pair_in_obj(obj: Any) -> Optional[Tuple[str, str]]:
    """
    جست‌وجوی بازگشتی برای یافتن دیکشنری حاوی کلیدهای domain و problem.
    پشتیبانی از ساختارهای تودرتو مثل {"pddl": {"domain": ...}}.
    """
    if isinstance(obj, dict):
        keys = {str(k).lower(): k for k in obj.keys()}
        if "domain" in keys and "problem" in keys:
            dom = obj[keys["domain"]]
            prb = obj[keys["problem"]]
            if isinstance(dom, str) and isinstance(prb, str):
                if dom.strip() and prb.strip():
                    return dom, prb
        for v in obj.values():
            found = _find_pair_in_obj(v)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_pair_in_obj(item)
            if found:
                return found
    return None


def _balanced_from(text: str, start: int) -> Optional[str]:
    """استخراج بلوک متوازن شروع‌شده از موقعیت start."""
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _extract_by_markers(text: str) -> Optional[Tuple[str, str]]:
    """
    استخراج دامنه و مسئله با جست‌وجوی مستقیم نشانه‌ها و شمارش پرانتز.

    این روش مقاوم‌تر از تقسیم به بلوک‌های سطح‌اول است و موارد زیر را هم
    پوشش می‌دهد:
      - JSON نامعتبر که هر دو تعریف داخل یک رشته دارند
      - متنی که هر دو تعریف را پشت‌سرهم دارد
      - متنی که تعریف مسئله پیش از دامنه آمده
    """
    if not text:
        return None
    dom_m = re.search(r"\(\s*define\s*\(\s*domain\b", text, re.IGNORECASE)
    prb_m = re.search(r"\(\s*define\s*\(\s*problem\b", text, re.IGNORECASE)
    if not (dom_m and prb_m):
        return None
    domain_block = _balanced_from(text, dom_m.start())
    problem_block = _balanced_from(text, prb_m.start())
    if domain_block and problem_block:
        return domain_block, problem_block
    return None


def extract_pddl_pair(text: Optional[str]) -> Optional[Tuple[str, str]]:
    """
    تلاش چندلایه برای بیرون‌کشیدن جفت (domain, problem) از پاسخ مدل.

    ترتیب تلاش:
      ۱) JSON کامل
      ۲) JSON داخل بازه‌ی اولین { تا آخرین }
      ۳) بلوک‌های متوازن (define (domain ...)) و (define (problem ...))

    اگر هیچ‌کدام موفق نشود None برمی‌گردد.
    """
    if not text:
        return None

    cleaned = _strip_fences(text)

    # --- تلاش ۱: JSON مستقیم
    for candidate in (cleaned,):
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        pair = _find_pair_in_obj(obj)
        if pair:
            return pair

    # --- تلاش ۲: بریدن از اولین { تا آخرین } و پارس مجدد
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        snippet = cleaned[start:end + 1]
        try:
            obj = json.loads(snippet)
            pair = _find_pair_in_obj(obj)
            if pair:
                return pair
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # --- تلاش ۳: استخراج مستقیم بر پایه‌ی نشانه‌ها و شمارش پرانتز
    #            (مقاوم‌ترین روش؛ JSON خراب و متن آزاد را هم پوشش می‌دهد)
    by_markers = _extract_by_markers(cleaned)
    if by_markers:
        return by_markers

    # --- تلاش ۴: استخراج بلوک‌های PDDL متوازن
    domain_block = None
    problem_block = None
    for block in balanced_slices(cleaned):
        head = block[:200].lower()
        if domain_block is None and re.search(r"\(\s*define\s*\(\s*domain\b", head):
            domain_block = block
        elif problem_block is None and re.search(r"\(\s*define\s*\(\s*problem\b", head):
            problem_block = block

    if domain_block and problem_block:
        return domain_block, problem_block

    return None


# ==================================================================
#  ۴) پاک‌سازی متن PDDL
# ==================================================================
def sanitize_pddl(text: Optional[str]) -> str:
    """
    اصلاح خطاهای سطحی یک فایل PDDL:
      - حذف code fence
      - حذف متن مقدماتی قبل از (define
      - lowercase کردن کلیدواژه‌ها (:ACTION → :action)
      - اصلاح جمع‌های نامعتبر (:EFFECTS → :effect)
      - حذف (:domain X) تکراری داخل بدنه‌ی دامنه
      - حذف بلوک خالی (define (domain X))
    """
    if not text:
        return ""

    t = _strip_fences(text)

    # حذف متن مقدماتی قبل از (define
    idx = t.lower().find("(define")
    if idx > 0:
        t = t[idx:]

    # حذف بلوک ناقص و خالی در ابتدا: (define (domain foo))
    t = re.sub(
        r"\(\s*define\s*\(\s*domain\s+[A-Za-z0-9_-]+\s*\)\s*\)\s*",
        "",
        t,
        count=1,
        flags=re.IGNORECASE,
    )

    # اصلاح کلیدواژه‌های رایج خطا (همیشه case-insensitive)
    for pattern, repl in _KEYWORD_FIXES:
        t = re.sub(pattern, repl, t, flags=re.IGNORECASE)

    # lowercase کردن کلیدواژه‌های معتبر بزرگ‌نویسی‌شده
    def _kw(m: re.Match) -> str:
        word = m.group(1).lower()
        return ":" + word if word in _VALID_KEYWORDS else m.group(0)

    t = re.sub(r":([A-Za-z][A-Za-z0-9+-]*)", _kw, t)

    # حذف (:domain X) تکراری داخل بدنه (مدل‌ها گاهی بعد از (define تکرار می‌کنند)
    m = re.match(r"(\(\s*define\s*\(\s*domain\s+[A-Za-z0-9_-]+)", t, flags=re.IGNORECASE)
    if m:
        head_end = m.end()
        head = t[:head_end]
        tail = t[head_end:]
        tail = re.sub(
            r"^\s*\)\s*\(\s*:domain\s+[A-Za-z0-9_-]+\s*\)\s*\(?\s*:domain\b",
            " ) (:domain",
            tail,
            count=1,
            flags=re.IGNORECASE,
        )
        tail = re.sub(r"\(\s*:domain\s+[A-Za-z0-9_-]+\s*\)", "", tail, count=1)
        t = head + tail

    # فشرده‌سازی فاصله‌های تکراری در ابتدای سطرها
    t = re.sub(r"[ \t]+\n", "\n", t)

    return t.strip()


# ==================================================================
#  ۵) بازرسی ساختاری (بدون وابستگی خارجی)
# ==================================================================
def structural_precheck(domain_text: str, problem_text: Optional[str] = None
                        ) -> Tuple[bool, str]:
    """
    بازرسی سریع ساختاری که همیشه در دسترس است و به هیچ ابزار بیرونی
    نیاز ندارد. اگر این مرحله شکست بخورد، نیازی به اجرای اعتبارسنج
    گران‌قیمت‌تر نیست.

    خروجی: (ok, message)
    """
    if not domain_text or not domain_text.strip():
        return False, "فایل domain خالی است."

    if not paren_balanced(domain_text):
        return False, (
            f"پرانتزهای فایل domain متوازن نیستند "
            f"(اختلاف = {paren_depth_delta(domain_text)})."
        )

    if not re.search(r"\(\s*define\s*\(\s*domain\b", domain_text, re.IGNORECASE):
        return False, "فایل domain با الگوی «(define (domain ...» شروع نمی‌شود."

    domain_markers = re.findall(r"\(\s*:domain\b", domain_text, re.IGNORECASE)
    if len(domain_markers) > 1:
        return False, "بلوک (:domain ...) بیش از یک بار در فایل domain آمده است."

    if re.search(r"\(:requirements\)", domain_text.replace(" ", ""), re.IGNORECASE):
        return False, "بلوک (:requirements) خالی است."

    if problem_text is not None:
        if not problem_text or not problem_text.strip():
            return False, "فایل problem خالی است."
        if not paren_balanced(problem_text):
            return False, (
                f"پرانتزهای فایل problem متوازن نیستند "
                f"(اختلاف = {paren_depth_delta(problem_text)})."
            )
        if not re.search(r"\(\s*define\s*\(\s*problem\b", problem_text, re.IGNORECASE):
            return False, "فایل problem با الگوی «(define (problem ...» شروع نمی‌شود."
        if not re.search(r"\(\s*:goal\b", problem_text, re.IGNORECASE):
            return False, "فایل problem بلوک (:goal ...) ندارد."

    return True, ""


def clean_pair(domain_text: Optional[str], problem_text: Optional[str]
               ) -> Tuple[str, str]:
    """پاک‌سازی هر دو فایل و بازگرداندن آن‌ها."""
    return sanitize_pddl(domain_text), sanitize_pddl(problem_text)
