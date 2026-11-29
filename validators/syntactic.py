# -*- coding: utf-8 -*-
"""
validators/syntactic.py  —  اعتبارسنجی نحوی PDDL (نسخه ۲)
==========================================================
این ماژول دو لایه اعتبارسنجی دارد:

  لایه ۱ (همیشه در دسترس): بازرسی ساختاری خالص پایتون
          (توازن پرانتز، وجود (define، نبود (:requirements) خالی، ...)

  لایه ۲ (اختیاری): فراخوانی ابزار PyVAL از طریق خط فرمان
          — نه از طریق API پایتون، چون امضای `PDDLValidator.validate`
            در نسخه‌های مختلف متفاوت است و `plan_path` را اجباری می‌داند.

خروجی توابع از نوع «سه‌حالته» است:
    True  → قطعاً معتبر
    False → قطعاً نامعتبر (با پیام خطا)
    None  → نامشخص (ابزار در دسترس نیست)؛ در این حالت تصمیم به لایه‌ی
            بعدی (برنامه‌ریز) واگذار می‌شود.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Optional, Tuple

from .sanitizer import structural_precheck

try:
    from config import VALIDATOR_TIMEOUT
except ImportError:  # pragma: no cover
    VALIDATOR_TIMEOUT = 45

# ساختار خروجی: (status, message)
SyntaxResult = Tuple[Optional[bool], str]

_AVAILABILITY_CACHE: Optional[bool] = None


# ==================================================================
#  یافتن راه فراخوانی PyVAL
# ==================================================================
def _pyval_command() -> Optional[list[str]]:
    """
    تشخیص نحوه‌ی فراخوانی PyVAL.
    ترتیب: اجراپذیر `pyval` روی PATH → ماژول `pyval` از طریق پایتون جاری.
    اگر هیچ‌کدام نبود None برمی‌گرداند (و در نتیجه بررسی نحوی «نامشخص» می‌شود).
    """
    exe = shutil.which("pyval")
    if exe:
        return [exe]

    try:
        import pyval  # noqa: F401
        return [sys.executable, "-m", "pyval"]
    except Exception:
        return None


def is_available() -> bool:
    """آیا ابزار اعتبارسنج نحوی در دسترس است؟"""
    global _AVAILABILITY_CACHE
    if _AVAILABILITY_CACHE is None:
        _AVAILABILITY_CACHE = _pyval_command() is not None
    return _AVAILABILITY_CACHE


# ==================================================================
#  اعتبارسنجی
# ==================================================================
def validate_syntax(
    domain_path: str,
    problem_path: Optional[str] = None,
    timeout: int = VALIDATOR_TIMEOUT,
) -> SyntaxResult:
    """
    بررسی صحت نحوی یک جفت فایل PDDL.

    گام ۱: بازرسی ساختاری (بدون وابستگی) — اگر شکست بخورد، قطعاً نامعتبر است.
    گام ۲: اجرای PyVAL در حالت «بررسی نحوی» (بدون فایل پلن).

    خروجی: (status, message)
    """
    # ---------- گام ۱: خواندن و بازرسی ساختاری ----------
    try:
        with open(domain_path, "r", encoding="utf-8", errors="replace") as f:
            domain_text = f.read()
    except OSError as exc:
        return False, f"خواندن فایل domain ناموفق بود: {exc}"

    problem_text = None
    if problem_path:
        try:
            with open(problem_path, "r", encoding="utf-8", errors="replace") as f:
                problem_text = f.read()
        except OSError as exc:
            return False, f"خواندن فایل problem ناموفق بود: {exc}"

    ok, msg = structural_precheck(domain_text, problem_text)
    if not ok:
        return False, f"[بازرسی ساختاری] {msg}"

    # ---------- گام ۲: PyVAL ----------
    base_cmd = _pyval_command()
    if base_cmd is None:
        return None, "PyVAL در دسترس نیست؛ بررسی نحوی به برنامه‌ریز واگذار شد."

    cmd = list(base_cmd)
    if problem_path:
        cmd += [domain_path, problem_path]
    else:
        cmd += [domain_path]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError:
        return None, "اجرای PyVAL ممکن نبود (فایل اجرایی یافت نشد)."
    except subprocess.TimeoutExpired:
        return False, f"[PyVAL] زمان بررسی نحوی بیش از {timeout} ثانیه شد."

    output = (proc.stderr or "") + (proc.stdout or "")

    # PyVAL در صورت موفقیت کد ۰ و پیام PASS برمی‌گرداند
    if proc.returncode == 0 and "error" not in output.lower():
        return True, ""

    return False, "[PyVAL] " + output.strip()[:1200]


def syntax_available() -> bool:
    """گزارش وضعیت ابزار (برای لاگ و گزارش)."""
    return is_available()
