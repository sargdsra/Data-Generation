# -*- coding: utf-8 -*-
"""
validators/semantic.py  —  اعتبارسنجی معنایی با Fast Downward (نسخه ۲)
=======================================================================
«اعتبار معنایی» در این پروژه یعنی: مسئله‌ی PDDL توسط یک برنامه‌ریز
کلاسیک معتبر، قابل حل باشد. این تعریف، همان چیزی است که در گزارش فنی
طراحی مجموعه‌داده به‌عنوان معیار «حل‌پذیری» معرفی شد.

سه حالت فراخوانی پشتیبانی می‌شود:
  ۱) نصب pip:  python -m fast_downward
  ۲) اسکریپت:  FAST_DOWNWARD_PATH=/path/to/fast-downward.py
  ۳) روی PATH: FAST_DOWNWARD_PATH=fast-downward.py

خروجی سه‌حالته: (True, ...) قابل حل / (False, ...) حل نشد / (None, ...) نامشخص
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from typing import Optional, Tuple

try:
    from config import FAST_DOWNWARD_PATH, PLANNER_TIMEOUT
except ImportError:  # pragma: no cover
    FAST_DOWNWARD_PATH = ""
    PLANNER_TIMEOUT = 75

SemanticResult = Tuple[Optional[bool], str]

# دو پیکربندی: اول سریع (lama-first)، بعد مطمئن‌تر (astar + lmcut)
_SEARCH_CONFIGS = [
    ["--alias", "lama-first"],
    ["--search", "astar(lmcut())"],
]


def _base_command() -> Optional[list[str]]:
    """ساخت بخش ابتدایی دستور اجرای Fast Downward."""
    fd = (FAST_DOWNWARD_PATH or "").strip()

    if fd:
        # حالت اسکریپت پایتون
        if fd.endswith(".py"):
            if os.path.isfile(fd):
                return [sys.executable, fd]
            # شاید روی PATH باشد
            found = shutil.which(fd)
            if found:
                return [sys.executable, found] if found.endswith(".py") else [found]
            return None
        # حالت فایل اجرایی
        found = shutil.which(fd)
        if found:
            return [found]
        if os.path.isfile(fd):
            return [fd]
        return None

    # حالت نصب pip
    try:
        import fast_downward  # noqa: F401
        return [sys.executable, "-m", "fast_downward"]
    except Exception:
        pass

    # آخرین تلاش: روی PATH
    found = shutil.which("fast-downward.py")
    if found:
        return [sys.executable, found]

    return None


def is_available() -> bool:
    return _base_command() is not None


def check_solvability(
    domain_path: str,
    problem_path: str,
    timeout: int = PLANNER_TIMEOUT,
) -> SemanticResult:
    """
    اجرای Fast Downward روی یک جفت فایل PDDL و بررسی وجود راه‌حل.

    خروجی: (status, log)
        status = True  → راه‌حل پیدا شد (log شامل «Solution found» است)
        status = False → راه‌حل پیدا نشد یا خطای پارس/ترجمه
        status = None  → Fast Downward در دسترس نیست
    """
    base = _base_command()
    if base is None:
        return None, "Fast Downward در دسترس نیست."

    last_log = ""
    for search_args in _SEARCH_CONFIGS:
        cmd = base + [domain_path, problem_path] + search_args
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace",
                cwd=os.path.dirname(os.path.abspath(domain_path)) or ".",
            )
        except FileNotFoundError:
            return None, "اجرای Fast Downward ممکن نبود (فایل اجرایی یافت نشد)."
        except subprocess.TimeoutExpired:
            last_log = (
                f"PLANNER_TIMEOUT: زمان برنامه‌ریزی بیش از {timeout} ثانیه شد. "
                f"مسئله ممکن است بیش از حد پیچیده یا حل‌ناپذیر باشد."
            )
            continue

        log = (proc.stdout or "") + (proc.stderr or "")
        last_log = log

        if "Solution found" in log or "solution found" in log:
            return True, log

        # اگر خطای «alias ناشناخته» بود، پیکربندی بعدی را امتحان کن
        if "unknown alias" in log.lower() or "invalid" in log.lower() and "--alias" in cmd:
            continue

        # خطای ترجمه/پارس → قطعاً مسئله معتبر نیست
        if re.search(r"(Parsing failed|parse error|Undeclared|unknown requirement)",
                     log, re.IGNORECASE):
            return False, log

        # هیچ راه‌حلی پیدا نشد
        if "Solution found" not in log:
            return False, log

    return False, last_log


def fast_downward_available() -> bool:
    return is_available()
