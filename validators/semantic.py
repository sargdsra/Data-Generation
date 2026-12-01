# -*- coding: utf-8 -*-
"""
validators/semantic.py  —  اعتبارسنجی معنایی (نسخه ۲.۱)
========================================================
«اعتبار معنایی» در این پروژه یعنی: مسئله‌ی PDDL توسط یک برنامه‌ریز معتبر
قابل حل باشد.

تغییرات ۲.۱ (پس از گزارش «همه حل‌ناپذیرند»)
---------------------------------------------
۱. **تفکیک قطعیِ «نامشخص» از «حل‌ناپذیر»**: پیش‌تر اگر فراخوانی Fast Downward
   به هر دلیلی کار نمی‌کرد، خروجی `False` (حل‌ناپذیر) بود و ابزارهای بالادست
   همه‌ی نمونه‌ها را رد می‌کردند. اکنون خروجی سه‌حالته است و «نامشخص» هرگز
   به‌عنوان حل‌ناپذیر گزارش نمی‌شود.

۲. **تشخیص «برنامه‌ریز اصلاً اجرا نشد»**: اگر لاگ نه نشانه‌ی ترجمه داشته باشد
   و نه نشانه‌ی جست‌وجو، نتیجه نامشخص است (نه شکست).

۳. **رفع باگ اولویت عملگر** در انتخاب پیکربندی جست‌وجو.

۴. **برنامه‌ریز پشتیبان**: در صورت نامشخص بودن نتیجه‌ی Fast Downward،
   از `checkers/strips` (برنامه‌ریز خالص پایتون) استفاده می‌شود.

۵. **تشخیص علت واقعی خطا**: پیام شامل نوع خطا (alias ناشناخته، خطای پایتون،
   نبود فایل، تایم‌اوت) است تا ریشه‌یابی ممکن باشد.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from typing import List, Optional, Tuple

try:
    from config import FAST_DOWNWARD_PATH, PLANNER_TIMEOUT
except ImportError:  # pragma: no cover
    FAST_DOWNWARD_PATH = ""
    PLANNER_TIMEOUT = 75

try:
    from .strips_checker import is_solvable as strips_is_solvable
except ImportError:  # pragma: no cover
    strips_is_solvable = None  # type: ignore

SemanticResult = Tuple[Optional[bool], str]

# پیکربندی‌های جست‌وجو به‌ترتیب اولویت، با پرچم «کامل بودن».
#   نکته‌ی مهم: lama-first و greedy جست‌وجوهای «ناقص» هستند؛ «راه‌حل پیدا نکرد»
#   در آن‌ها اثبات حل‌ناپذیری نیست. فقط astar (کامل) می‌تواند حل‌ناپذیری را
#   نتیجه بدهد. پیش‌تر همه‌ی پیکربندی‌ها یکسان تلقی می‌شدند و همین باعث
#   گزارش نادرست «حل‌ناپذیر» برای همه‌ی نمونه‌ها بود.
_SEARCH_CONFIGS: List[Tuple[List[str], bool]] = [
    # astar کامل است → حکم قطعی می‌دهد و در صورت حل، Plan cost واقعی دارد.
    (["--search", "astar(lmcut())"], True),
    # پیکربندی‌های سریع‌تر و ناقص، به‌عنوان مسیر جایگزین
    (["--alias", "lama-first"], False),
    (["--search", "greedy(lmcut())"], False),
]

# نشانه‌های این‌که برنامه‌ریز واقعاً شروع به کار کرده است
_TRANSLATOR_MARKERS = (
    "running translator",
    "translator command line",
    "parsing...",
    "translating task",
    "generated",
)
_SEARCH_MARKERS = (
    "searching",
    "solution found",
    "search stopped",
    "plan cost",
    "plan length",
)
_ALIAS_ERRORS = ("unknown alias", "invalid alias", "unknown search", "did you mean")


def _base_command() -> Optional[List[str]]:
    """ساخت بخش ابتدایی دستور اجرای Fast Downward."""
    fd = (FAST_DOWNWARD_PATH or "").strip()

    if fd:
        if fd.endswith(".py"):
            if os.path.isfile(fd):
                return [sys.executable, fd]
            found = shutil.which(fd)
            if found:
                return [sys.executable, found]
            return None
        found = shutil.which(fd)
        if found:
            return [found]
        if os.path.isfile(fd):
            return [fd]
        return None

    try:
        import fast_downward  # noqa: F401
        return [sys.executable, "-m", "fast_downward"]
    except Exception:
        pass

    found = shutil.which("fast-downward.py")
    if found:
        return [sys.executable, found]

    return None


def is_available() -> bool:
    return _base_command() is not None


def _classify_failure(log: str) -> Tuple[str, bool]:
    """
    دسته‌بندی شکست. خروجی: (دلیل، آیا ارزش تلاش با پیکربندی دیگر را دارد؟)
    """
    low = log.lower()

    if any(marker in low for marker in _ALIAS_ERRORS):
        return "پیکربندی جست‌وجو در این نسخه پشتیبانی نمی‌شود", True

    if "modulenotfounderror" in low or "importerror" in low or "traceback" in low:
        return "خطای اجرای پایتون هنگام فراخوانی برنامه‌ریز", False

    if re.search(r"(parse error|parsing failed|syntax error|undeclared|unknown requirement)",
                 log, re.IGNORECASE):
        return "خطای پارس/ترجمه‌ی PDDL", False

    if "timeout" in low or "timed out" in low:
        return "تایم‌اوت برنامه‌ریزی", True

    started = (
        any(m in low for m in _TRANSLATOR_MARKERS)
        or any(m in low for m in _SEARCH_MARKERS)
    )
    if not started:
        return "برنامه‌ریز هیچ خروجی شناخته‌شده‌ای تولید نکرد", False

    return "جست‌وجو پایان یافت بدون یافتن راه‌حل", True


def _run_once(base: List[str], domain_path: str, problem_path: str,
              search_args: List[str], timeout: int) -> Tuple[Optional[bool], str, bool]:
    """
    یک اجرای Fast Downward.
    خروجی: (status, log, retry_with_other_config)
    """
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
        return None, "فایل اجرایی Fast Downward یافت نشد", False
    except subprocess.TimeoutExpired:
        return None, f"PLANNER_TIMEOUT: بیش از {timeout} ثانیه", True
    except OSError as exc:
        return None, f"خطای سیستم‌عامل: {exc}", False

    log = (proc.stdout or "") + (proc.stderr or "")

    if "solution found" in log.lower():
        return True, log, False

    reason, retry = _classify_failure(log)
    header = f"[Fast Downward | {' '.join(search_args)}] {reason}"
    return None, header + "\n" + log, retry


def check_solvability(
    domain_path: str,
    problem_path: str,
    timeout: int = PLANNER_TIMEOUT,
    allow_strips_fallback: bool = True,
) -> SemanticResult:
    """
    بررسی حل‌پذیری یک مسئله‌ی PDDL.

    خروجی: (status, message)
        True  → راه‌حل پیدا شد
        False → قطعاً حل‌ناپذیر (فضای حالت جست‌وجو شد یا خطای پارس)
        None  → نامشخص (ابزار در دسترس نیست / اجرا نشد / سقف زمان)
    """
    base = _base_command()
    diagnostic: List[str] = []
    search_exhausted_complete = False   # فقط با پیکربندیِ کامل اثبات می‌شود
    any_attempt_executed = False

    if base is not None:
        for search_args, is_complete in _SEARCH_CONFIGS:
            status, log, retry = _run_once(
                base, domain_path, problem_path, search_args, timeout
            )
            diagnostic.append(log)
            if status is True:
                return True, log

            if log and "خطای پارس/ترجمه" in log:
                return False, log

            no_solution = log and "جست‌وجو پایان یافت بدون یافتن راه‌حل" in log
            if no_solution:
                any_attempt_executed = True
                if is_complete:
                    search_exhausted_complete = True
                    break
                # پیکربندی ناقص → پیکربندی کامل‌تر را امتحان کن
                continue

            if log:
                any_attempt_executed = True

            if not retry:
                break
    else:
        diagnostic.append("[Fast Downward] در دسترس نیست.")

    if search_exhausted_complete:
        return False, "\n---\n".join(diagnostic)

    # ---------- برنامه‌ریز پشتیبان (خالص پایتون) ----------
    if allow_strips_fallback and strips_is_solvable is not None:
        fallback, fb_msg = strips_is_solvable(domain_path, problem_path)
        diagnostic.append("[برنامه‌ریز پشتیبان] " + fb_msg)
        if fallback is True:
            return True, fb_msg + "\n---\n" + "\n".join(diagnostic)
        if fallback is False:
            return False, fb_msg + "\n---\n" + "\n".join(diagnostic)

    # هیچ نتیجه‌ی قطعی‌ای به‌دست نیامد → «نامشخص»، نه «حل‌ناپذیر»
    prefix = "" if any_attempt_executed else "اجرای هیچ برنامه‌ریزی ممکن نشد.\n"
    return None, prefix + "\n---\n".join(diagnostic)


def fast_downward_available() -> bool:
    return is_available()


def strips_available() -> bool:
    return strips_is_solvable is not None


def describe_environment() -> dict:
    """اطلاعات تشخیصی برای لاگ و گزارش."""
    base = _base_command()
    return {
        "fast_downward_cmd": " ".join(base) if base else None,
        "fast_downward_available": base is not None,
        "strips_fallback_available": strips_is_solvable is not None,
        "python_executable": sys.executable,
        "env_FAST_DOWNWARD_PATH": FAST_DOWNWARD_PATH or "(خالی)",
    }
