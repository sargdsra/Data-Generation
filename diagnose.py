# -*- coding: utf-8 -*-
"""
diagnose.py  —  عیب‌یابی محیط اجرا
===================================
اگر `verify_few_shot.py` نتیجه‌ی «نامشخص» یا «حل‌ناپذیر» داد، این ابزار
دقیقاً نشان می‌دهد کجای زنجیره شکسته است:

    ۱) نسخه‌ی پایتون و مسیرهای پروژه
    ۲) وجود کتابخانه‌های لازم (openai، pyval، fast_downward)
    ۳) چگونگی فراخوانی Fast Downward و کد خروجی واقعی
    ۴) اجرای واقعی برنامه‌ریز روی یک مسئله‌ی بسیار ساده (blocksworld)
    ۵) اجرای برنامه‌ریز پشتیبان روی همان مسئله

اجرا:
    python diagnose.py
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys

import config as CFG
from validators.semantic import describe_environment
from validators.strips_checker import is_solvable as strips_check

CFG.ensure_dirs()

# مسئله‌ی حداقلی: جابه‌جایی یک شیء از A به B
TINY_DOMAIN = """(define (domain tiny)
  (:requirements :strips :typing)
  (:types place thing)
  (:predicates (at ?x - thing ?p - place))
  (:action move
    :parameters (?x - thing ?from - place ?to - place)
    :precondition (at ?x ?from)
    :effect (and (not (at ?x ?from)) (at ?x ?to))
  )
)"""

TINY_PROBLEM = """(define (problem tiny-1)
  (:domain tiny)
  (:objects box - thing a b - place)
  (:init (at box a))
  (:goal (at box b))
)"""


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> int:
    section("۱) محیط")
    print(f"  python           : {sys.version.split()[0]}")
    print(f"  executable       : {sys.executable}")
    print(f"  cwd              : {os.getcwd()}")
    print(f"  BASE_DIR         : {CFG.BASE_DIR}")
    print(f"  پروژه‌ی درست اجرا شد؟ ", end="")
    ok_proj = os.path.isfile(os.path.join(CFG.BASE_DIR, "generate.py"))
    print("✓" if ok_proj else "✗ (از پوشه‌ی اشتباه اجرا می‌کنید)")

    section("۲) کتابخانه‌ها")
    for name, label in [
        ("openai", "openai (تماس با مدل)"),
        ("pyval", "pyval (اعتبارسنج نحوی، اختیاری)"),
        ("fast_downward", "fast_downward (برنامه‌ریز)"),
    ]:
        spec = importlib.util.find_spec(name)
        print(f"  {label:<38}: {'✓' if spec else '✗ نصب نشده'}")

    section("۳) فراخوانی Fast Downward")
    env = describe_environment()
    print(f"  FAST_DOWNWARD_PATH : {env['env_FAST_DOWNWARD_PATH']}")
    print(f"  دستور تشخیص‌داده‌شده : {env['fast_downward_cmd'] or '✗ هیچ'}")
    print(f"  fast-downward.py روی PATH: {shutil.which('fast-downward.py') or '✗'}")

    section("۴) اجرای واقعی روی مسئله‌ی حداقلی")
    dom_path = os.path.join(CFG.RAW_DIR, "diag_domain.pddl")
    prb_path = os.path.join(CFG.RAW_DIR, "diag_problem.pddl")
    with open(dom_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(TINY_DOMAIN)
    with open(prb_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(TINY_PROBLEM)

    base = env["fast_downward_cmd"]
    if base:
        for extra in (["--alias", "lama-first"], ["--search", "astar(lmcut())"]):
            cmd = base.split() + [dom_path, prb_path] + extra
            print(f"\n  $ {' '.join(extra)}")
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=90,
                    encoding="utf-8", errors="replace",
                )
            except subprocess.TimeoutExpired:
                print("    ✗ تایم‌اوت")
                continue
            except Exception as exc:  # noqa: BLE001
                print(f"    ✗ خطا: {exc}")
                continue

            print(f"    exit code: {proc.returncode}")
            out = ((proc.stdout or "") + (proc.stderr or "")).strip()
            lines = out.splitlines()
            has_solution = "solution found" in out.lower()
            print(f"    «Solution found»: {'✓' if has_solution else '✗'}")
            print("    --- ۸ خط آخر خروجی ---")
            for line in lines[-8:]:
                print(f"    {line[:160]}")
    else:
        print("  Fast Downward پیدا نشد؛ این بخش رد شد.")

    section("۵) برنامه‌ریز پشتیبان (خالص پایتون)")
    status, msg = strips_check(dom_path, prb_path)
    print(f"  نتیجه: {status}  —  {msg}")

    section("حکم نهایی")
    if env["fast_downward_available"]:
        print("  Fast Downward در دسترس است. اگر روی مسئله‌ی حداقلی راه‌حل پیدا نکرد،")
        print("  نسخه یا نصب آن مشکل دارد؛ متن خطای بخش ۴ را برای بررسی بفرستید.")
    else:
        print("  Fast Downward در دسترس نیست. نصب کنید:")
        print("     pip install fast-downward")
        print("  یا مسیر اسکریپت را بدهید:")
        print("     export FAST_DOWNWARD_PATH=/path/to/fast-downward.py")
        print("  ⚠ تا آن زمان، «اعتبارسنجی معنایی» با برنامه‌ریز پشتیبان انجام می‌شود")
        print("    و نمونه‌های نامشخص به‌عنوان حل‌ناپذیر علامت نمی‌خورند.")

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
