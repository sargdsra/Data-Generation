# -*- coding: utf-8 -*-
"""
verify_few_shot.py  —  اعتبارسنجی مثال‌های طلایی (نسخه ۲.۱)
============================================================
مثال‌های طلایی (Few-shot) سنگ‌بنای کیفیت خروجی مدل‌اند: اگر خودشان
معتبر و قابل‌حل نباشند، مدل همان خطاها را یاد می‌گیرد.

سه لایه‌ی بررسی:
    ۱) بازرسی ساختاری (بدون وابستگی)
    ۲) اعتبارسنجی نحوی با PyVAL (اگر نصب باشد)
    ۳) حل‌پذیری (Fast Downward و در صورت نامشخص بودن، برنامه‌ریز پشتیبان)

نکته‌ی مهم نسخه ۲.۱: نتیجه‌ی «نامشخص» (ابزار در دسترس نیست) دیگر
هرگز به‌عنوان «حل‌ناپذیر» گزارش نمی‌شود و اجرا را رد نمی‌کند.

اجرا:
    python verify_few_shot.py            # بررسی کامل
    python verify_few_shot.py --verbose  # نمایش لاگ کامل برنامه‌ریز
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import config as CFG
from validators.sanitizer import structural_precheck
from validators.semantic import (
    check_solvability,
    describe_environment,
    strips_available,
)
from validators.syntactic import syntax_available, validate_syntax

CFG.ensure_dirs()

UNKNOWN = "UNKNOWN"      # نتیجه‌ی نامشخص
OK = "OK"
FAIL = "FAIL"


def banner(title: str) -> None:
    print("=" * 72)
    print(title)
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="اعتبارسنجی مثال‌های طلایی")
    parser.add_argument("--verbose", action="store_true", help="نمایش لاگ کامل برنامه‌ریز")
    args = parser.parse_args()

    if not os.path.isfile(CFG.FEW_SHOT_JSON):
        print(f"✗ فایل {CFG.FEW_SHOT_JSON} یافت نشد.")
        print("  ابتدا اجرا کنید: python setup_prompts.py")
        return 2

    with open(CFG.FEW_SHOT_JSON, "r", encoding="utf-8") as f:
        examples = json.load(f)

    if not examples:
        print("✗ فایل مثال‌های طلایی خالی است. اجرا کنید: python setup_prompts.py")
        return 2

    env = describe_environment()
    banner("اعتبارسنجی مثال‌های طلایی")
    print(f"  Fast Downward      : {env['fast_downward_cmd'] or '✗ پیدا نشد'}")
    print(f"  برنامه‌ریز پشتیبان  : {'✓' if env['strips_fallback_available'] else '✗'}")
    print(f"  PyVAL (نحوی)       : {'✓' if syntax_available() else '— نصب نشده'}")
    print()

    failures = 0
    unknowns = 0
    checked = 0

    for domain, items in examples.items():
        for i, ex in enumerate(items):
            checked += 1
            tag = f"{domain}[{i}]"
            print(f"── {tag}")
            problems = []

            dom_text = ex.get("domain", "")
            prb_text = ex.get("problem", "")

            # ---------- لایه ۱ ----------
            ok, msg = structural_precheck(dom_text, prb_text)
            if ok:
                print("   ۱) ساختاری  ✓")
            else:
                problems.append(f"ساختاری: {msg}")
                print(f"   ۱) ساختاری  ✗ {msg}")

            dom_path = os.path.join(CFG.RAW_DIR, f"few_{domain}_{i}_domain.pddl")
            prb_path = os.path.join(CFG.RAW_DIR, f"few_{domain}_{i}_problem.pddl")
            with open(dom_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(dom_text)
            with open(prb_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(prb_text)

            # ---------- لایه ۲ ----------
            if syntax_available():
                status, smsg = validate_syntax(dom_path, prb_path)
                if status is False:
                    problems.append(f"نحوی: {smsg[:200]}")
                    print(f"   ۲) نحوی      ✗ {smsg[:160]}")
                elif status is None:
                    print(f"   ۲) نحوی      ؟ {smsg[:120]}")
                else:
                    print("   ۲) نحوی      ✓")
            else:
                print("   ۲) نحوی      — (PyVAL نصب نیست)")

            # ---------- لایه ۳ ----------
            solvable, log = check_solvability(dom_path, prb_path)
            if solvable is True:
                first = log.strip().splitlines()[0] if log.strip() else ""
                print(f"   ۳) حل‌پذیری   ✓ {first[:110]}")
            elif solvable is False:
                problems.append("حل‌ناپذیر")
                print("   ۳) حل‌پذیری   ✗ حل‌ناپذیر")
                for line in log.strip().splitlines()[:5]:
                    print(f"      {line[:150]}")
            else:
                unknowns += 1
                print("   ۳) حل‌پذیری   ؟ نامشخص (ابزار در دسترس نیست) — شکست محسوب نمی‌شود")
                if args.verbose:
                    for line in log.strip().splitlines()[:25]:
                        print(f"      {line[:150]}")

            if args.verbose and solvable is not False and log:
                print("      --- لاگ ---")
                for line in log.strip().splitlines()[:15]:
                    print(f"      {line[:150]}")

            if problems:
                failures += 1
                print(f"   ⇒ {len(problems)} مشکل")
            print()

    banner("جمع‌بندی")
    print(f"  بررسی‌شده            : {checked}")
    print(f"  سالم                : {checked - failures}")
    print(f"  دارای مشکل قطعی      : {failures}")
    print(f"  نتیجه‌ی نامشخص        : {unknowns} (نقص محیط، نه نقص داده)")
    print()

    if failures == 0:
        print("✅ هیچ مشکل قطعی‌ای یافت نشد.")
        if unknowns:
            print("   برای رفع «نامشخص»، اجرا کنید:  python diagnose.py")
        print("   گام بعد:  python pilot.py --n 2")
        return 0

    print("✗ مثال‌های دارای مشکل را پیش از اجرای پایلوت اصلاح کنید.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
