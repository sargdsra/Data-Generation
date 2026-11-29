# -*- coding: utf-8 -*-
"""
verify_few_shot.py  —  اعتبارسنجی مثال‌های طلایی
=================================================
مثال‌های طلایی (Few-shot) سنگ‌بنای کیفیت خروجی مدل هستند: اگر خودشان
معتبر و قابل‌حل نباشند، مدل همان خطاها را یاد می‌گیرد. این اسکریپت هر
مثال را در سه لایه بررسی می‌کند:

    لایه ۱: بازرسی ساختاری (بدون وابستگی)
    لایه ۲: اعتبارسنجی نحوی با PyVAL (اگر نصب باشد)
    لایه ۳: حل‌پذیری با Fast Downward (اگر در دسترس باشد)

اجرا:  python verify_few_shot.py
خروجی: کد ۰ در صورت سالم بودن همه، ۱ در صورت وجود مشکل.
"""
from __future__ import annotations

import json
import os
import sys

import config as CFG
from validators.sanitizer import structural_precheck
from validators.semantic import check_solvability, fast_downward_available
from validators.syntactic import syntax_available, validate_syntax

CFG.ensure_dirs()


def main() -> int:
    if not os.path.isfile(CFG.FEW_SHOT_JSON):
        print(f"✗ فایل {CFG.FEW_SHOT_JSON} یافت نشد.")
        print("  ابتدا اجرا کنید: python setup_prompts.py")
        return 1

    with open(CFG.FEW_SHOT_JSON, "r", encoding="utf-8") as f:
        examples = json.load(f)

    print("=" * 70)
    print("اعتبارسنجی مثال‌های طلایی")
    print("=" * 70)
    print(f"  Fast Downward : {'✓' if fast_downward_available() else '✗ (لایه ۳ رد می‌شود)'}")
    print(f"  PyVAL         : {'✓' if syntax_available() else '— (لایه ۲ رد می‌شود)'}")
    print()

    failures = 0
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
                print("   ✓ ساختاری")
            else:
                problems.append(f"ساختاری: {msg}")
                print(f"   ✗ ساختاری: {msg}")

            # نوشتن فایل موقت
            dom_path = os.path.join(CFG.RAW_DIR, f"few_{domain}_{i}_domain.pddl")
            prb_path = os.path.join(CFG.RAW_DIR, f"few_{domain}_{i}_problem.pddl")
            with open(dom_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(dom_text)
            with open(prb_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(prb_text)

            # ---------- لایه ۲ ----------
            if syntax_available():
                status, smsg = validate_syntax(dom_path, prb_path)
                if status is False:
                    problems.append(f"نحوی: {smsg[:200]}")
                    print(f"   ✗ نحوی: {smsg[:160]}")
                else:
                    print("   ✓ نحوی")

            # ---------- لایه ۳ ----------
            if fast_downward_available():
                solvable, log = check_solvability(dom_path, prb_path)
                if solvable:
                    import re
                    cost = re.search(r"Plan cost:\s*(\d+)", log)
                    print(f"   ✓ حل‌پذیر  (هزینه: {cost.group(1) if cost else '?'})")
                else:
                    tail = log.strip().splitlines()[-3:] if log.strip() else ["?"]
                    problems.append("حل‌ناپذیر: " + " / ".join(tail))
                    print("   ✗ حل‌پذیر نبود")
                    for line in tail:
                        print(f"      {line[:150]}")

            if problems:
                failures += 1
                print(f"   ⇒ {len(problems)} مشکل")
            print()

    print("=" * 70)
    if failures == 0:
        print(f"✅ همه‌ی {checked} مثال سالم‌اند.")
        print("   گام بعد:  python pilot.py --n 2")
        return 0

    print(f"✗ {failures} از {checked} مثال مشکل دارد. پیش از اجرای پایلوت اصلاح کنید.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
