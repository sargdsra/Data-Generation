#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_env.py — تشخیص محیط Colab پیش از اجرای فاین‌تیون.

جواب می‌دهد: GPU هست یا نه، چرا نبود، و هر بخش کار (داده‌سازی / آموزش / استنتاج /
ارزیابی) روی این محیط چقدر طول می‌کشد.

اجرا:
    python check_env.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time


def section(t: str) -> None:
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


def main() -> int:
    section("۱) نسخهٔ کتابخانه‌ها")
    for mod in ("torch", "transformers", "peft", "datasets", "bitsandbytes", "accelerate"):
        try:
            m = __import__(mod)
            print(f"  {mod:14s} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {mod:14s} ❌ نصب نیست ({type(e).__name__})")

    section("۲) وضعیت GPU")
    gpu_ok = False
    try:
        import torch

        print(f"  torch.cuda.is_available(): {torch.cuda.is_available()}")
        print(f"  torch.version.cuda      : {torch.version.cuda}")
        print(f"  torch.version           : {torch.__version__}")
        if torch.cuda.is_available():
            gpu_ok = True
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                print(f"  GPU {i}: {p.name} | {p.total_memory/1e9:.1f} GB | bf16={torch.cuda.is_bf16_supported()}")
        else:
            print("\n  ⛔ چرا GPU نیست؟ به ترتیب احتمال:")
            print("     ۱. Runtime → Change runtime type → Hardware accelerator باید روی **T4 GPU** باشد")
            print("        (اگر «None» یا «CPU» باشد، همین الان عوض کن و Runtime → Restart Session بزن)")
            print("     ۲. اگر گزینهٔ GPU خاکستری/غیرفعال است: سهمیهٔ رایگان GPU تمام شده")
            print("        (کولب رایگان محدودیت ساعتی روزانه دارد) — چند ساعت بعد یا فردا امتحان کن")
            print("     ۳. اگر تازه نوع ران‌تایم را عوض کردی، سشن باید Restart شود")
            print("     ۴. ران‌تایم از پیش با CPU ساخته شده و نشست دوباره وصل شده")
    except Exception as e:  # noqa: BLE001
        print(f"  ❌ torch بارگذاری نشد: {type(e).__name__}: {e}")

    section("۳) وضعیت برنامه‌ریز (برای ارزیابی)")
    ok = False
    if shutil.which("fast-downward"):
        print("  ✅ دستور fast-downward پیدا شد")
        ok = True
    try:
        r = subprocess.run([sys.executable, "-c", "import fast_downward; print('module ok')"],
                           capture_output=True, text=True, timeout=60)
        print(f"  ماژول fast_downward: {'✅ ' + r.stdout.strip() if r.returncode == 0 else '❌ نصب نیست'}")
        ok = ok or r.returncode == 0
    except Exception:  # noqa: BLE001
        print("  ماژول fast_downward: ❌ زمان‌بندی/نصب نشد")

    if not ok:
        print("  ⚠️ نصب نشده → ارزیابی از برنامه‌ریز پشتیبان پایتون استفاده می‌کند.")
        print("     این معتبر است (روی دادهٔ ما ۸/۸ منطبق با Fast Downward بود) اما کندتر است.")
        print("     نصب: !pip install fast-downward     (یا: !apt-get install -y cmake g++ python3-dev)")

    section("۴) برآورد زمان روی همین محیط")

    if gpu_ok:
        print("  با Tesla T4 (GPU):")
        rows = [
            ("ساخت داده (۸ نمونه)", "~۳ ثانیه"),
            ("آموزش smoke (۶ نمونه، ۱ epoch)", "~۱ تا ۲ دقیقه"),
            ("استنتاج smoke (۱ تا ۲ نمونه)", "~۳۰ تا ۶۰ ثانیه"),
            ("ارزیابی با Fast Downward", "~۵ تا ۱۵ ثانیه برای هر نمونه"),
            ("---", "---"),
            ("آموزش واقعی (۱۰۰ نمونه، ۳ epoch)", "~۲۵ تا ۴۰ دقیقه"),
            ("استنتاج واقعی (۳۰ نمونه آزمون)", "~۱۵ تا ۲۵ دقیقه"),
            ("ارزیابی کامل ۳۰ نمونه", "~۵ تا ۱۰ دقیقه"),
        ]
    else:
        print("  بدون GPU (CPU):")
        rows = [
            ("ساخت داده (۸ نمونه)", "~۳ ثانیه"),
            ("توکنایز + بارگذاری مدل 0.5B", "~۲ تا ۵ دقیقه"),
            ("آموزش smoke با 0.5B (۶ نمونه)", "~۱۰ تا ۲۵ دقیقه"),
            ("آموزش smoke با 3B (۶ نمونه)", "~۱ تا ۳ ساعت ❌ توصیه نمی‌شود"),
            ("استنتاج smoke با 0.5B (۲ نمونه)", "~۳ تا ۸ دقیقه"),
            ("---", "---"),
            ("آموزش واقعی 3B (۱۰۰ نمونه، ۳ epoch)", "چند روز ❌ عملاً ناممکن"),
        ]
    for label, val in rows:
        print(f"    {label:44s} {val}")

    section("۵) نتیجه")
    if gpu_ok:
        print("  ✅ همه‌چیز آماده است. مسیر smoke test را اجرا کن.")
    else:
        print("  ⛔ برای آموزش به GPU نیاز داری (T4 کافی است).")
        print("     ولی این کارها **همین الان روی CPU** قابل اجرا هستند:")
        print("       python build_dataset.py ../output/final_batch01.json --out-dir data")
        print("       python evaluate_pddl.py data/../predictions.jsonl   # اگر فایل پیش‌بینی داری")
        print("     و برای تست سالم بودن استنتاج بدون GPU:")
        print("       python finetune.py --mode predict --model Qwen/Qwen2.5-0.5B-Instruct \\")
        print("              --out-dir runs/cpu_test --smoke --smoke-n 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
