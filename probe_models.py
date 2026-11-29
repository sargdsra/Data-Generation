# -*- coding: utf-8 -*-
"""
probe_models.py  —  کدام مدل واقعاً پاسخ می‌دهد؟
==================================================
وقتی `MODEL_TEACHER = "openrouter/free"` باشد، OpenRouter در هر درخواست یک
مدل رایگانِ تصادفی انتخاب می‌کند؛ بعضی از آن‌ها پاسخ خالی یا نامعتبر
برمی‌گردانند. این ابزار سه کار می‌کند:

    ۱) فهرست مدل‌های رایگان موجود را از API می‌گیرد.
    ۲) به هر مدل یک پرامپت کوچک می‌فرستد و نتیجه را گزارش می‌کند
       (پاسخ سالم / خالی / خطا / تمام‌شدن توکن).
    ۳) یک مدل «تأییدشده» پیشنهاد می‌دهد تا در config یا متغیر محیطی
       MODEL_TEACHER بگذارید و نتیجه‌ی اجراها قابل‌استناد و تکرارپذیر شود.

اجرا:
    python probe_models.py                # آزمون ۸ مدل رایگان اول
    python probe_models.py --limit 15
    python probe_models.py --json         # فقط فهرست مدل‌های رایگان
    python probe_models.py --test meta-llama/llama-3.3-70b-instruct:free
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

import config as CFG

PROBE_PROMPT = "پاسخ کوتاه بده: پایتخت فرانسه کجاست؟ فقط نام شهر را بنویس."
PROBE_MAX_TOKENS = 200


# ==================================================================
#  ارتباط با API
# ==================================================================
def _api_key() -> str:
    key = os.getenv(CFG.API_KEY_ENV)
    if not key:
        print(f"✗ متغیر محیطی {CFG.API_KEY_ENV} تنظیم نشده است.")
        sys.exit(2)
    return key


def fetch_free_models() -> list[dict]:
    """دریافت فهرست مدل‌ها و فیلتر آن‌هایی که رایگان‌اند."""
    url = f"{CFG.BASE_URL.rstrip('/')}/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_api_key()}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        print(f"✗ خطای HTTP {exc.code} در دریافت فهرست مدل‌ها: {exc.read()[:200]!r}")
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"✗ دریافت فهرست مدل‌ها ناموفق: {exc}")
        sys.exit(1)

    rows = payload.get("data", payload if isinstance(payload, list) else [])
    free = []
    for row in rows:
        mid = row.get("id", "")
        pricing = row.get("pricing") or {}
        prompt_price = str(pricing.get("prompt", ""))
        completion_price = str(pricing.get("completion", ""))
        is_free = mid.endswith(":free") or (prompt_price in ("0", "0.0", "0e0")
                                            and completion_price in ("0", "0.0", "0e0"))
        if is_free:
            free.append({
                "id": mid,
                "context": row.get("context_length"),
                "modality": (row.get("architecture") or {}).get("modality"),
            })
    free.sort(key=lambda r: r["id"])
    return free


def probe_one(model_id: str) -> dict:
    """یک آزمون کوچک روی یک مدل مشخص."""
    try:
        from openai import OpenAI
    except ImportError:
        print("✗ کتابخانه openai نصب نیست: pip install openai")
        sys.exit(2)

    client = OpenAI(
        api_key=_api_key(),
        base_url=CFG.BASE_URL,
        default_headers={"X-Title": "Military-SLM-Planning-Probe"},
    )
    started = time.time()
    try:
        resp = client.chat.completions.create(
            model=model_id,
            temperature=0.2,
            max_tokens=PROBE_MAX_TOKENS,
            messages=[{"role": "user", "content": PROBE_PROMPT}],
            timeout=90,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "model": model_id,
            "status": "error",
            "detail": f"{type(exc).__name__}: {str(exc)[:140]}",
            "latency": round(time.time() - started, 1),
        }

    elapsed = round(time.time() - started, 1)
    served = getattr(resp, "model", None)
    if not getattr(resp, "choices", None):
        return {"model": model_id, "served": served, "status": "no_choices",
                "latency": elapsed}

    choice = resp.choices[0]
    msg = getattr(choice, "message", None)
    content = (getattr(msg, "content", None) or "").strip()
    reasoning = (getattr(msg, "reasoning", None) or "") if msg else ""
    finish = getattr(choice, "finish_reason", None)
    usage = getattr(resp, "usage", None)

    if content:
        status = "ok"
    elif finish == "length":
        status = "empty+length"
    elif reasoning:
        status = "reasoning_only"
    else:
        status = "empty"

    return {
        "model": model_id,
        "served": served,
        "status": status,
        "finish": finish,
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "tokens_out": getattr(usage, "completion_tokens", None),
        "sample": content[:60].replace("\n", " "),
        "latency": elapsed,
    }


# ==================================================================
#  main
# ==================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="آزمون مدل‌های رایگان OpenRouter")
    parser.add_argument("--limit", type=int, default=8, help="تعداد مدل برای آزمون")
    parser.add_argument("--json", action="store_true", help="فقط چاپ فهرست مدل‌های رایگان")
    parser.add_argument("--test", type=str, default="", help="آزمون یک مدل مشخص")
    args = parser.parse_args()

    print("=" * 74)
    print("آزمون مدل‌ها  |  BASE_URL:", CFG.BASE_URL)
    print("=" * 74)

    if args.test:
        result = probe_one(args.test)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "ok" else 1

    free = fetch_free_models()
    print(f"\nمدل‌های رایگان شناسایی‌شده: {len(free)}\n")
    for row in free:
        ctx = f"{row['context']:,}" if isinstance(row["context"], int) else "?"
        print(f"  • {row['id']:<58} ctx={ctx}")

    if args.json:
        return 0

    if not free:
        print("\n✗ هیچ مدل رایگانی یافت نشد.")
        return 1

    targets = [r["id"] for r in free][:args.limit]
    print(f"\n{'-' * 74}")
    print(f"آزمون {len(targets)} مدل با یک پرامپت کوتاه")
    print(f"{'-' * 74}")

    results = []
    for i, mid in enumerate(targets, 1):
        print(f"\n[{i}/{len(targets)}] {mid}")
        res = probe_one(mid)
        results.append(res)
        icon = {"ok": "✓", "empty": "✗", "empty+length": "✗",
                "reasoning_only": "⚠", "error": "✗", "no_choices": "✗"}.get(res["status"], "?")
        print(f"   {icon} status={res['status']} | finish={res.get('finish')} | "
              f"content={res.get('content_chars', 0)}ch | "
              f"reasoning={res.get('reasoning_chars', 0)}ch | "
              f"tokens={res.get('tokens_out')} | {res['latency']}s")
        if res.get("detail"):
            print(f"      {res['detail']}")
        if res.get("sample"):
            print(f"      نمونه: {res['sample']!r}")
        if i < len(targets):
            time.sleep(3)   # رعایت محدودیت نرخ

    working = [r for r in results if r["status"] == "ok"]

    print("\n" + "=" * 74)
    print("خلاصه")
    print("=" * 74)
    print(f"  آزمون‌شده : {len(results)}")
    print(f"  سالم      : {len(working)}")
    for r in working:
        print(f"    ✓ {r['model']}  ({r['latency']}s, {r['content_chars']}ch)")

    if working:
        best = min(working, key=lambda r: r["latency"])
        print("\n  ▶ پیشنهاد: این مدل را ثابت کنید تا نتیجه‌ی اجراها تکرارپذیر باشد:")
        print(f'       os.environ["MODEL_TEACHER"] = "{best["model"]}"')
        print("       یا در config.py مقدار MODEL_TEACHER را تغییر دهید.")
    else:
        print("\n  ✗ هیچ مدلی پاسخ سالم نداد.")
        print("    - احتمالاً سهمیه‌ی روزانه تمام شده است (۵۰ درخواست برای حساب بدون اعتبار).")
        print("    - یا همه‌ی مدل‌های رایگان شلوغ/غیرفعال‌اند؛ بعداً دوباره امتحان کنید.")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
