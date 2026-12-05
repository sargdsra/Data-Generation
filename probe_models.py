# -*- coding: utf-8 -*-
"""
probe_models.py  —  کدام مدل واقعاً پاسخ می‌دهد؟  (نسخه ۲.۲)
==============================================================
نسخه ۲.۱ باگ داشت: بودجه‌ی توکن آزمون فقط ۲۰۰ بود. مدل‌های «استدلالی»
(که اکثر مدل‌های رایگان هستند) این بودجه را صرف reasoning می‌کنند و
content خالی برمی‌گردانند؛ نتیجه این بود که «هیچ مدلی سالم نیست» حتی
وقتی سهمیه تمام نشده بود.

اصلاحات ۲.۲
    - بودجه‌ی آزمون ۲۰۰ → ۱۲۰۰ توکن، با تلاش دوم خودکار روی ۲۵۰۰
    - دسته‌بندی دقیق خطاها: 429 / 402 / 401 / 404 / 5xx / شبکه
    - جمع‌بندی گروهی با توصیه‌ی عملی برای هر دسته
    - گزینه‌ی --raw برای دیدن متن کامل خطا

اجرا:
    python probe_models.py                    # آزمون ۸ مدل رایگان اول
    python probe_models.py --limit 3          # آزمون سریع ۳ مدل
    python probe_models.py --json             # فقط فهرست مدل‌های رایگان
    python probe_models.py --test <model-id>  # آزمون یک مدل مشخص
    python probe_models.py --raw              # چاپ متن کامل خطاها
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Dict, Optional, Tuple

import config as CFG

PROBE_PROMPT = "پاسخ کوتاه بده: پایتخت فرانسه کجاست؟ فقط نام شهر را بنویس."
# بودجه‌ی کافی برای این‌که مدل‌های استدلالی هم فرصت تولید پاسخ داشته باشند
PROBE_MAX_TOKENS = 1200
PROBE_MAX_TOKENS_RETRY = 2500

# ------------------------------------------------------------------
#  آزمون دامنه‌مرتبط: آیا مدل می‌تواند یک جفت PDDL معتبر بسازد؟
#  این آزمون، برخلاف سؤال عمومی، مستقیماً توانایی مورد نیاز پروژه را می‌سنجد.
# ------------------------------------------------------------------
PDDL_PROBE_TASK = """یک توصیف عملیاتی کوتاه را به PDDL تبدیل کن.

توصیف:
[زمینه مأموریت] انتقال یک محموله از دپوی عقب به دپوی جلو.
[وضعیت خودی] یک کامیون در دپوی عقب است.
[وضعیت دشمن] تهدیدی گزارش نشده است.
[محیط] دو دپو با یک محور راه به هم وصل‌اند.
[محدودیت‌ها] محموله باید سالم برسد.
[هدف عملیاتی] محموله در دپوی جلو تحویل شود.

قواعد:
- فقط از :strips و :typing و :negative-preconditions استفاده کن.
- :precondition و :effect هر دو مفرد هستند.
- خروجی فقط یک شیء JSON با دو کلید رشته‌ای "domain" و "problem".
"""


def probe_pddl(model_id: str) -> Dict[str, Any]:
    """
    آزمون دامنه‌مرتبط: تولید جفت PDDL و سنجش تجزیه‌پذیری + سلامت ساختاری.
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("✗ کتابخانه openai نصب نیست: pip install openai")
        sys.exit(2)

    from validators.sanitizer import (  # وارد کردن دیرهنگام
        clean_pair,
        extract_pddl_pair,
        structural_precheck,
    )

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
            max_tokens=PROBE_MAX_TOKENS_RETRY,
            messages=[{"role": "user", "content": PDDL_PROBE_TASK}],
            timeout=180,
        )
    except Exception as exc:  # noqa: BLE001
        kind, detail = _classify_error(exc)
        return {"model": model_id, "status": "error", "error_kind": kind,
                "detail": detail[:300], "latency": round(time.time() - started, 1)}

    if not getattr(resp, "choices", None):
        return {"model": model_id, "status": "no_choices", "error_kind": "other",
                "latency": round(time.time() - started, 1)}

    choice = resp.choices[0]
    msg = getattr(choice, "message", None)
    content = (getattr(msg, "content", None) or "").strip()
    finish = getattr(choice, "finish_reason", None)
    usage = getattr(resp, "usage", None)
    elapsed = round(time.time() - started, 1)

    result: Dict[str, Any] = {
        "model": model_id,
        "served": getattr(resp, "model", None),
        "finish": finish,
        "content_chars": len(content),
        "tokens_out": getattr(usage, "completion_tokens", None),
        "latency": elapsed,
    }

    if not content:
        result["status"] = "empty+length" if finish == "length" else "empty"
        result["error_kind"] = "token_budget"
        return result

    pair = extract_pddl_pair(content)
    if not pair:
        result["status"] = "unparseable"
        result["error_kind"] = "parse"
        result["sample"] = content[:120].replace("\n", " ")
        return result

    dom, prb = clean_pair(*pair)
    ok, why = structural_precheck(dom, prb)
    if not ok:
        result["status"] = "invalid_pddl"
        result["error_kind"] = "structure"
        result["detail"] = why
        return result

    result["status"] = "ok"
    result["domain_bytes"] = len(dom)
    result["problem_bytes"] = len(prb)
    return result



# ==================================================================
#  کلید و فهرست مدل‌ها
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
        print(f"✗ خطای HTTP {exc.code} در دریافت فهرست مدل‌ها")
        if exc.code == 401:
            print("  کلید API نامعتبر است.")
        print(f"  پاسخ: {exc.read()[:300]!r}")
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"✗ دریافت فهرست مدل‌ها ناموفق (شبکه؟): {exc}")
        sys.exit(1)

    rows = payload.get("data", payload if isinstance(payload, list) else [])
    free = []
    for row in rows:
        mid = row.get("id", "")
        pricing = row.get("pricing") or {}
        pp = str(pricing.get("prompt", ""))
        cp = str(pricing.get("completion", ""))
        is_free = mid.endswith(":free") or (
            pp in ("0", "0.0", "0e0") and cp in ("0", "0.0", "0e0")
        )
        if is_free:
            free.append({
                "id": mid,
                "context": row.get("context_length"),
            })
    free.sort(key=lambda r: r["id"])
    return free


# ==================================================================
#  دسته‌بندی خطا
# ==================================================================
_ERROR_ADVICE = {
    "rate_limit": (
        "سهمیه/نرخ درخواست تمام شده",
        "منتظر بازنشانی بمانید (نیمه‌شب UTC ≈ ۰۳:۳۰ بامداد تهران) "
        "یا یک‌بار ۱۰ دلار اعتبار بخرید تا سقف روزانه ۱۰۰۰ شود.",
    ),
    "credits": (
        "اعتبار حساب کافی نیست",
        "حساب OpenRouter اعتبار ندارد؛ «Credits» را در داشبورد بررسی کنید.",
    ),
    "auth": (
        "کلید API نامعتبر",
        f"مقدار {CFG.API_KEY_ENV} را بررسی کنید.",
    ),
    "no_endpoint": (
        "این مدل رایگان فعلاً ارائه‌دهنده‌ی فعال ندارد",
        "مدل دیگری انتخاب کنید؛ این خطا موقتی است.",
    ),
    "server": (
        "خطای سمت ارائه‌دهنده (5xx)",
        "چند دقیقه بعد دوباره امتحان کنید.",
    ),
    "network": (
        "خطای شبکه/تایم‌اوت",
        "اتصال اینترنت یا پروکسی را بررسی کنید.",
    ),
    "other": ("خطای نامشخص", "متن خطا را با --raw ببینید."),
}


def _classify_error(exc: Exception) -> Tuple[str, str]:
    """(نوع خطا، متن کامل)"""
    text = f"{type(exc).__name__}: {exc}"
    body = ""
    status = getattr(exc, "status_code", None)
    raw_body = getattr(exc, "body", None)
    if raw_body is not None:
        try:
            body = json.dumps(raw_body, ensure_ascii=False) if not isinstance(raw_body, str) \
                else raw_body
        except Exception:  # noqa: BLE001
            body = str(raw_body)
    full = (text + " " + body).lower()

    if status == 401 or "unauthorized" in full or "invalid api key" in full:
        return "auth", text + (" | " + body if body else "")
    if status == 402 or "insufficient" in full or "credit" in full:
        return "credits", text + (" | " + body if body else "")
    if status == 429 or "429" in full or "rate limit" in full or "per-day" in full \
            or "quota" in full:
        return "rate_limit", text + (" | " + body if body else "")
    if status == 404 or "no endpoints" in full or "not found" in full:
        return "no_endpoint", text + (" | " + body if body else "")
    if (isinstance(status, int) and status >= 500) or "502" in full or "503" in full:
        return "server", text + (" | " + body if body else "")
    if "timeout" in full or "connection" in full or "max retries" in full:
        return "network", text + (" | " + body if body else "")
    return "other", text + (" | " + body if body else "")


# ==================================================================
#  آزمون یک مدل
# ==================================================================
def probe_one(model_id: str) -> Dict[str, Any]:
    """یک آزمون کوتاه روی یک مدل مشخص (با تلاش دوم در صورت اتمام توکن)."""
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
    budget = PROBE_MAX_TOKENS
    attempt_note = ""

    for attempt in (1, 2):
        try:
            resp = client.chat.completions.create(
                model=model_id,
                temperature=0.2,
                max_tokens=budget,
                messages=[{"role": "user", "content": PROBE_PROMPT}],
                timeout=120,
            )
        except Exception as exc:  # noqa: BLE001
            kind, detail = _classify_error(exc)
            return {
                "model": model_id,
                "status": "error",
                "error_kind": kind,
                "detail": detail[:400],
                "latency": round(time.time() - started, 1),
            }

        if not getattr(resp, "choices", None):
            return {"model": model_id, "status": "no_choices",
                    "error_kind": "other",
                    "latency": round(time.time() - started, 1)}

        choice = resp.choices[0]
        msg = getattr(choice, "message", None)
        content = (getattr(msg, "content", None) or "").strip()
        reasoning = (getattr(msg, "reasoning", None) or "") if msg else ""
        finish = getattr(choice, "finish_reason", None)
        usage = getattr(resp, "usage", None)
        served = getattr(resp, "model", None)

        if content:
            return {
                "model": model_id,
                "served": served,
                "status": "ok",
                "finish": finish,
                "content_chars": len(content),
                "reasoning_chars": len(reasoning),
                "tokens_out": getattr(usage, "completion_tokens", None),
                "max_tokens": budget,
                "sample": content[:60].replace("\n", " "),
                "latency": round(time.time() - started, 1),
                "note": attempt_note,
            }

        # اگر بودجه تمام شده بود، یک‌بار با بودجه‌ی بیشتر امتحان کن
        if finish == "length" and attempt == 1 and budget < PROBE_MAX_TOKENS_RETRY:
            budget = PROBE_MAX_TOKENS_RETRY
            attempt_note = f"تلاش دوم با بودجه {budget}"
            continue

        status = "empty+length" if finish == "length" else (
            "reasoning_only" if reasoning else "empty"
        )
        return {
            "model": model_id,
            "served": served,
            "status": status,
            "error_kind": "token_budget",
            "finish": finish,
            "content_chars": len(content),
            "reasoning_chars": len(reasoning),
            "tokens_out": getattr(usage, "completion_tokens", None),
            "max_tokens": budget,
            "latency": round(time.time() - started, 1),
            "note": attempt_note,
        }

    return {"model": model_id, "status": "empty", "error_kind": "other",
            "latency": round(time.time() - started, 1)}


# ==================================================================
#  main
# ==================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="آزمون مدل‌های رایگان OpenRouter")
    parser.add_argument("--limit", type=int, default=8, help="تعداد مدل برای آزمون")
    parser.add_argument("--json", action="store_true", help="فقط چاپ فهرست مدل‌های رایگان")
    parser.add_argument("--test", type=str, default="", help="آزمون یک مدل مشخص")
    parser.add_argument("--raw", action="store_true", help="چاپ متن کامل خطاها")
    parser.add_argument(
        "--pddl", action="store_true",
        help="آزمون دامنه‌مرتبط: آیا مدل یک جفت PDDL معتبر می‌سازد؟"
    )
    args = parser.parse_args()

    print("=" * 76)
    print("آزمون مدل‌ها  |  BASE_URL:", CFG.BASE_URL)
    print(f"بودجه‌ی آزمون: {PROBE_MAX_TOKENS} توکن (تلاش دوم: {PROBE_MAX_TOKENS_RETRY})")
    print("=" * 76)

    if args.test:
        res = (probe_pddl if args.pddl else probe_one)(args.test)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["status"] == "ok" else 1

    free = fetch_free_models()
    print(f"\nاتصال به API برقرار است ✓   |   مدل‌های رایگان: {len(free)}\n")
    for row in free:
        ctx = f"{row['context']:,}" if isinstance(row["context"], int) else "?"
        print(f"  • {row['id']:<58} ctx={ctx}")

    if args.json:
        return 0

    if not free:
        print("\n✗ هیچ مدل رایگانی یافت نشد.")
        return 1

    targets = [r["id"] for r in free][: args.limit]
    print(f"\n{'-' * 76}")
    print(f"آزمون {len(targets)} مدل")
    print(f"{'-' * 76}")

    results = []
    for i, mid in enumerate(targets, 1):
        print(f"\n[{i}/{len(targets)}] {mid}")
        res = (probe_pddl if args.pddl else probe_one)(mid)
        results.append(res)

        icon = {"ok": "✓", "empty": "✗", "empty+length": "✗",
                "reasoning_only": "⚠", "error": "✗", "no_choices": "✗",
                "unparseable": "✗", "invalid_pddl": "✗"}.get(res["status"], "?")
        print(f"   {icon} status={res['status']} | finish={res.get('finish')} | "
              f"content={res.get('content_chars', 0)}ch | "
              f"reasoning={res.get('reasoning_chars', 0)}ch | "
              f"tokens={res.get('tokens_out')} / {res.get('max_tokens')} | "
              f"{res['latency']}s")
        if res.get("note"):
            print(f"      {res['note']}")
        if res.get("detail"):
            shown = res["detail"] if args.raw else res["detail"][:180]
            print(f"      → [{res.get('error_kind')}] {shown}")
        if res.get("sample"):
            print(f"      نمونه: {res['sample']!r}")
        if i < len(targets):
            time.sleep(3)

    # ---------- جمع‌بندی ----------
    working = [r for r in results if r["status"] == "ok"]
    kinds = Counter(r.get("error_kind") or "ok" for r in results)

    print("\n" + "=" * 76)
    print("خلاصه")
    print("=" * 76)
    print(f"  آزمون‌شده : {len(results)}")
    print(f"  سالم      : {len(working)}")
    for r in working:
        print(f"    ✓ {r['model']}  ({r['latency']}s, {r['content_chars']}ch)")

    print("\n  توزیع علت‌ها:")
    for kind, cnt in kinds.most_common():
        if kind == "ok":
            print(f"    [ok] {cnt}")
            continue
        label, _ = _ERROR_ADVICE.get(kind, ("نامشخص", ""))
        print(f"    [{kind}] {cnt} × {label}")

    # ---------- توصیه‌ی عملی ----------
    print("\n" + "-" * 76)
    print("توصیه")
    print("-" * 76)

    if working:
        best = min(working, key=lambda r: r["latency"])
        print("  ▶ این مدل را ثابت کنید تا اجراها تکرارپذیر باشند:")
        print(f'       os.environ["MODEL_TEACHER"] = "{best["model"]}"')
        return 0

    # همه شکست خوردند → بر اساس نوع غالب راهنمایی کن
    dominant = kinds.most_common(1)[0][0]
    if dominant == "rate_limit":
        print("  ✗ سهمیه‌ی روزانه/نرخ درخواست تمام شده است.")
        print("    - منتظر بازنشانی بمانید: نیمه‌شب UTC ≈ ۰۳:۳۰ بامداد تهران.")
        print("    - یا یک‌بار ۱۰ دلار اعتبار بخرید (سقف ۵۰ → ۱۰۰۰ درخواست/روز).")
        print("  ⏭ تا آن زمان می‌توانید کارهای بی‌نیاز از مدل را ادامه دهید:")
        print("       python diagnose.py")
        print("       python verify_few_shot.py")
    elif dominant == "token_budget":
        print("  ✗ هیچ مدلی با بودجه‌ی توکن پاسخ نداد (مدل‌ها استدلالی‌اند).")
        print("    - با --raw یک مدل را جداگانه ببینید:")
        print("       python probe_models.py --test <model-id> --raw")
        print("    - در config.py مقدار MAX_TOKENS_CEILING را بالا ببرید.")
    elif dominant in ("credits", "auth"):
        label, advice = _ERROR_ADVICE[dominant]
        print(f"  ✗ {label}. {advice}")
    elif dominant == "no_endpoint":
        print("  ✗ همه‌ی مدل‌های آزمون‌شده بدون ارائه‌دهنده‌ی فعال بودند.")
        print("    - با --limit بیشتر امتحان کنید یا چند دقیقه بعد دوباره بزنید.")
    elif dominant == "network":
        print("  ✗ مشکل شبکه. اتصال/پروکسی/فیلترشکن را بررسی کنید.")
    else:
        print("  ✗ علت غالب نامشخص است. خروجی --raw را برای بررسی بفرستید:")
        print("       python probe_models.py --limit 2 --raw")
    print()
    return 1


if __name__ == "__main__":
    sys.exit(main())
