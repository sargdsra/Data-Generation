# -*- coding: utf-8 -*-
"""
pilot.py  —  اجرای پایلوت/تولید داده (نسخه ۲)
===============================================
این اسکریپت خط لوله را روی چند دامنه و چند سناریو اجرا می‌کند و نتایج را
به‌صورت «افزودنی» در فایل JSON ذخیره می‌کند: رکوردهای اجراهای قبلی حفظ
می‌شوند و رکوردهای جدید به انتهای آرایه اضافه می‌گردند.

نمونه‌های اجرا
--------------
    # پایلوت کوچک: ۲ سناریو از هر دامنه = ۱۰ رکورد
    python pilot.py --n 2

    # فقط دو دامنه
    python pilot.py --n 3 --domains fire_support,logistics

    # پاک کردن نتایج قبلی و شروع تازه
    python pilot.py --n 2 --fresh

    # تولید کامل ۵۰۰ سناریو (۱۰۰ از هر دامنه)
    python pilot.py --n 100
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List

import config as CFG
from generate import (
    ATTEMPT_LOG,
    MODEL_USAGE,
    generate_description,
    generate_pddl_with_validation,
    pipeline_status,
    teacher_for_index,
)

CFG.ensure_dirs()


# ==================================================================
#  ذخیره‌سازی افزودنی
# ==================================================================
def load_existing(path: str) -> List[Dict[str, Any]]:
    """خواندن نتایج قبلی؛ اگر فایل نبود یا معتبر نبود، آرایه‌ی خالی."""
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        # سازگاری با ساختار قدیمی {"runs": [...]}
        if isinstance(data, dict) and isinstance(data.get("runs"), list):
            flat: List[Dict[str, Any]] = []
            for run in data["runs"]:
                flat.extend(run.get("results", []))
            return flat
        print(f"⚠ ساختار فایل {path} ناشناخته است؛ از صفر شروع می‌کنیم.")
        return []
    except (json.JSONDecodeError, OSError) as exc:
        print(f"⚠ خواندن فایل نتایج ناموفق بود ({exc})؛ از صفر شروع می‌کنیم.")
        return []


def save_results(path: str, records: List[Dict[str, Any]]) -> None:
    """نوشتن اتمیک برای جلوگیری از خرابی فایل در صورت قطع اجرا."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# ==================================================================
#  حلقه‌ی اصلی
# ==================================================================
def run(
    scenarios_per_domain: int,
    domains: List[str],
    out_path: str,
    append: bool = True,
) -> List[Dict[str, Any]]:
    status = pipeline_status()

    print("=" * 68)
    print("وضعیت خط لوله")
    print("=" * 68)
    print(f"  مدل معلم            : {status['model']}")
    if status.get("multi_teacher"):
        for model, weight in status["teachers"]:
            print(f"      • {model}  (وزن {weight})")
    print(f"  fallback روتر       : "
          f"{'✓ ' + status['router_fallback'][1] if status['router_fallback'][0] else '— خاموش'}")
    print(f"  بذرهای صحنه         : {status['scene_variants']}")
    print(f"  دستور Fast Downward : {status.get('fast_downward_cmd') or '✗ پیدا نشد'}")
    print(f"  برنامه‌ریز پشتیبان  : {'✓ فعال' if status['strips_fallback'] else '✗'}")
    print(f"  PyVAL (نحوی)        : {'✓ در دسترس' if status['pyval'] else '— نیست (از بازرسی ساختاری استفاده می‌شود)'}")
    print(f"  پرامپت‌ها            : {'✓' if status['prompts_ready'] else '✗ اجرا کنید: python setup_prompts.py'}")
    print(f"  Few-shot            : {'✓' if status['few_shot_loaded'] else '✗ اجرا کنید: python setup_prompts.py'}")

    if not status["prompts_ready"] or not status["few_shot_loaded"]:
        print("\n✗ پیش‌نیازهای پرامپت کامل نیست. اجرا متوقف شد.")
        return []

    if not status["fast_downward"]:
        if status["strips_fallback"]:
            print("\n⚠ Fast Downward پیدا نشد؛ اعتبارسنجی معنایی با «برنامه‌ریز پشتیبان»")
            print("  (جست‌وجوی سطح‌اول خالص پایتون) انجام می‌شود. برای معیار رسمی،")
            print("  اجرا کنید: python diagnose.py\n")
        else:
            print("\n⚠ هیچ برنامه‌ریزی در دسترس نیست؛ اعتبارسنجی معنایی انجام نمی‌شود")
            print("  و نمونه‌ها با solution_found=null ثبت می‌شوند.\n")

    if not os.getenv(CFG.API_KEY_ENV):
        print(f"\n✗ متغیر محیطی {CFG.API_KEY_ENV} تنظیم نشده است. اجرا متوقف شد.")
        print("  در Colab: از Secrets استفاده کنید یا:")
        print(f'    import os; os.environ["{CFG.API_KEY_ENV}"] = "sk-or-..."')
        return []

    total_planned = scenarios_per_domain * len(domains)
    print(f"\nبرنامه: {scenarios_per_domain} سناریو × {len(domains)} دامنه = {total_planned} سناریو\n")

    records: List[Dict[str, Any]] = load_existing(out_path) if append else []
    previous_count = len(records)
    if previous_count:
        print(f"ℹ {previous_count} رکورد قبلی در فایل موجود است و حفظ می‌شود.\n")

    run_stamp = datetime.now().isoformat(timespec="seconds")
    new_records: List[Dict[str, Any]] = []
    # شماره‌ی سراسری سناریو → انتخاب قطعی teacher/پیچیدگی/صحنه.
    # از تعداد رکوردهای موجود ادامه می‌دهیم تا در اجراهای افزودنی،
    # بذر صحنه و سطح پیچیدگی تکراری نشوند.
    global_index = previous_count

    for domain in domains:
        print("-" * 68)
        print(f"دامنه: {domain}")
        print("-" * 68)

        for idx in range(1, scenarios_per_domain + 1):
            print(f"\n[{domain} {idx}/{scenarios_per_domain}]")
            started = time.time()

            record: Dict[str, Any] = {
                "domain": domain,
                "scenario_index": idx,
                "global_index": global_index,
                "run_timestamp": run_stamp,
                "teacher": teacher_for_index(global_index),
                "description": None,
                "pddl": None,
                "status": "failed",
                "error": None,
                "meta": {},
            }
            current_index = global_index
            global_index += 1

            try:
                # ---------- مرحله ۱ ----------
                description, desc_meta = generate_description(
                    domain, index=current_index, teacher=record["teacher"]
                )
                record["meta"]["description"] = desc_meta

                if description is None:
                    record["status"] = "failed"
                    record["error"] = (
                        "description_invalid | "
                        + str(desc_meta.get("reason", "unknown"))
                    )
                    print("  ✗ توصیف معتبر تولید نشد")
                else:
                    print(f"  ✓ توصیف ({len(description)} کاراکتر) | "
                          f"پیچیدگی={desc_meta.get('complexity')}")

                    # ---------- مرحله ۲ ----------
                    pair, error, pddl_meta = generate_pddl_with_validation(
                        description, domain,
                        index=current_index, teacher=record["teacher"],
                    )
                    record["description"] = description
                    record["meta"]["pddl"] = pddl_meta

                    if pair is None:
                        record["status"] = "failed"
                        record["error"] = error
                        print(f"  ✗ {str(error)[:140]}")
                    else:
                        record["status"] = "success"
                        record["pddl"] = pair
                        cost = pair.get("plan_cost")
                        by = pair.get("validated_by", "?")
                        print(f"  ✓ PDDL معتبر  (طول پلن: {cost} | اعتبارسنج: {by})")

            except Exception as exc:  # noqa: BLE001
                record["status"] = "crashed"
                record["error"] = f"{type(exc).__name__}: {exc}"
                print(f"  ⚠ استثنای غیرمنتظره: {exc}")

            record["elapsed_sec"] = round(time.time() - started, 1)
            new_records.append(record)

            # ذخیره‌ی افزایشی (crash-safe)
            save_results(out_path, records + new_records)
            print(f"  ⏱ {record['elapsed_sec']}s  |  ذخیره شد "
                  f"({len(records) + len(new_records)} رکورد)")

    all_records = records + new_records
    save_results(out_path, all_records)

    print_summary(new_records, total_planned, out_path, previous_count)
    return all_records


# ==================================================================
#  گزارش پایانی
# ==================================================================
def print_summary(
    new_records: List[Dict[str, Any]],
    planned: int,
    out_path: str,
    previous_count: int,
) -> None:
    print("\n" + "=" * 68)
    print("خلاصه‌ی این اجرا")
    print("=" * 68)

    statuses = Counter(r["status"] for r in new_records)
    n = len(new_records)
    ok = statuses.get("success", 0)

    print(f"  اجراشده          : {n} از {planned}")
    print(f"  موفق              : {ok}")
    print(f"  ناموفق            : {statuses.get('failed', 0)}")
    print(f"  کرش               : {statuses.get('crashed', 0)}")
    print(f"  نرخ موفقیت        : {ok / n * 100:.1f}%" if n else "  نرخ موفقیت: —")

    print("\n  به تفکیک دامنه:")
    by_domain: Dict[str, Counter] = defaultdict(Counter)
    for r in new_records:
        by_domain[r["domain"]][r["status"]] += 1
    print(f"    {'دامنه':<26}{'کل':>4}{'موفق':>6}{'نرخ':>8}")
    for dom, counter in by_domain.items():
        t = sum(counter.values())
        s = counter.get("success", 0)
        print(f"    {dom:<26}{t:>4}{s:>6}{(s / t * 100):>7.0f}%")

    print("\n  دسته‌بندی خطاها:")
    err_counter: Counter = Counter()
    for r in new_records:
        if r["status"] == "success":
            continue
        msg = (r.get("error") or "بدون پیام")
        key = msg.split("|")[0].strip()[:70]
        err_counter[key] += 1
    if err_counter:
        for key, cnt in err_counter.most_common():
            print(f"    [{cnt:>2}x] {key}")
    else:
        print("    —")

    # ---- تفکیک ابزار اعتبارسنج (برای گزارش) ----
    by_tool = Counter(
        (r.get("pddl") or {}).get("validated_by", "?")
        for r in new_records if r["status"] == "success"
    )
    if by_tool:
        print("\n  اعتبارسنج معنایی موفق‌ها:")
        for tool, cnt in by_tool.most_common():
            print(f"    {cnt:>3}x  {tool}")

    if MODEL_USAGE:
        print("\n  مدل‌های واقعی استفاده‌شده (برای گزارش):")
        per_model: Dict[str, Counter] = defaultdict(Counter)
        for u in MODEL_USAGE:
            if not u.get("model"):
                continue
            per_model[u["model"]][u.get("status", "?")] += 1
        for model, counter in sorted(per_model.items(), key=lambda kv: -sum(kv[1].values())):
            ok_n = counter.get("ok", 0)
            total_n = sum(counter.values())
            others = {k: v for k, v in counter.items() if k != "ok"}
            print(f"    {model:<52} ok={ok_n}/{total_n}   {others if others else ''}")

    if ATTEMPT_LOG:
        print("\n  علت‌های پاسخ خالی/ناموفق مدل:")
        reasons = Counter()
        for a in ATTEMPT_LOG:
            reasons[a] += 1
        for reason, cnt in reasons.most_common():
            print(f"    [{cnt:>2}x] {reason}")

    print(f"\n  رکوردهای قبلی (حفظ‌شده): {previous_count}")
    print(f"  فایل نتایج: {out_path}")
    print("=" * 68)


# ==================================================================
#  CLI
# ==================================================================
def main() -> int:
    parser = argparse.ArgumentParser(
        description="اجرای خط لوله تولید داده (نسخه ۲)"
    )
    parser.add_argument(
        "--n", type=int, default=2,
        help="تعداد سناریو برای هر دامنه (پیش‌فرض: ۲)"
    )
    parser.add_argument(
        "--domains", type=str, default="",
        help="فهرست دامنه‌ها با کاما؛ خالی = همه‌ی دامنه‌ها"
    )
    parser.add_argument(
        "--out", type=str, default=CFG.RESULTS_FILE,
        help="مسیر فایل JSON نتایج"
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="پاک کردن نتایج قبلی و شروع تازه"
    )
    args = parser.parse_args()

    domains = (
        [d.strip() for d in args.domains.split(",") if d.strip()]
        if args.domains
        else list(CFG.DOMAINS)
    )
    unknown = [d for d in domains if d not in CFG.DOMAINS]
    if unknown:
        print(f"✗ دامنه‌های ناشناخته: {unknown}")
        print(f"  دامنه‌های مجاز: {CFG.DOMAINS}")
        return 2

    run(
        scenarios_per_domain=args.n,
        domains=domains,
        out_path=args.out,
        append=not args.fresh,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
