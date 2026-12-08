#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_dataset.py — تبدیل رکوردهای خام خط‌لوله تولید داده به قالب آموزش SFT (JSONL).

ورودی : یک یا چند فایل JSON خروجی pilot.py (مثل final_batch01.json)
خروجی : data/train.jsonl ، data/val.jsonl ، data/test.jsonl ، data/stats.json ، data/STATS.md

نکات طراحی:
  • قالب پیش‌فرض «تگ‌محور» است: خروجی مدل بین <domain>...</domain> و <problem>...</problem>
    قرار می‌گیرد. دلیل: PDDL پرانتز و گیومه دارد؛ JSON escaping شکننده است و خطای آن
    به یک «خطای مدل» جعلی تبدیل می‌شود. با تگ، همان استخراج مقاوم خط‌لوله قابل استفاده است.
  • فقط رکوردهای status == "success" وارد می‌شوند (داده معتبرشده با برنامه‌ریز).
  • تقسیم پیش‌فرض لایه‌بندی‌شده روی (دامنه × سطح پیچیدگی) با نسبت ۷۰/۱۵/۱۵.
  • حالت جایگزین --split-mode leave-one-domain-out برای سنجش تعمیم بین‌دامنه‌ای
    (لازم برای فصل «قابلیت اعتماد»).
  • اگر حجم داده کم باشد، هشدار صریح چاپ می‌شود؛ این اسکریپت حجم را بزرگ نمی‌کند.

اجرا:
    python build_dataset.py ../uploads/final_batch01.json --out-dir data
    python build_dataset.py a.json b.json c.json --out-dir data --format json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------- پرامپت‌ها

SYSTEM_PROMPT = """تو یک متخصص برنامه‌ریزی نظامی و زبان PDDL هستی.
وظیفه تو تبدیل توصیف طبیعی یک سناریوی عملیاتی به یک جفت PDDL معتبر است.

قواعد الزامی:
۱. خروجی تو باید دقیقاً شامل دو بلوک باشد، هر کدام داخل تگ مربوطه:
   <domain> ... </domain>
   <problem> ... </problem>
۲. دامنه باید نوع‌ها (types)، محمولات (predicates) و اقدامات (actions) را کامل تعریف کند.
۳. هر اقدام باید پارامترها (parameters)، پیش‌شرط (precondition) و اثر (effect) داشته باشد.
۴. مسئله باید اشیا (objects)، وضعیت اولیه (init) و هدف (goal) را کامل تعریف کند.
۵. فقط از ساختار PDDL کلاسیک استفاده کن: :strips :typing :negative-preconditions
۶. نام‌ها و اعداد را انتزاعی نگه دار. هیچ نام یگان، کشور، یا مکان واقعی به کار نبر.
۷. مسئله باید حتماً حل‌پذیر باشد.
۸. هیچ توضیح یا متن اضافه‌ای بیرون از دو تگ ننویس."""

USER_TEMPLATE = """توصیف عملیاتی زیر را به یک جفت PDDL (domain + problem) تبدیل کن.

--- توصیف سناریو ---
{description}
--- پایان توصیف ---

یادآوری: خروجی فقط شامل بلوک <domain> و سپس بلوک <problem> باشد."""

ASSISTANT_TAG_TEMPLATE = """<domain>
{domain}
</domain>

<problem>
{problem}
</problem>"""


# ---------------------------------------------------------------- ابزارها


def load_records(paths: List[Path]) -> List[Dict[str, Any]]:
    """خواندن رکوردهای چند فایل و ادغام آن‌ها."""
    out: List[Dict[str, Any]] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise SystemExit(f"فایل {p} لیست نبود؛ خروجی pilot.py انتظار می‌رفت.")
        for r in data:
            r["_source_file"] = p.name
            out.append(r)
    return out


def is_usable(r: Dict[str, Any]) -> bool:
    """رکورد فقط وقتی معتبر است که موفق باشد و جفت PDDL کامل داشته باشد."""
    if r.get("status") != "success":
        return False
    pddl = r.get("pddl") or {}
    return bool(pddl.get("domain")) and bool(pddl.get("problem")) and bool(r.get("description"))


def fingerprint(r: Dict[str, Any]) -> str:
    """اثر انگشت برای شناسایی توصیف‌های تکراری."""
    key = (r.get("description", "").strip() + "||" + (r.get("pddl") or {}).get("domain", "")[:200])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def make_messages(r: Dict[str, Any], fmt: str) -> Dict[str, Any]:
    """ساخت یک نمونهٔ SFT از رکورد خام."""
    desc = r["description"].strip()
    pddl = r["pddl"]
    if fmt == "json":
        # قالب جایگزین: خروجی JSON. برای مقایسه در ablation نگه داشته شده است.
        assistant = json.dumps(
            {"domain": pddl["domain"], "problem": pddl["problem"]}, ensure_ascii=False, indent=1
        )
    else:
        assistant = ASSISTANT_TAG_TEMPLATE.format(
            domain=pddl["domain"].strip(), problem=pddl["problem"].strip()
        )

    meta = r.get("meta") or {}
    dmeta = meta.get("description") or {}
    pmeta = meta.get("pddl") or {}

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(description=desc)},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {
            "domain": r.get("domain"),
            "complexity": dmeta.get("complexity"),
            "variant": dmeta.get("variant"),
            "plan_cost": pddl.get("plan_cost"),
            "validated_by": pddl.get("validated_by"),
            "solution_found": pddl.get("solution_found"),
            "teacher": r.get("teacher"),
            "global_index": r.get("global_index"),
            "source_file": r.get("_source_file"),
        },
    }


def allocate(n: int, ratios: Dict[str, float]) -> Dict[str, int]:
    """تخصیص تعداد بر اساس نسبت، با تضمین جمع درست."""
    names = list(ratios)
    raw = {k: n * ratios[k] for k in names}
    base = {k: int(raw[k]) for k in names}
    rest = n - sum(base.values())
    order = sorted(names, key=lambda k: raw[k] - base[k], reverse=True)
    for k in order[:rest]:
        base[k] += 1
    return base


def stratified_split(
    items: List[Dict[str, Any]], ratios: Dict[str, float], seed: int
) -> Dict[str, List[Dict[str, Any]]]:
    """تقسیم لایه‌بندی‌شده روی (دامنه × پیچیدگی)."""
    rng = random.Random(seed)
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        m = it["meta"]
        groups[(m.get("domain"), m.get("complexity"))].append(it)

    splits: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ratios}
    carry: List[Dict[str, Any]] = []

    for _, group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        rng.shuffle(group)
        if len(group) < len(ratios):
            # گروه بسیار کوچک: به سبد باقی‌مانده می‌رود تا توزیع خراب نشود
            carry.extend(group)
            continue
        quota = allocate(len(group), ratios)
        idx = 0
        for name in ratios:
            splits[name].extend(group[idx : idx + quota[name]])
            idx += quota[name]

    # توزیع باقی‌مانده‌ها به نسبت تقریبی
    rng.shuffle(carry)
    for i, it in enumerate(carry):
        target = min(ratios, key=lambda k: len(splits[k]) / max(ratios[k], 1e-9))
        splits[target].append(it)

    for k in splits:
        rng.shuffle(splits[k])
    return splits


def leave_one_domain_out(
    items: List[Dict[str, Any]], test_domain: str, seed: int
) -> Dict[str, List[Dict[str, Any]]]:
    """یک دامنه کامل کنار گذاشته می‌شود؛ سنجش تعمیم بین‌دامنه‌ای."""
    rng = random.Random(seed)
    rest = [it for it in items if it["meta"].get("domain") != test_domain]
    test = [it for it in items if it["meta"].get("domain") == test_domain]
    rng.shuffle(rest)
    n_val = max(1, int(len(rest) * 0.15)) if len(rest) > 6 else 0
    return {"train": rest[n_val:], "val": rest[:n_val], "test": test}


# ---------------------------------------------------------------- آمار


def token_stats(samples: List[Dict[str, Any]], model_name: str | None) -> Dict[str, Any]:
    """آمار توکن با توکنایزر واقعی (اگر transformers و مدل در دسترس باشند)."""
    if not model_name:
        return {"available": False}
    try:
        from transformers import AutoTokenizer
    except Exception:
        return {"available": False, "reason": "transformers نصب نیست"}

    try:
        tok = AutoTokenizer.from_pretrained(model_name)
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"توکنایزر بارگذاری نشد: {type(e).__name__}"}

    totals, inparts, outparts = [], [], []
    for s in samples:
        msgs = s["messages"]
        full = tok.apply_chat_template(msgs, tokenize=False)
        pref = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        fi = len(tok(full, add_special_tokens=False)["input_ids"])
        pi = len(tok(pref, add_special_tokens=False)["input_ids"])
        totals.append(fi)
        inparts.append(pi)
        outparts.append(fi - pi)

    def summ(v: List[int]) -> Dict[str, float]:
        return {
            "min": min(v),
            "mean": round(statistics.mean(v), 1),
            "median": statistics.median(v),
            "p95": sorted(v)[min(len(v) - 1, int(len(v) * 0.95))],
            "max": max(v),
        }

    return {
        "available": True,
        "tokenizer": model_name,
        "total": summ(totals),
        "prompt_part": summ(inparts),
        "assistant_part": summ(outparts),
        "suggested_max_seq_len": 1024 if max(totals) <= 1000 else (2048 if max(totals) <= 2048 else 4096),
    }


def write_stats_md(path: Path, info: Dict[str, Any]) -> None:
    lines = ["# آمار مجموعه‌داده آموزش (تولیدشده خودکار)", ""]
    lines.append(f"- تعداد رکورد ورودی خام: **{info['raw_records']}**")
    lines.append(f"- رکورد قابل استفاده: **{info['usable']}**")
    lines.append(f"- تکراری حذف‌شده: **{info['duplicates']}**")
    lines.append(f"- قالب خروجی مدل: `{info['format']}`")
    lines.append(f"- حالت تقسیم: `{info['split_mode']}`")
    lines.append("")
    lines.append("## تعداد در هر بخش")
    lines.append("")
    lines.append("| بخش | تعداد |")
    lines.append("|---|---:|")
    for k, v in info["splits"].items():
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("## توزیع دامنه × پیچیدگی")
    lines.append("")
    doms = info["domains"]
    comps = info["complexities"]
    lines.append("| دامنه | " + " | ".join(comps) + " | جمع |")
    lines.append("|---|" + "---:|" * (len(comps) + 1))
    for d in doms:
        row = [str(info["grid"].get(d, {}).get(c, 0)) for c in comps]
        lines.append(f"| {d} | " + " | ".join(row) + f" | {sum(int(x) for x in row)} |")
    lines.append("")
    lines.append("## طول پلن (شاهد حل‌پذیری)")
    lines.append("")
    pc = [p for p in info["plan_costs"] if isinstance(p, int)]
    if pc:
        lines.append(f"- کمینه {min(pc)} · میانگین {statistics.mean(pc):.1f} · بیشینه {max(pc)} · تعداد {len(pc)}")
    else:
        lines.append("- داده‌ای موجود نیست")
    lines.append("")
    lines.append("## توکن (اندازه‌گیری واقعی)")
    lines.append("")
    ts = info["tokens"]
    if ts.get("available"):
        lines.append(f"توکنایزر: `{ts['tokenizer']}`")
        lines.append("")
        lines.append("| بخش | کمینه | میانگین | میانه | صدک ۹۵ | بیشینه |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for key, label in (("total", "کل نمونه"), ("prompt_part", "پرامپت (system+user)"), ("assistant_part", "پاسخ مدل (PDDL)")):
            s = ts[key]
            lines.append(f"| {label} | {s['min']} | {s['mean']} | {s['median']} | {s['p95']} | {s['max']} |")
        lines.append("")
        lines.append(f"**پیشنهاد max_seq_len: {ts['suggested_max_seq_len']}**")
    else:
        lines.append(f"اندازه‌گیری نشد ({ts.get('reason', 'دلیل نامشخص')})")
    lines.append("")
    if info["warnings"]:
        lines.append("## هشدارها")
        lines.append("")
        for w in info["warnings"]:
            lines.append(f"- ⚠️ {w}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description="ساخت فایل‌های آموزش SFT از خروجی خط‌لوله")
    ap.add_argument("inputs", nargs="+", type=Path, help="فایل‌های JSON خروجی pilot.py")
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--format", choices=["tags", "json"], default="tags")
    ap.add_argument("--split-mode", choices=["stratified", "leave-one-domain-out"], default="stratified")
    ap.add_argument("--test-domain", default="special_operations", help="برای حالت leave-one-domain-out")
    ap.add_argument("--ratios", default="0.70,0.15,0.15", help="train,val,test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-3B-Instruct",
                    help="نام مدل برای اندازه‌گیری توکن؛ خالی بگذارید تا رد شود")
    args = ap.parse_args()

    ratios_list = [float(x) for x in args.ratios.split(",")]
    if len(ratios_list) != 3 or abs(sum(ratios_list) - 1.0) > 1e-6:
        raise SystemExit("نسبت‌ها باید سه عدد با جمع ۱ باشند، مثلاً 0.70,0.15,0.15")
    ratios = dict(zip(["train", "val", "test"], ratios_list))

    raw = load_records(args.inputs)
    usable = [r for r in raw if is_usable(r)]

    # حذف تکراری
    seen, deduped, dups = set(), [], 0
    for r in usable:
        fp = fingerprint(r)
        if fp in seen:
            dups += 1
            continue
        seen.add(fp)
        deduped.append(r)

    samples = [make_messages(r, args.format) for r in deduped]

    if args.split_mode == "leave-one-domain-out":
        splits = leave_one_domain_out(samples, args.test_domain, args.seed)
    else:
        splits = stratified_split(samples, ratios, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        p = args.out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # آمار
    grid: Dict[str, Counter] = defaultdict(Counter)
    for s in samples:
        m = s["meta"]
        grid[m.get("domain") or "?"][m.get("complexity") or "?"] += 1

    warnings: List[str] = []
    n = len(samples)
    if n < 100:
        warnings.append(
            f"حجم داده ({n} نمونه) برای آموزش واقعی کم است؛ این فایل برای smoke test و "
            "اعتبارسنجی خط‌لوله مناسب است، نه برای فاین‌تیون نهایی."
        )
    if len(splits.get("val", [])) < 5 or len(splits.get("test", [])) < 5:
        warnings.append("بخش اعتبارسنجی یا آزمون کمتر از ۵ نمونه دارد؛ معیارها ناپایدار خواهند بود.")
    for name, rows in splits.items():
        miss = {c for c in ("پایین", "متوسط", "بالا")} - {r["meta"].get("complexity") for r in rows}
        if miss:
            warnings.append(f"در بخش {name} سطوح پیچیدگی {sorted(miss)} نماینده ندارند.")

    info = {
        "raw_records": len(raw),
        "usable": len(usable),
        "duplicates": dups,
        "kept": n,
        "format": args.format,
        "split_mode": args.split_mode,
        "splits": {k: len(v) for k, v in splits.items()},
        "domains": sorted(grid),
        "complexities": ["پایین", "متوسط", "بالا"],
        "grid": {d: dict(c) for d, c in grid.items()},
        "plan_costs": [s["meta"].get("plan_cost") for s in samples],
        "tokens": token_stats(samples, args.tokenizer or None),
        "warnings": warnings,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    write_stats_md(args.out_dir / "STATS.md", info)

    print(f"✅ ساخته شد: {args.out_dir}/")
    print(f"   raw={len(raw)}  usable={len(usable)}  dup={dups}  kept={n}")
    print(f"   splits: " + ", ".join(f"{k}={v}" for k, v in info["splits"].items()))
    if info["tokens"].get("available"):
        t = info["tokens"]
        print(f"   tokens: total max={t['total']['max']} mean={t['total']['mean']} → max_seq_len={t['suggested_max_seq_len']}")
    for w in warnings:
        print(f"   ⚠️ {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
