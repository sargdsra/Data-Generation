# -*- coding: utf-8 -*-
"""
generate.py  —  هسته‌ی خط لوله تولید داده (نسخه ۲)
====================================================
این نسخه بر پایه‌ی تحلیل پایلوت ۱ بازنویسی شده است. چهار تغییر بنیادی:

  ۱. **تفکیک پرامپت دو مرحله**
     مرحله ۱ (توصیف طبیعی) و مرحله ۲ (PDDL) پرامپت‌های مستقل دارند.
     در پایلوت ۱، پرامپت PDDL در هر دو مرحله استفاده می‌شد و نتیجه‌اش این بود
     که ۱۰۰٪ «توصیف‌ها» در واقع PDDL بودند.

  ۲. **اعتبارسنجی گارد ورودی**
     پیش از رفتن به مرحله ۲، خودِ توصیف اعتبارسنجی می‌شود.

  ۳. **لایه‌ی پاک‌سازی (sanitizer)**
     خروجی مدل قبل از رسیدن به اعتبارسنج نحوی پاک‌سازی می‌شود.

  ۴. **مدیریت خطای واقعی + سقف توکن**
     خطاهای 429/خالی/JSON نامعتبر از هم تفکیک می‌شوند، max_tokens تعیین شده،
     و پیام واقعی اعتبارسنج در نتایج ذخیره می‌شود.

نقاط ورود اصلی:
    generate_description(domain, ...)               → (desc, meta)
    generate_pddl_with_validation(desc, domain)     → (pair, error, meta)
    pipeline_status()                               → وضعیت ابزارها
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import config as CFG
from validators.sanitizer import (
    clean_pair,
    extract_pddl_pair,
    paren_balanced,
    structural_precheck,
)
from validators.semantic import (
    check_solvability,
    describe_environment,
    fast_downward_available,
    strips_available,
)
from validators.syntactic import syntax_available, validate_syntax

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore

CFG.ensure_dirs()

# ------------------------------------------------------------------
# کلاینت (Lazy) و شمارنده‌ها
# ------------------------------------------------------------------
_CLIENT = None
_CALL_COUNTER = 0
MODEL_USAGE: List[Dict[str, Any]] = []   # ثبت مدل واقعی هر تماس
ATTEMPT_LOG: List[str] = []              # علت پاسخ‌های خالی/ناموفق

# بذرهای تنوع صحنه از config خوانده می‌شوند (۱۸ بذر)
_SCENE_VARIANTS = CFG.SCENE_VARIANTS


# ==================================================================
#  انتخاب teacher (تک‌مدلی یا چند‌مدلی با سهمیه‌ی ثابت)
# ==================================================================
def teacher_for_index(index: int) -> str:
    """
    انتخاب قطعی teacher بر اساس شماره‌ی سناریو.

    - اگر CFG.TEACHERS خالی باشد → حالت تک‌مدلی (baseline) با MODEL_TEACHER.
    - در غیر این صورت → انتخاب دوره‌ای وزنی و **قطعی** (نه تصادفی)،
      تا توزیع teacher قابل بازتولید و قابل گزارش باشد.

    مثال با وزن‌های [6, 3, 1]: ۶۰٪ اول، ۳۰٪ دوم، ۱۰٪ سوم.
    """
    if not CFG.TEACHERS:
        return CFG.MODEL_TEACHER

    weighted: List[str] = []
    for model, weight in CFG.TEACHERS:
        weighted.extend([model] * max(int(weight), 0))
    if not weighted:
        return CFG.MODEL_TEACHER
    return weighted[index % len(weighted)]


def complexity_for_index(index: int) -> str:
    """سطح پیچیدگی قطعی و چرخه‌ای، مطابق توزیع ۳۰/۴۰/۳۰."""
    return CFG.COMPLEXITY_CYCLE[index % len(CFG.COMPLEXITY_CYCLE)]


def variant_for_index(index: int) -> str:
    """بذر صحنه‌ی قطعی و چرخه‌ای (قابل بازتولید)."""
    return CFG.SCENE_VARIANTS[index % len(CFG.SCENE_VARIANTS)]


# ==================================================================
#  ابزارهای پایه
# ==================================================================
def _client():
    """ساخت کلاینت OpenAI-compatible در اولین استفاده."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    if OpenAI is None:
        raise RuntimeError("کتابخانه openai نصب نیست. اجرا کنید: pip install openai")
    api_key = os.getenv(CFG.API_KEY_ENV)
    if not api_key:
        raise RuntimeError(
            f"متغیر محیطی {CFG.API_KEY_ENV} تنظیم نشده است. "
            f"در Colab: از Secrets استفاده کنید یا os.environ بگذارید."
        )
    _CLIENT = OpenAI(
        api_key=api_key,
        base_url=CFG.BASE_URL,
        default_headers={"X-Title": "Military-SLM-Planning-Dataset"},
    )
    return _CLIENT


def _log(message: str) -> None:
    """چاپ و ثبت لاگ در فایل."""
    stamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    try:
        log_path = os.path.join(CFG.LOG_DIR, "pipeline.log")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_few_shot() -> Dict[str, List[Dict[str, str]]]:
    """بارگذاری مثال‌های طلایی؛ در صورت نبود، خطای روشن می‌دهد."""
    if not os.path.isfile(CFG.FEW_SHOT_JSON):
        raise FileNotFoundError(
            f"فایل {CFG.FEW_SHOT_JSON} یافت نشد. ابتدا «python setup_prompts.py» را اجرا کنید."
        )
    with open(CFG.FEW_SHOT_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


# ==================================================================
#  تماس با مدل
# ==================================================================
def call_llm(
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    tag: str = "",
    model: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    یک تماس با مدل زبانی، با backoff نمایی برای 429 و بازآزمون هوشمند.

    نسخه ۲.۲ — دو بهبود مهم برای ریشه‌یابی «مدل نتیجه‌ای برنمی‌گرداند»:
      * نام مدلِ واقعی در **هر تلاش** (حتی ناموفق) چاپ و ثبت می‌شود،
        همراه با finish_reason و مصرف توکن.
      * اگر پاسخ خالی باشد و علت «اتمام توکن» (reasoning length) باشد،
        سقف توکن به‌صورت خودکار افزایش می‌یابد و دوباره تلاش می‌شود.
        مدل‌های استدلالی (R1، GPT-OSS و مشابه) بودجه‌ی توکن را صرف
        «فکر کردن» می‌کنند و content خالی برمی‌گردانند.
    """
    global _CALL_COUNTER

    requested_model = model or CFG.MODEL_TEACHER
    meta: Dict[str, Any] = {
        "tag": tag, "attempts": 0, "model": None, "requested_model": requested_model,
        "len": 0, "finish_reason": None, "fallback_used": False,
    }
    client = _client()
    budget = max_tokens
    used_fallback = False

    for attempt in range(1, CFG.MAX_RETRIES_LLM + 1):
        meta["attempts"] = attempt

        # فاصله‌گذاری بین تماس‌ها (به‌جز اولین تماس کل اجرا)
        if _CALL_COUNTER > 0:
            time.sleep(CFG.SLEEP_BETWEEN_CALLS)
        _CALL_COUNTER += 1

        try:
            response = client.chat.completions.create(
                model=requested_model,
                temperature=temperature,
                max_tokens=budget,
                messages=[{"role": "user", "content": prompt}],
                timeout=CFG.REQUEST_TIMEOUT,
            )
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status_code", None)
            body = getattr(exc, "body", None)
            text = str(exc)
            if status == 429 or "429" in text or "rate" in text.lower():
                # اگر مدل اصلی محدود شده و fallback مجاز است، یک‌بار امتحان کن
                if (CFG.ENABLE_ROUTER_FALLBACK and not used_fallback
                        and requested_model != CFG.ROUTER_FALLBACK_MODEL):
                    used_fallback = True
                    meta["fallback_used"] = True
                    requested_model = CFG.ROUTER_FALLBACK_MODEL
                    _log(f"  ↪ 429 از مدل اصلی؛ تغییر موقت به "
                         f"{CFG.ROUTER_FALLBACK_MODEL} [{tag}]")
                    continue
                wait = min(2 ** attempt * 5, CFG.MAX_BACKOFF_SECONDS)
                _log(f"  ⚠ 429 (محدودیت نرخ). مکث {wait}s … [{tag}]")
                time.sleep(wait)
                continue
            _log(
                f"  ⚠ خطای تماس [{tag}] {type(exc).__name__}"
                f"{f' status={status}' if status else ''}: {text[:160]}"
            )
            if body:
                _log(f"     body: {str(body)[:200]}")
            time.sleep(2)
            continue

        # --- نام مدل را حتی وقتی پاسخ خالی است ثبت کن ---
        model_name = getattr(response, "model", None)
        meta["model"] = model_name or meta["model"]

        if not getattr(response, "choices", None):
            if CFG.LOG_ACTUAL_MODEL:
                MODEL_USAGE.append({"tag": tag, "model": model_name,
                                    "attempt": attempt, "status": "no_choices"})
            _log(f"  ⚠ پاسخ بدون choices | model={model_name} [{tag}]")
            time.sleep(2)
            continue

        choice = response.choices[0]
        finish = getattr(choice, "finish_reason", None)
        meta["finish_reason"] = finish
        message = getattr(choice, "message", None)
        content = (getattr(message, "content", None) or "").strip()
        reasoning = (getattr(message, "reasoning", None) or "") if message else ""
        usage = getattr(response, "usage", None)
        completion_tokens = getattr(usage, "completion_tokens", None)

        _log(
            f"  ← model={model_name} | finish={finish} | "
            f"content={len(content)} chars | reasoning={len(reasoning)} chars | "
            f"tokens_out={completion_tokens} | max_tokens={budget} [{tag}]"
        )

        if content:
            meta["len"] = len(content)
            if CFG.LOG_ACTUAL_MODEL:
                MODEL_USAGE.append({"tag": tag, "model": model_name,
                                    "attempt": attempt, "status": "ok"})
            return content, meta

        if CFG.LOG_ACTUAL_MODEL:
            MODEL_USAGE.append({"tag": tag, "model": model_name, "attempt": attempt,
                                "status": finish or "empty"})

        # --- پاسخ خالی: تشخیص علت ---
        if finish == "length":
            ATTEMPT_LOG.append("finish=length (بودجه توکن تمام شد)")
            if budget < CFG.MAX_TOKENS_CEILING:
                budget = min(budget * 2, CFG.MAX_TOKENS_CEILING)
                _log(f"  ⚠ بودجه‌ی توکن تمام شد؛ افزایش به {budget} و تلاش مجدد")
            else:
                _log("  ✗ بودجه‌ی توکن کافی نبود حتی در سقف؛ مدل دیگری انتخاب کنید")
        elif reasoning:
            ATTEMPT_LOG.append("فقط reasoning تولید شد، content خالی")
            _log("  ⚠ مدل فقط «استدلال» تولید کرد و content خالی ماند "
                 "(مدل استدلالی بدون بودجه‌ی کافی)")
        elif finish == "content_filter":
            ATTEMPT_LOG.append("content_filter")
            _log("  ⚠ پاسخ توسط فیلتر محتوا حذف شد")
        else:
            ATTEMPT_LOG.append(f"پاسخ خالی (finish={finish})")
            _log(f"  ⚠ پاسخ خالی (finish={finish}) از مدل {model_name}")

        time.sleep(2)

    _log(f"  ✗ همه‌ی {CFG.MAX_RETRIES_LLM} تلاش ناموفق بود [{tag}] — "
         f"آخرین مدل: {meta['model']}")
    return None, meta


# ==================================================================
#  مرحله ۱ — تولید توصیف طبیعی
# ==================================================================
_DESC_REQUIRED_SECTIONS = [
    "[زمینه مأموریت]",
    "[وضعیت خودی]",
    "[وضعیت دشمن]",
    "[محیط]",
    "[محدودیت‌ها]",
    "[هدف عملیاتی]",
]

_CODE_MARKERS = re.compile(
    r"(\(define|:action|:precondition|:effect|\"domain\"|\"problem\"|```)", re.IGNORECASE
)


def is_valid_description(text: Optional[str]) -> Tuple[bool, str]:
    """
    گارد ورودی مرحله ۲: آیا متن، واقعاً یک «توصیف طبیعی» است؟
    این دقیقاً همان گاردی است که در پایلوت ۱ نبود.
    """
    if not text:
        return False, "پاسخ خالی بود."
    if len(text) < 120:
        return False, f"پاسخ بسیار کوتاه است ({len(text)} کاراکتر)."
    if _CODE_MARKERS.search(text):
        return False, "پاسخ شامل کد یا JSON است، نه توصیف طبیعی."
    missing = [s for s in _DESC_REQUIRED_SECTIONS if s not in text]
    if len(missing) > 2:
        return False, "بخش‌های الزامی غایب: " + ", ".join(missing)
    return True, ""


def build_description_prompt(
    domain: str,
    constraints: str,
    variant: str,
    example_description: Optional[str],
    complexity: Optional[str] = None,
) -> str:
    """ساخت پرامپت مرحله ۱."""
    parts: List[str] = [load_text(CFG.PROMPT_DESCRIPTION)]

    if example_description:
        parts.append(
            "نمونه‌ی سبک نگارش (فقط از نظر ساختار و لحن الگو بگیر، محتوا را تکرار نکن):\n"
            "---\n" + example_description.strip() + "\n---"
        )

    complexity_line = ""
    if complexity and complexity in CFG.COMPLEXITY_LEVELS:
        complexity_line = (
            f"سطح پیچیدگی الزامی: {complexity} — {CFG.COMPLEXITY_LEVELS[complexity]}\n"
        )

    parts.append(
        f"دامنه‌ی هدف: {domain}\n"
        f"ویژگی صحنه: {variant}\n"
        f"{complexity_line}"
        f"محدودیت‌های اضافی: {constraints or 'ندارد'}\n\n"
        "حالا یک سناریوی تازه و متفاوت با نمونه‌های قبلی بنویس. "
        "دقیقاً شش بخش الزامی را با همان سرتیترها بیاور. هیچ کدی ننویس."
    )
    return "\n\n".join(parts)


def generate_description(
    domain: str,
    constraints: str = "",
    variant: Optional[str] = None,
    index: int = 0,
    teacher: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    تولید و اعتبارسنجی توصیف طبیعی سناریو.

    index برای انتخاب قطعی teacher و سطح پیچیدگی استفاده می‌شود؛
    teacher در صورت ارسال، بر انتخاب خودکار اولویت دارد.
    """
    few_shot = load_few_shot()
    examples = few_shot.get(domain) or []
    example_description = examples[0]["description"] if examples else None

    variant = variant or variant_for_index(index)
    complexity = complexity_for_index(index)
    chosen_teacher = teacher or teacher_for_index(index)

    meta: Dict[str, Any] = {
        "attempts": 0, "models": [], "reason": "",
        "teacher": chosen_teacher, "complexity": complexity, "variant": variant,
    }

    correction = ""
    for attempt in range(1, CFG.MAX_ATTEMPTS_DESCRIPTION + 1):
        meta["attempts"] = attempt
        prompt = build_description_prompt(
            domain, constraints, variant, example_description, complexity
        )
        if correction:
            prompt += "\n\nاصلاحیه‌ی اجباری: " + correction

        text, call_meta = call_llm(
            prompt,
            temperature=CFG.TEMPERATURE_DESCRIPTION,
            max_tokens=CFG.MAX_TOKENS_DESCRIPTION,
            tag=f"desc:{domain}#{attempt}",
            model=chosen_teacher,
        )
        if call_meta.get("model"):
            meta["models"].append(call_meta["model"])
        if call_meta.get("fallback_used"):
            meta["fallback_used"] = True

        ok, reason = is_valid_description(text)
        if ok:
            meta.pop("reason", None)
            return text, meta

        meta["reason"] = reason
        _log(f"  ⚠ توصیف نامعتبر ({reason}) — تلاش مجدد")
        correction = (
            f"پاسخ قبلی تو رد شد چون {reason} "
            "این بار فقط متن سناریو با شش بخش الزامی بنویس؛ هیچ کد، JSON یا بک‌تیک ننویس."
        )

    return None, meta


# ==================================================================
#  مرحله ۲ — تولید PDDL با اعتبارسنجی چندلایه
# ==================================================================
def build_pddl_prompt(description: str, domain: str) -> str:
    """ساخت پرامپت مرحله ۲ به همراه یک مثال کامل ورودی→خروجی."""
    few_shot = load_few_shot()
    parts: List[str] = [load_text(CFG.PROMPT_PDDL)]

    examples = few_shot.get(domain) or []
    if examples:
        ex = examples[0]
        demo_output = json.dumps(
            {"domain": ex["domain"], "problem": ex["problem"]},
            ensure_ascii=False,
            indent=2,
        )
        parts.append(
            "مثال کامل از دامنه‌ی مشابه (ورودی → خروجی مورد انتظار)\n"
            "===== ورودی نمونه =====\n"
            f"{ex['description'].strip()}\n"
            "===== خروجی نمونه =====\n"
            f"{demo_output}\n"
            "===== پایان نمونه ====="
        )

    parts.append(
        f"دامنه‌ی هدف: {domain}\n\n"
        "===== توصیف سناریوی مورد نظر =====\n"
        f"{description.strip()}\n"
        "===== پایان توصیف =====\n\n"
        "حالا فقط شیء JSON با کلیدهای \"domain\" و \"problem\" را برگردان."
    )
    return "\n\n".join(parts)


def _write_pair(domain_text: str, problem_text: str, tag: str) -> Tuple[str, str]:
    """نوشتن فایل‌های موقت PDDL و بازگرداندن مسیرها."""
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", tag)
    domain_path = os.path.join(CFG.RAW_DIR, f"{safe}_domain.pddl")
    problem_path = os.path.join(CFG.RAW_DIR, f"{safe}_problem.pddl")
    with open(domain_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(domain_text)
    with open(problem_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(problem_text)
    return domain_path, problem_path


def _syntax_check(domain_text: str, problem_text: str, tag: str) -> Tuple[bool, str]:
    """
    اعتبارسنجی نحوی دو لایه:
      - بازرسی ساختاری پایتون (همیشه)
      - PyVAL (اگر در دسترس باشد)
    خروجی True یعنی «به‌قدر کافی سالم است» تا برنامه‌ریز امتحان شود.
    """
    ok, msg = structural_precheck(domain_text, problem_text)
    if not ok:
        return False, f"[ساختاری] {msg}"

    domain_path, problem_path = _write_pair(domain_text, problem_text, tag)
    status, message = validate_syntax(domain_path, problem_path)

    if status is True:
        return True, ""
    if status is False:
        return False, message
    # status is None → ابزار در دسترس نیست؛ به برنامه‌ریز تکیه می‌کنیم
    return True, ""


def _parse_plan_cost(log: str) -> Optional[int]:
    """
    استخراج هزینه/طول پلن از لاگ اعتبارسنج.

    - اگر Fast Downward حل کرده باشد: «Plan cost: N»
    - اگر برنامه‌ریز پشتیبان (STRIPS) حل کرده باشد: تعداد گام‌های زنجیره
    """
    m = re.search(r"Plan cost:\s*(\d+)", log)
    if m:
        return int(m.group(1))
    m2 = re.search(r"پلن یافت شد\s*→\s*(.+)", log)
    if m2:
        steps = [s.strip() for s in m2.group(1).split("→") if s.strip()]
        return len(steps) if steps else None
    return None


def _validated_by(log: str) -> str:
    """کدام ابزار حکم نهایی را داده است؟ (برای گزارش و تفکیک آماری)"""
    low = log.lower()
    if "solution found" in low:
        return "fast-downward"
    if "strips" in low:
        return "strips-fallback"
    return "unknown"


def _build_parse_retry_prompt(description: str, bad_output: str) -> str:
    """
    پرامپت اصلاح برای وقتی که خروجی مدل قابل تجزیه نبود.

    مشکل رایج: مدل هر دو تعریف را در یک رشته می‌گذارد، یا JSON را با
    کلیدهای دیگر می‌دهد، یا متن توضیحی اضافه می‌کند.
    """
    sample = (bad_output or "")[:800]
    return (
        load_text(CFG.PROMPT_PDDL)
        + "\n\n=== هشدار ===\n"
        "پاسخ قبلی تو قابل تجزیه نبود. خروجی باید **دقیقاً** یک شیء JSON باشد "
        "با دو کلید رشته‌ای جداگانه: \"domain\" و \"problem\".\n"
        "هر کلید باید فقط یک تعریف کامل PDDL داشته باشد — نه هر دو در یک رشته، "
        "و نه متن توضیحی بیرون از JSON.\n\n"
        "=== نمونه‌ای از خروجی نامعتبر قبلی (این کار را تکرار نکن) ===\n"
        f"{sample}\n"
        "=== پایان نمونه ===\n\n"
        "=== توصیف سناریو ===\n"
        f"{description.strip()}\n"
        "=== پایان توصیف ===\n\n"
        'اکنون فقط JSON برگردان: {"domain": "<PDDL دامنه>", "problem": "<PDDL مسئله>"}'
    )


def generate_pddl_with_validation(
    description: str,
    domain: str,
    index: int = 0,
    teacher: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], Dict[str, Any]]:
    """
    تولید جفت PDDL از یک توصیف طبیعی، با حلقه‌ی تولید-اعتبارسنجی-اصلاح.

    خروجی: (record, error, meta)
        record = {"domain":..., "problem":..., "plan_cost":..., "plan_log":...}
        error  = None در صورت موفقیت، در غیر این صورت پیام دقیق
        meta   = فراداده‌ی تشخیصی (تعداد تلاش، مدل‌ها، پیام آخرین خطا)
    """
    chosen_teacher = teacher or teacher_for_index(index)
    meta: Dict[str, Any] = {
        "syntax_attempts": 0,
        "semantic_attempts": 0,
        "models": [],
        "last_error": "",
        "teacher": chosen_teacher,
    }

    # ---------- تولید اولیه + تلاش مجدد برای خروجی غیرقابل‌تجزیه ----------
    prompt = build_pddl_prompt(description, domain)
    text, call_meta = call_llm(
        prompt,
        temperature=CFG.TEMPERATURE_PDDL,
        max_tokens=CFG.MAX_TOKENS_PDDL,
        tag=f"pddl:{domain}",
        model=chosen_teacher,
    )
    if call_meta.get("model"):
        meta["models"].append(call_meta["model"])

    pair: Optional[Tuple[str, str]] = None
    for parse_attempt in range(1, CFG.MAX_RETRIES_PARSE + 1):
        meta["parse_attempts"] = parse_attempt

        if not text:
            meta["last_error"] = "مدل هیچ پاسخی نداد."
            break

        pair = extract_pddl_pair(text)
        if pair:
            break

        # خروجی قابل تجزیه نبود → نمونه را برای ریشه‌یابی نگه دار و
        # با یک دستور اصلاحی صریح دوباره درخواست کن.
        meta["raw_sample"] = text[:600]
        _log(f"  ⚠ خروجی غیرقابل‌تجزیه (تلاش {parse_attempt}) — درخواست مجدد")
        if parse_attempt >= CFG.MAX_RETRIES_PARSE:
            break

        text, call_meta = call_llm(
            _build_parse_retry_prompt(description, text),
            temperature=CFG.TEMPERATURE_PDDL,
            max_tokens=CFG.MAX_TOKENS_PDDL,
            tag=f"pddl-reparse:{domain}#{parse_attempt}",
            model=chosen_teacher,
        )
        if call_meta.get("model"):
            meta["models"].append(call_meta["model"])

    if not text:
        meta.setdefault("last_error", "مدل هیچ پاسخی نداد.")
        return None, "phase1: no LLM output", meta

    if not pair:
        meta["last_error"] = "خروجی مدل نه JSON معتبر بود و نه بلوک PDDL (پس از چند تلاش)."
        return None, "phase1: output is neither JSON nor PDDL", meta

    domain_text, problem_text = clean_pair(*pair)

    # ---------- حلقه‌ی نحوی ----------
    syntax_ok = False
    last_syntax_error = ""
    for attempt in range(1, CFG.MAX_RETRIES_SYNTAX + 1):
        meta["syntax_attempts"] = attempt
        ok, err = _syntax_check(domain_text, problem_text, f"{domain}_syn{attempt}")
        if ok:
            syntax_ok = True
            break

        last_syntax_error = err
        meta["last_error"] = err
        _log(f"  ⚠ خطای نحوی (تلاش {attempt}): {err[:120]}")

        repair_prompt = _build_repair_prompt(domain_text, problem_text, err, stage="syntax")
        text, call_meta = call_llm(
            repair_prompt,
            temperature=CFG.TEMPERATURE_PDDL,
            max_tokens=CFG.MAX_TOKENS_PDDL,
            tag=f"pddl-repair-syn:{domain}#{attempt}",
            model=chosen_teacher,
        )
        if call_meta.get("model"):
            meta["models"].append(call_meta["model"])
        if not text:
            continue
        repaired = extract_pddl_pair(text)
        if not repaired:
            continue
        domain_text, problem_text = clean_pair(*repaired)

    if not syntax_ok:
        return None, f"syntax failed | {last_syntax_error[:400]}", meta

    # ---------- حلقه‌ی معنایی ----------
    if not fast_downward_available() and not strips_available():
        meta["last_error"] = (
            "هیچ برنامه‌ریزی در دسترس نیست؛ اعتبارسنجی معنایی انجام نشد."
        )
        return (
            {
                "domain": domain_text,
                "problem": problem_text,
                "solution_found": None,
                "plan_cost": None,
                "plan_log": "",
            },
            None,
            meta,
        )

    last_log = ""
    domain_path, problem_path = _write_pair(
        domain_text, problem_text, f"{domain}_sem"
    )

    for attempt in range(1, CFG.MAX_RETRIES_SEMANTIC + 1):
        meta["semantic_attempts"] = attempt
        solvable, log = check_solvability(domain_path, problem_path)

        if solvable is True:
            return (
                {
                    "domain": domain_text,
                    "problem": problem_text,
                    "solution_found": True,
                    "plan_cost": _parse_plan_cost(log),
                    "validated_by": _validated_by(log),
                    "plan_log": log[:3000],
                },
                None,
                meta,
            )

        # «نامشخص» یعنی نقص محیط، نه نقص داده. اصلاح بی‌فایده است و
        # نباید نمونه را حل‌ناپذیر علامت زد.
        if solvable is None:
            meta["warning"] = "اعتبارسنجی معنایی نامشخص ماند: " + log[:300]
            _log("  ⚠ اعتبارسنجی معنایی نامشخص — نمونه پذیرفته شد با هشدار")
            return (
                {
                    "domain": domain_text,
                    "problem": problem_text,
                    "solution_found": None,
                    "plan_cost": None,
                    "plan_log": log[:1500],
                },
                None,
                meta,
            )

        last_log = log
        meta["last_error"] = log[:400]
        _log(f"  ⚠ حل نشد (تلاش {attempt}): {log.strip().splitlines()[-1][:120] if log.strip() else '?'}")

        repair_prompt = _build_repair_prompt(
            domain_text, problem_text, log[-1500:], stage="semantic"
        )
        text, call_meta = call_llm(
            repair_prompt,
            temperature=CFG.TEMPERATURE_PDDL,
            max_tokens=CFG.MAX_TOKENS_PDDL,
            tag=f"pddl-repair-sem:{domain}#{attempt}",
            model=chosen_teacher,
        )
        if call_meta.get("model"):
            meta["models"].append(call_meta["model"])
        if not text:
            continue
        repaired = extract_pddl_pair(text)
        if not repaired:
            continue
        domain_text, problem_text = clean_pair(*repaired)
        # پس از هر اصلاح، دوباره اعتبارسنجی نحوی لازم است
        ok, err = _syntax_check(domain_text, problem_text, f"{domain}_resyn{attempt}")
        if not ok:
            meta["last_error"] = f"[پس از اصلاح معنایی] {err[:300]}"
            continue
        domain_path, problem_path = _write_pair(
            domain_text, problem_text, f"{domain}_sem{attempt}"
        )

    return None, f"semantic failed | {last_log[-400:]}", meta


def _build_repair_prompt(
    domain_text: str, problem_text: str, error: str, stage: str
) -> str:
    """ساخت پرامپت اصلاح با بازخورد واقعی اعتبارسنج."""
    if stage == "syntax":
        header = (
            "خروجی PDDL تو از نظر نحوی نامعتبر بود. پیام واقعی اعتبارسنج چنین است:\n"
            f"{error}\n\n"
            "خطاهای رایجی که باید اصلاح شوند: توازن پرانتز، کلیدواژه‌های جمع "
            "(:preconditions / :effects)، تکرار (:domain)، (:requirements) خالی، "
            "کلیدواژه‌های بزرگ‌نویسی، و متن غیر-ASCII."
        )
    else:
        header = (
            "این مسئله توسط برنامه‌ریز Fast Downward حل نشد. خروجی برنامه‌ریز:\n"
            f"{error}\n\n"
            "احتمال‌های اصلی: هدف با زنجیره‌ی اقدامات قابل دستیابی نیست، "
            "یا پیش‌شرطی ارضا نمی‌شود، یا محموله/شیئی اعلان نشده است. "
            "مسئله را ساده‌تر و قابل‌حل‌تر کن، اما هدف نهایی را تغییر نده."
        )

    return (
        load_text(CFG.PROMPT_PDDL)
        + "\n\n=== بازخورد اعتبارسنج ===\n"
        + header
        + "\n\n=== دامنه‌ی فعلی ===\n"
        + domain_text.strip()
        + "\n\n=== مسئله‌ی فعلی ===\n"
        + problem_text.strip()
        + "\n\n=== پایان ===\n"
        + "اکنون نسخه‌ی اصلاح‌شده را فقط به‌صورت JSON با کلیدهای \"domain\" و \"problem\" برگردان."
    )


# ==================================================================
#  گزارش وضعیت ابزارها
# ==================================================================
def pipeline_status() -> Dict[str, Any]:
    """وضعیت ابزارهای بیرونی و مدل، برای چاپ در ابتدای اجرا."""
    env = describe_environment()
    multi = bool(CFG.TEACHERS)
    return {
        "model": CFG.MODEL_TEACHER if not multi else "چند-teacher (stratified)",
        "teachers": CFG.TEACHERS,
        "multi_teacher": multi,
        "router_fallback": (CFG.ENABLE_ROUTER_FALLBACK, CFG.ROUTER_FALLBACK_MODEL),
        "scene_variants": len(CFG.SCENE_VARIANTS),
        "base_url": CFG.BASE_URL,
        "fast_downward": fast_downward_available(),
        "fast_downward_cmd": env["fast_downward_cmd"],
        "strips_fallback": strips_available(),
        "pyval": syntax_available(),
        "few_shot_loaded": os.path.isfile(CFG.FEW_SHOT_JSON),
        "prompts_ready": all(
            os.path.isfile(p) for p in (CFG.PROMPT_DESCRIPTION, CFG.PROMPT_PDDL)
        ),
    }
