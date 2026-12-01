# خط لوله تولید داده — نسخه ۲ (v2)

بازنویسی خط لوله‌ی تولید داده بر پایه‌ی تحلیل پایلوت ۱.
هدف: برطرف‌کردن پنج علت ریشه‌ای که نرخ موفقیت را به **۱۱.۹٪** رسانده بود.

---

## ۱. ساختار پروژه

```
data_generation/
├── config.py                  # تنظیمات مرکزی (مدل، پارامترها، مسیرها)
├── setup_prompts.py           # ساخت prompts/ (دو پرامپت + ۵ مثال طلایی)
├── generate.py                # هسته: دو مرحله‌ی تولید + حلقه‌ی اصلاح
├── pilot.py                   # اجرای پایلوت/تولید — ذخیره‌ی افزودنی در JSON
├── verify_few_shot.py         # اعتبارسنجی مثال‌های طلایی (ساختاری/نحوی/حل‌پذیری)
├── diagnose.py                # عیب‌یابی محیط (Fast Downward، کتابخانه‌ها، مسیرها)
├── probe_models.py            # آزمون مدل‌های رایگان: کدام واقعاً پاسخ می‌دهد؟
├── requirements.txt
├── validators/
│   ├── __init__.py
│   ├── sanitizer.py           # پاک‌سازی + استخراج جفت PDDL از خروجی آزاد
│   ├── syntactic.py           # اعتبارسنجی نحوی (بازرسی ساختاری + PyVAL)
│   ├── semantic.py            # حل‌پذیری: Fast Downward + پشتیبان
│   └── strips_checker.py      # برنامه‌ریز پشتیبان خالص پایتون
├── prompts/                   # توسط setup_prompts.py ساخته می‌شود
│   ├── system_prompt_description.txt
│   ├── system_prompt_pddl.txt
│   └── few_shot_examples.json
└── output/
    ├── raw/                   # فایل‌های موقت PDDL
    ├── logs/pipeline.log
    └── pilot_results.json     # نتایج
```

---

## ۲. نصب

```bash
pip install -r requirements.txt
```

> ⚠️ **در Google Colab، این دستور را در ابتدای هر سشن جدید اجرا کنید.** محیط Colab
> موقتی است و بسته‌های pip با ریستارت سشن پاک می‌شوند. اگر `No module named
> fast_downward` گرفتید، یعنی همین اتفاق افتاده — نه مشکل کد.

Fast Downward از pip نصب می‌شود (wheel آماده دارد) و دیگر نیازی به کامپایل از سورس نیست.
اگر روی سامانه‌ی دیگری نصب کرده‌اید، مسیر را در `config.py` یا متغیر محیطی بدهید:

```bash
export FAST_DOWNWARD_PATH=/path/to/fast-downward.py
```

اگر Fast Downward در دسترس نباشد، اعتبارسنجی معنایی **به‌صورت خودکار** با برنامه‌ریز
پشتیبان (جست‌وجوی سطح‌اول خالص پایتون) انجام می‌شود و `validated_by` در رکورد
مشخص می‌کند کدام ابزار حکم داده است.

---

## ۳. کلید API

```bash
export OPENROUTER_API_KEY=sk-or-...
```

در Colab از **Secrets** استفاده کنید (آیکون کلید در نوار کناری) با نام `OPENROUTER_API_KEY`،
یا در یک سلول:

```python
import os
os.environ["OPENROUTER_API_KEY"] = "sk-or-..."
```

> **توصیه‌ی مهم برای گزارش:** به‌جای `openrouter/free` یک مدل مشخص بگذارید تا بدانید داده‌ها را
> کدام مدل ساخته است:
> ```python
> os.environ["MODEL_TEACHER"] = "meta-llama/llama-3.3-70b-instruct:free"
> ```
> نام مدل واقعیِ هر تماس در لاگ `output/logs/pipeline.log` و در بخش «مدل‌های واقعی
> استفاده‌شده» در گزارش پایانی `pilot.py` ثبت می‌شود.

---

## ۴. اجرا در Google Colab

```python
# سلول ۱ — آپلود/کلون پروژه
!ls data_generation   # پس از آپلود پوشه

# سلول ۲ — نصب
%cd data_generation
!pip install -q -r requirements.txt

# سلول ۳ — کلید
import os
from google.colab import userdata
os.environ["OPENROUTER_API_KEY"] = userdata.get("OPENROUTER_API_KEY")

# سلول ۴ — داربست پرامپت‌ها
!python setup_prompts.py

# سلول ۵ — اعتبارسنجی مثال‌های طلایی (این گام را رد نکنید)
!python verify_few_shot.py

# سلول ۶ — پایلوت کوچک: ۲ سناریو از هر دامنه = ۱۰ رکورد
!python pilot.py --n 2
```

اگر `ModuleNotFoundError: validators` گرفتید، یعنی پوشه‌ی `validators/__init__.py` در آپلود
جا افتاده است یا از پوشه‌ی اشتباه اجرا می‌کنید (`%cd data_generation` را چک کنید).

---

## ۵. منطق خط لوله

```
توصیف طبیعی  ──►  گارد ورودی  ──►  تولید PDDL  ──►  استخراج+پاک‌سازی
                                                          │
                        ┌─────────────────────────────────┘
                        ▼
              اعتبارسنجی نحوی (۳ تلاش) ── خطا؟ ──► اصلاح با بازخورد واقعی
                        │
                        ▼
              حل‌پذیری با Fast Downward (۴ تلاش) ── خطا؟ ──► اصلاح با لاگ برنامه‌ریز
                        │
                        ▼
                    رکورد موفق
```

**سه تفاوت اصلی با نسخه ۱**

| موضوع | نسخه ۱ | نسخه ۲ |
|---|---|---|
| پرامپت مرحله ۱ | همان پرامپت PDDL (نتیجه: ۱۰۰٪ «توصیف‌ها» PDDL بودند) | پرامپت مستقل با ممنوعیت صریح کد |
| گارد ورودی | نداشت | `is_valid_description()` |
| Few-shot | خالی | ۵ مثال طلایی حل‌پذیر |
| پاک‌سازی | نداشت | `sanitize_pddl()` + استخراج از خروجی آزاد |
| `max_tokens` | نداشت (یک خروجی ۲۲۳٬۹۳۷ کاراکتری!) | ۹۰۰ / ۲۶۰۰ |
| خطای ذخیره‌شده | پیام عمومی | پیام واقعی اعتبارسنج (۴۰۰ کاراکتر) |

---

## ۶. خروجی

`output/pilot_results.json` یک **آرایه‌ی تخت** است که رکوردهای اجراهای قبلی در آن حفظ
می‌شوند (مگر با `--fresh`). هر رکورد:

```json
{
  "domain": "fire_support",
  "scenario_index": 1,
  "run_timestamp": "2026-11-29T11:40:00",
  "description": "[زمینه مأموریت] ...",
  "pddl": {
    "domain": "(define (domain fire_support) ...",
    "problem": "(define (problem fire-support-01) ...",
    "solution_found": true,
    "plan_cost": 5,
    "plan_log": "INFO ... Solution found!"
  },
  "status": "success",
  "error": null,
  "meta": {
    "description": {"attempts": 1, "models": ["meta-llama/llama-3.3-70b-instruct:free"]},
    "pddl": {"syntax_attempts": 1, "semantic_attempts": 1, "last_error": ""}
  },
  "elapsed_sec": 22.4
}
```

`status` یکی از `success` / `failed` / `crashed` است. در `failed`، فیلد `error` پیام واقعی
اعتبارسنج را نگه می‌دارد — دقیقاً همان چیزی که در پایلوت ۱ نداشتیم.

---

## ۷. دستورها

| دستور | کار |
|---|---|
| `python setup_prompts.py` | ساخت/بازسازی `prompts/` و بازرسی مثال‌ها |
| `python verify_few_shot.py` | اعتبارسنجی سه‌لایه‌ی مثال‌های طلایی |
| `python verify_few_shot.py --verbose` | همان + لاگ کامل برنامه‌ریز |
| `python diagnose.py` | عیب‌یابی محیط (توصیه‌شده پیش از اولین اجرا) |
| `python probe_models.py` | فهرست مدل‌های رایگان + آزمون پاسخ‌دهی هر مدل |
| `python probe_models.py --json` | فقط فهرست مدل‌های رایگان |
| `python probe_models.py --test <model>` | آزمون یک مدل مشخص |
| `python pilot.py --n 2` | پایلوت کوچک (۱۰ رکورد) |
| `python pilot.py --n 3 --domains fire_support,logistics` | فقط دو دامنه |
| `python pilot.py --n 2 --fresh` | پاک‌کردن نتایج قبلی |
| `python pilot.py --n 100` | تولید کامل ۵۰۰ سناریو |
| `python pilot.py --n 1 --out /content/test.json` | فایل خروجی دلخواه |

---

## ۸. عیب‌یابی

| نشانه | علت | راه‌حل |
|---|---|---|
| `OPENROUTER_API_KEY تنظیم نشده` | کلید در محیط نیست | سلول ۳ را اجرا کنید |
| `429` تکراری | سهمیه‌ی ۵۰ درخواست/روز | یک‌بار ۱۰ دلار شارژ → ۱۰۰۰ درخواست/روز؛ یا `--n` را کم کنید و چند روز ادامه دهید |
| **همه‌ی مثال‌ها «حل‌ناپذیر»** | فراخوانی Fast Downward شکست خورده و نتیجه به‌اشتباه «حل‌ناپذیر» تفسیر شده بود (باگ نسخه ۲.۰) | در ۲.۱ رفع شد: نتیجه‌ی نامشخص جدا می‌شود و برنامه‌ریز پشتیبان فعال است. برای ریشه‌یابی: `python diagnose.py` |
| `Fast Downward در دسترس نیست` | نصب pip ناموفق | `pip install fast-downward` یا `FAST_DOWNWARD_PATH` را ست کنید؛ تا آن زمان برنامه‌ریز پشتیبان کار می‌کند |
| `PyVAL در دسترس نیست` | اختیاری | مشکلی نیست؛ بازرسی ساختاری جایگزین می‌شود |
| `ModuleNotFoundError: validators` | اجرا از پوشه‌ی اشتباه | `%cd data_generation` |
| `description_invalid | پاسخ شامل کد` | مدل قوی‌تر انتخاب کنید | `MODEL_TEACHER` را به یک مدل مشخص تغییر دهید |
| **مدل هیچ پاسخی برنمی‌گرداند** | مدل رایگان انتخابی `openrouter/free` خالی/ناقص است، یا بودجه‌ی توکن صرف reasoning شده | `python probe_models.py` را اجرا کنید و یک مدل `ok` را pin کنید |

### چگونه بفهمیم از کدام مدل استفاده می‌شود؟ (نسخه ۲.۲)

سه راه، به‌ترتیب سودمندی:

**۱) لاگ زنده در هر تماس.** در `generate.py` اکنون نام مدل واقعی در **هر تلاش**
چاپ می‌شود، حتی وقتی پاسخ خالی است:

```
[10:12:03]   ← model=meta-llama/llama-3.3-70b-instruct:free | finish=stop | content=1840 chars | reasoning=0 chars | tokens_out=612 | max_tokens=2200 [desc:fire_support#1]
[10:12:09]   ← model=nvidia/nemotron-3-ultra:free | finish=length | content=0 chars | reasoning=4096 chars | tokens_out=2200 | max_tokens=2200 [desc:fire_support#2]
[10:12:09]   ⚠ بودجه‌ی توکن تمام شد؛ افزایش به 4400 و تلاش مجدد
```

این خط به‌طور همزمان چهار چیز را نشان می‌دهد: **کدام مدل**، **چرا خالی است**
(`finish`)، **مصرف توکن**، و **بودجه**.

**۲) خلاصه‌ی پایانی `pilot.py`.** در پایان اجرا، هر مدل با نرخ موفقیتش فهرست می‌شود:

```
مدل‌های واقعی استفاده‌شده (برای گزارش):
  meta-llama/llama-3.3-70b-instruct:free        ok=18/20   {'length': 2}
  nvidia/nemotron-3-ultra:free                  ok=3/9     {'length': 6}

علت‌های پاسخ خالی/ناموفق مدل:
  [6x] finish=length (بودجه توکن تمام شد)
  [2x] پاسخ خالی (finish=None)
```

**۳) `python probe_models.py`** — فهرست مدل‌های رایگان و آزمون واقعی هرکدام با
یک پرامپت کوتاه، و در پایان یک مدل پیشنهادی که در `MODEL_TEACHER` بگذارید.

> ⚠️ **چرا پاسخ خالی می‌گیرید؟** بسیاری از مدل‌های رایگان، مدل‌های **استدلالی**
> هستند (DeepSeek-R1، GPT-OSS، Nemotron): بودجه‌ی `max_tokens` را صرف
> «فکر کردن» می‌کنند و `content` خالی با `finish_reason="length"` برمی‌گردانند.
> در ۲.۲ بودجه به‌صورت خودکار تا `MAX_TOKENS_CEILING` دو برابر می‌شود، اما
> راه پایدار، انتخاب یک مدل غیر-استدلالی درشت‌تر است.

### دربارهٔ سه‌حالته بودنِ اعتبارسنجی معنایی (۲.۱)

`check_solvability` سه حالت دارد و این تفکیک حیاتی است:

| خروجی | معنی | رفتار خط لوله |
|---|---|---|
| `True` | پلن پیدا شد | رکورد `success` |
| `False` | قطعاً حل‌ناپذیر (فقط با جست‌وجوی **کامل** یعنی `astar` اثبات می‌شود) | اصلاح با بازخورد برنامه‌ریز |
| `None` | **نامشخص** (ابزار نبود/اجرا نشد/سقف زمان) | رکورد با `solution_found = null` و `meta.warning` |

> نکته‌ی فنی: `lama-first` و `greedy` جست‌وجوهای **ناقص** هستند؛ «راه‌حل پیدا نکرد» در آن‌ها
> اثبات حل‌ناپذیری نیست. نسخه ۲.۰ این تفکیک را نداشت و همان‌جا بود که همه‌ی نمونه‌ها رد شدند.

---

## ۹. انتظار عملکرد

| پیکربندی | نرخ موفقیت تخمینی |
|---|---|
| نسخه ۱ (پایلوت واقعی) | ۱۱.۹٪ |
| نسخه ۲ با `openrouter/free` | ۵۰–۶۵٪ |
| نسخه ۲ + مدل مشخص قوی‌تر + Few-shot | ۷۵–۸۵٪ |

برای رسیدن به هدف ۸۵٪ در گزارش، اگر نرخ پایین‌تر بود: تعداد مثال‌های Few-shot را به ۲
در هر دامنه برسانید و `MODEL_TEACHER` را ثابت کنید.
