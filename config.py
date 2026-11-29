# -*- coding: utf-8 -*-
"""
config.py  —  تنظیمات مرکزی خط لوله تولید داده (نسخه ۲)
=========================================================
همه‌ی پارامترهای قابل تنظیم در یک جا جمع شده‌اند تا سایر ماژول‌ها
به آن‌ها ارجاع دهند. برای تغییر رفتار خط لوله فقط همین فایل را ویرایش کنید.
"""
import os

# ------------------------------------------------------------------
# ۱) اتصال به سرویس مدل زبانی (OpenRouter - سازگار با OpenAI SDK)
# ------------------------------------------------------------------
API_KEY_ENV = "OPENROUTER_API_KEY"
BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# مدل «معلم».
#   - "openrouter/free"  → انتخاب خودکار یک مدل رایگان (بدون تضمین ثبات)
#   - یک نام مشخص مثل "meta-llama/llama-3.3-70b-instruct:free" → پایدارتر و
#     قابل‌استناد در گزارش، چون می‌دانید کدام مدل داده را ساخته است.
MODEL_TEACHER = os.getenv("MODEL_TEACHER", "openrouter/free")

# اگر True باشد، نام مدل واقعیِ پاسخ‌دهنده در فایل لاگ ثبت می‌شود.
LOG_ACTUAL_MODEL = True

# ------------------------------------------------------------------
# ۲) پارامترهای تولید متن
# ------------------------------------------------------------------
TEMPERATURE_DESCRIPTION = 0.85   # تنوع بالا برای توصیف طبیعی
TEMPERATURE_PDDL = 0.20          # دقت بالا برای تولید کد PDDL

# سقف توکن خروجی — بدون این مقدار، مدل ممکن است دچار «دژنره شدن»
# و تولید خروجی‌های چند صد کیلوبایتی شود (در پایلوت ۱ مشاهده شد).
# نسخه ۲.۲: مقادیر بالاتر، چون مدل‌های استدلالی بودجه را صرف «فکر کردن»
# می‌کنند و با سقف کم، content خالی برمی‌گردانند.
MAX_TOKENS_DESCRIPTION = 2200
MAX_TOKENS_PDDL = 4000

# سقف مطلق برای افزایش خودکار بودجه در صورت finish_reason == "length"
MAX_TOKENS_CEILING = 8000

# ------------------------------------------------------------------
# ۳) بودجه‌ی تلاش (Retry Budget)
# ------------------------------------------------------------------
MAX_RETRIES_LLM = 4          # تلاش مجدد برای خطای شبکه/نرخ/پاسخ خالی
MAX_ATTEMPTS_DESCRIPTION = 3 # تلاش برای گرفتن یک توصیف معتبر
MAX_RETRIES_SYNTAX = 3       # تلاش برای اصلاح خطای نحوی PDDL
MAX_RETRIES_SEMANTIC = 4     # تلاش برای اصلاح خطای حل‌ناپذیری

# مکث بین درخواست‌ها (ثانیه) برای رعایت محدودیت RPM سرویس‌های رایگان
SLEEP_BETWEEN_CALLS = 4.0
# حداکثر مکث در backoff نمایی هنگام خطای 429
MAX_BACKOFF_SECONDS = 65

REQUEST_TIMEOUT = 120        # ثانیه، برای هر درخواست HTTP

# ------------------------------------------------------------------
# ۴) مسیرها
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPTS_DIR = os.path.join(BASE_DIR, "prompts")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RAW_DIR = os.path.join(OUTPUT_DIR, "raw")        # فایل‌های موقت PDDL
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")       # لاگ تماس‌های مدل
RESULTS_FILE = os.path.join(OUTPUT_DIR, "pilot_results.json")

PROMPT_DESCRIPTION = os.path.join(PROMPTS_DIR, "system_prompt_description.txt")
PROMPT_PDDL = os.path.join(PROMPTS_DIR, "system_prompt_pddl.txt")
FEW_SHOT_JSON = os.path.join(PROMPTS_DIR, "few_shot_examples.json")

# ------------------------------------------------------------------
# ۵) Fast Downward
# ------------------------------------------------------------------
# سه حالت پشتیبانی می‌شود:
#   (الف) نصب pip:  FAST_DOWNWARD_PATH = ""  → از «python -m fast_downward» استفاده می‌شود
#   (ب) اسکریپت:    FAST_DOWNWARD_PATH = "/path/to/fast-downward.py"
#   (ج) روی PATH:   FAST_DOWNWARD_PATH = "fast-downward.py"
FAST_DOWNWARD_PATH = os.getenv("FAST_DOWNWARD_PATH", "").strip()

PLANNER_TIMEOUT = 75         # ثانیه، برای هر اجرای برنامه‌ریز
VALIDATOR_TIMEOUT = 45       # ثانیه، برای هر اجرای اعتبارسنج نحوی

# ------------------------------------------------------------------
# ۶) دامنه‌های عملیاتی
# ------------------------------------------------------------------
DOMAINS = [
    "fire_support",
    "ground_maneuver",
    "information_operations",
    "logistics",
    "special_operations",
]

# ------------------------------------------------------------------
# ۷) آماده‌سازی پوشه‌ها
# ------------------------------------------------------------------
def ensure_dirs():
    """ساخت تمام پوشه‌های مورد نیاز در صورت عدم وجود."""
    for d in (PROMPTS_DIR, OUTPUT_DIR, RAW_DIR, LOG_DIR):
        os.makedirs(d, exist_ok=True)
