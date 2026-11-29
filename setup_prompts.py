# -*- coding: utf-8 -*-
"""
setup_prompts.py  —  ساخت داربست پرامپت‌ها (نسخه ۲)
====================================================
این اسکریپت، پوشه‌ی prompts/ و محتوای آن را می‌سازد:

    prompts/system_prompt_description.txt   ← پرامپت مرحله ۱ (توصیف طبیعی)
    prompts/system_prompt_pddl.txt          ← پرامپت مرحله ۲ (تولید PDDL)
    prompts/few_shot_examples.json          ← ۵ مثال طلایی (یکی per دامنه)

اجرا:  python setup_prompts.py
"""
from __future__ import annotations

import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPTS_DIR = os.path.join(BASE_DIR, "prompts")


# ==================================================================
#  پرامپت مرحله ۱ — تولید توصیف طبیعی سناریو
# ==================================================================
PROMPT_DESCRIPTION = """نقش
تو یک افسر ستاد عملیات با تجربه هستی. وظیفه‌ی تو نوشتن «توصیف طبیعی یک سناریوی عملیاتی» است، نه کدنویسی.

قواعد قطعی (تخطی از هر یک، پاسخ را نامعتبر می‌کند)
۱. هرگز کد PDDL ننویس. واژه‌هایی مانند define، domain، problem، action، precondition، effect و هر چیزی که شبیه کد است ممنوع است.
۲. هرگز JSON ننویس. هیچ آکولاد یا بک‌تیک در خروجی نیاور.
۳. خروجی تو فقط متن روان است.

ساختار الزامی
دقیقاً شش بخش، با همین سرتیترها و به همین ترتیب:
[زمینه مأموریت]
[وضعیت خودی]
[وضعیت دشمن]
[محیط]
[محدودیت‌ها]
[هدف عملیاتی]

واژه‌نامه‌ی الزامی دامنه
- fire_support: پشتیبانی آتش نظامی با توپخانه یا خمپاره برای از کار انداختن هدف دشمن. این دامنه به‌هیچ‌وجه آتش‌نشانی یا اطفای حریق نیست.
- ground_maneuver: مانور زمینی یگان‌های رزمی برای گشودن مسیر و تأمین یک نقطه‌ی کلیدی.
- information_operations: عملیات اطلاعاتی و سایبری برای ایمن‌سازی شبکه‌ی خودی و استخراج اطلاعات.
- logistics: جابه‌جایی تدارکات با خودرو در شبکه‌ی دپوهای تدارکاتی.
- special_operations: عملیات ویژه‌ی تیم کوچک در محوطه یا ساختمان، با اطلاعات ناقص.

الزامات محتوایی
- هر بخش یک تا چهار جمله.
- موجودیت‌ها را با نام مشخص و قابل‌ارجاع ذکر کن (مثلاً «یک آتش‌بار خمپاره»، «دو سنگر مسلسل»، «پل اصلی»).
- محدودیت زمانی و محدودیت منابع را حتماً بیاور.
- اطلاعات ناقص را صریح بیان کن («اطلاعات دقیق از ... در دست نیست»).
- از نام‌های خنثی استفاده کن؛ از نام کشور، قومیت یا مذهب واقعی استفاده نکن.

طول کل: ۱۵۰ تا ۳۵۰ کلمه.
هیچ مقدمه، توضیح، عذرخواهی یا جمع‌بندی بیرون از شش بخش ننویس.
"""


# ==================================================================
#  پرامپت مرحله ۲ — تولید جفت PDDL
# ==================================================================
PROMPT_PDDL = """نقش
تو یک مهندس ارشد برنامه‌ریزی خودکار هستی که PDDL می‌نویسد.

ورودی
یک توصیف طبیعی از سناریوی عملیاتی دریافت می‌کنی. باید آن را به یک جفت فایل PDDL تبدیل کنی: دامنه (domain) و مسئله (problem).

قالب خروجی — الزامی
خروجی تو باید فقط یک شیء JSON باشد، بدون هیچ متن پیش یا پس از آن:
{"domain": "<متن کامل PDDL دامنه>", "problem": "<متن کامل PDDL مسئله>"}

زیرمجموعه‌ی مجاز PDDL — تخطی نکن
- requirements مجاز: فقط :strips و :typing و :negative-preconditions
- از :fluents و :durative-actions و :action-costs و :conditional-effects و :adl و :equality استفاده نکن.
- کلیدواژه‌های مجاز: define, domain, problem, :requirements, :types, :constants, :predicates, :action, :parameters, :precondition, :effect, :objects, :init, :goal

شکل الزامی هر اقدام
  (:action <name>
    :parameters (?x - <type> ...)
    :precondition <cond>
    :effect <eff>)

توجه: :precondition و :effect هر دو مفرد هستند. نوشتن :preconditions یا :effects غلط است.

اسکلت الزامی فایل domain
(define (domain <domain-name>)
  (:requirements :strips :typing :negative-preconditions)
  (:types ...)
  (:predicates ... )
  (:action ...)
)

اسکلت الزامی فایل problem
(define (problem <problem-name>)
  (:domain <domain-name>)
  (:objects ...)
  (:init ...)
  (:goal (and ...))
)

خطاهای ممنوع — این‌ها در آزمون‌های قبلی رخ داده و همه رد شده‌اند
۱. نوشتن (:domain X) بدون wrapper یعنی (define ... ) در ابتدا.
۲. تکرار بلوک (:domain ...) داخل بدنه‌ی دامنه.
۳. نوشتن (:requirements) خالی.
۴. استفاده از :pre یا :post یا :state یا :actions به‌جای کلیدواژه‌های استاندارد.
۵. ناتوازنی پرانتزها — پیش از پاسخ، توازن پرانتزها را ذهنی بشمار.
۶. کلیدواژه‌های بزرگ‌نویسی مانند :ACTION یا :PREDICATES — همه lowercase.
۷. نوشتن متن فارسی، توضیح یا کامنت فارسی داخل PDDL — PDDL فقط انگلیسی و ASCII.
۸. خالی گذاشتن (:objects) در فایل مسئله — همه‌ی اشیا باید اعلان شوند.

الزامات کیفی
- دامنه دست‌کم سه اقدام داشته باشد و هر اقدام پیش‌شرط و اثر ناتهی داشته باشد.
- هر محموله‌ای که در پیش‌شرط یا اثر استفاده می‌شود باید در :predicates اعلان شده باشد.
- هر شیئی که در :init استفاده می‌شود باید در :objects اعلان شده باشد.
- مسئله باید قابل حل باشد: زنجیره‌ای از اقدامات وجود داشته باشد که به هدف برسد.
- نام دامنه در فایل problem باید با نام دامنه در فایل domain یکسان باشد.
- هدف باید دقیقاً همان چیزی باشد که در بخش [هدف عملیاتی] توصیف آمده است.
"""


# ==================================================================
#  ۵ مثال طلایی (Few-shot) — یکی برای هر دامنه
# ==================================================================
FEW_SHOT_EXAMPLES = {
    # --------------------------------------------------------------
    "fire_support": [
        {
            "description": """[زمینه مأموریت]
مأموریت «سپر آهنین» برای از کار انداختن یک سنگر مسلسل دشمن که خط پشتیبانی گردان را تهدید می‌کند.

[وضعیت خودی]
یک آتش‌بار خمپاره‌ی ۸۱ میلی‌متری با مهمات کافی در موضع «آلفا» مستقر است. یک تیم دیده‌بان نیز در همان موضع قرار دارد.

[وضعیت دشمن]
یک سنگر مسلسل دشمن در موضع «براوو» شناسایی شده است. تهدید فعال است، اما تحرک آن گزارش نشده است.

[محیط]
زمین باز با دید مناسب؛ خط دید از موضع آلفا به موضع براوو برقرار است.

[محدودیت‌ها]
مهمات آتش‌بار محدود است و پس از یک درگیری کامل باید در «دپوی چارلی» بازپرسازی شود. پنجره‌ی زمانی مأموریت کوتاه است و اطلاعات دقیق از تعداد نفرات سنگر در دست نیست.

[هدف عملیاتی]
سنگر مسلسل دشمن از کار انداخته شود و آتش‌بار با مهمات کامل به وضعیت آماده بازگردد.""",
            "domain": """(define (domain fire_support)
  (:requirements :strips :typing :negative-preconditions)
  (:types unit target location)
  (:predicates
    (at ?u - unit ?l - location)
    (located ?t - target ?l - location)
    (in-range ?u - unit ?t - target)
    (has-ammo ?u - unit)
    (supply-point ?l - location)
    (designated ?t - target)
    (neutralized ?t - target)
  )
  (:action move
    :parameters (?u - unit ?from - location ?to - location)
    :precondition (at ?u ?from)
    :effect (and (not (at ?u ?from)) (at ?u ?to))
  )
  (:action designate-target
    :parameters (?o - unit ?t - target ?l - location)
    :precondition (and (at ?o ?l) (located ?t ?l))
    :effect (designated ?t)
  )
  (:action fire
    :parameters (?u - unit ?t - target)
    :precondition (and (has-ammo ?u) (designated ?t) (in-range ?u ?t) (not (neutralized ?t)))
    :effect (and (not (has-ammo ?u)) (neutralized ?t))
  )
  (:action resupply
    :parameters (?u - unit ?l - location)
    :precondition (and (at ?u ?l) (supply-point ?l))
    :effect (has-ammo ?u)
  )
)""",
            "problem": """(define (problem fire-support-01)
  (:domain fire_support)
  (:objects
    battery-1 observer-1 - unit
    enemy-nest-1 - target
    pos-alpha pos-bravo depot-charlie - location
  )
  (:init
    (at battery-1 pos-alpha)
    (at observer-1 pos-alpha)
    (located enemy-nest-1 pos-bravo)
    (in-range battery-1 enemy-nest-1)
    (has-ammo battery-1)
    (supply-point depot-charlie)
  )
  (:goal (and (neutralized enemy-nest-1) (has-ammo battery-1)))
)""",
        }
    ],

    # --------------------------------------------------------------
    "ground_maneuver": [
        {
            "description": """[زمینه مأموریت]
مأموریت «پل کلیدی» برای تأمین و ایمن‌سازی یک پل در محور پیشروی گردان.

[وضعیت خودی]
یک گروهان پیاده در نقطه‌ی ورودی «یک» مستقر است و توان حرکت به سمت «دو» و سپس «سه» را دارد.

[وضعیت دشمن]
دشمن مسیر «دو» را مین‌گذاری کرده است؛ اطلاعات دقیق از حجم نیروهای دشمن در «سه» در دست نیست.

[محیط]
شبکه‌ی راه سه‌نقطه‌ای است و پل در نقطه‌ی «سه» قرار دارد؛ مسیر «دو» مسدود است.

[محدودیت‌ها]
گروهان باید پیش از روشن شدن هوا پل را تأمین کند؛ هیچ یگان مهندسی رزمی در دسترس نیست.

[هدف عملیاتی]
پل در نقطه‌ی «سه» پس از بازکردن مسیر و شناسایی، تأمین و ایمن شود.""",
            "domain": """(define (domain ground_maneuver)
  (:requirements :strips :typing :negative-preconditions)
  (:types unit waypoint objective)
  (:predicates
    (at ?u - unit ?w - waypoint)
    (connected ?a - waypoint ?b - waypoint)
    (blocked ?w - waypoint)
    (reconnoitered ?w - waypoint)
    (objective-at ?o - objective ?w - waypoint)
    (secured ?o - objective)
  )
  (:action move
    :parameters (?u - unit ?from - waypoint ?to - waypoint)
    :precondition (and (at ?u ?from) (connected ?from ?to) (not (blocked ?to)))
    :effect (and (not (at ?u ?from)) (at ?u ?to))
  )
  (:action clear-route
    :parameters (?u - unit ?from - waypoint ?to - waypoint)
    :precondition (and (at ?u ?from) (connected ?from ?to) (blocked ?to))
    :effect (not (blocked ?to))
  )
  (:action reconnoiter
    :parameters (?u - unit ?w - waypoint)
    :precondition (at ?u ?w)
    :effect (reconnoitered ?w)
  )
  (:action secure-objective
    :parameters (?u - unit ?o - objective ?w - waypoint)
    :precondition (and (at ?u ?w) (objective-at ?o ?w) (reconnoitered ?w))
    :effect (secured ?o)
  )
)""",
            "problem": """(define (problem ground-maneuver-01)
  (:domain ground_maneuver)
  (:objects
    company-1 - unit
    wp-1 wp-2 wp-3 - waypoint
    bridge-main - objective
  )
  (:init
    (at company-1 wp-1)
    (connected wp-1 wp-2) (connected wp-2 wp-1)
    (connected wp-2 wp-3) (connected wp-3 wp-2)
    (blocked wp-2)
    (objective-at bridge-main wp-3)
  )
  (:goal (secured bridge-main))
)""",
        }
    ],

    # --------------------------------------------------------------
    "information_operations": [
        {
            "description": """[زمینه مأموریت]
مأموریت «سپر سایبری» برای مهار نفوذ به شبکه‌ی فرماندهی و استخراج اطلاعات از گره‌ی عقب.

[وضعیت خودی]
یک تیم سایبری در گره‌ی یک مستقر است و پیوند منطقی به گره‌های دو و سه دارد.

[وضعیت دشمن]
گره‌ی دو به‌طور فعال آلوده است؛ ردپای عامل نفوذ در گره‌ی سه مشاهده شده است.

[محیط]
شبکه‌ی سه‌گرهی با پیوند یک‌به‌یک؛ ترافیک شبکه در ساعات شبانه کمتر است.

[محدودیت‌ها]
ایمن‌سازی هر گره فقط از محل همان گره ممکن است؛ تیم باید در کمتر از دو ساعت داده را استخراج کند و اطلاعات دقیق از عمق نفوذ در گره‌ی سه در دست نیست.

[هدف عملیاتی]
گره‌ی دو ایمن شود و داده‌های موجود در گره‌ی سه استخراج گردد.""",
            "domain": """(define (domain information_operations)
  (:requirements :strips :typing)
  (:types team node info-asset)
  (:predicates
    (at ?t - team ?n - node)
    (link-up ?a - node ?b - node)
    (compromised ?n - node)
    (secured ?n - node)
    (has-access ?t - team ?n - node)
    (asset-at ?a - info-asset ?n - node)
    (data-extracted ?a - info-asset)
  )
  (:action move
    :parameters (?t - team ?from - node ?to - node)
    :precondition (and (at ?t ?from) (link-up ?from ?to))
    :effect (and (not (at ?t ?from)) (at ?t ?to))
  )
  (:action isolate-and-harden
    :parameters (?t - team ?n - node)
    :precondition (and (at ?t ?n) (compromised ?n))
    :effect (and (not (compromised ?n)) (secured ?n))
  )
  (:action grant-access
    :parameters (?t - team ?n - node)
    :precondition (at ?t ?n)
    :effect (has-access ?t ?n)
  )
  (:action extract-data
    :parameters (?t - team ?n - node ?a - info-asset)
    :precondition (and (at ?t ?n) (has-access ?t ?n) (asset-at ?a ?n))
    :effect (data-extracted ?a)
  )
)""",
            "problem": """(define (problem information-operations-01)
  (:domain information_operations)
  (:objects
    cyber-team-1 - team
    node-1 node-2 node-3 - node
    asset-keyring - info-asset
  )
  (:init
    (at cyber-team-1 node-1)
    (link-up node-1 node-2)
    (link-up node-2 node-3)
    (compromised node-2)
    (asset-at asset-keyring node-3)
  )
  (:goal (and (secured node-2) (data-extracted asset-keyring)))
)""",
        }
    ],

    # --------------------------------------------------------------
    "logistics": [
        {
            "description": """[زمینه مأموریت]
مأموریت «مسیر تدارکات» برای انتقال دو محموله‌ی حیاتی به دپوی خط مقدم.

[وضعیت خودی]
یک کامیون تدارکاتی در دپوی عقب آماده است و ظرفیت حمل هر دو محموله را دارد.

[وضعیت دشمن]
تهدید فعالی در محور میانی گزارش نشده است؛ احتمال کمین در محور جلو منتفی نیست.

[محیط]
دو محور راه بین سه دپو؛ مسیر دپوی عقب به میانی و میانی به جلو باز است.

[محدودیت‌ها]
دو محموله شامل یک پالت مهمات و یک مخزن سوخت باید در یک نوبت منتقل شوند؛ محافظت از کاروان محدود است و اطلاعات دقیق از وضعیت جاده‌ی جلو در دست نیست.

[هدف عملیاتی]
هر دو محموله در دپوی خط مقدم تحویل شوند.""",
            "domain": """(define (domain logistics)
  (:requirements :strips :typing)
  (:types vehicle depot supply)
  (:predicates
    (at ?v - vehicle ?d - depot)
    (road ?a - depot ?b - depot)
    (supply-at ?s - supply ?d - depot)
    (loaded ?v - vehicle ?s - supply)
  )
  (:action drive
    :parameters (?v - vehicle ?from - depot ?to - depot)
    :precondition (and (at ?v ?from) (road ?from ?to))
    :effect (and (not (at ?v ?from)) (at ?v ?to))
  )
  (:action load
    :parameters (?v - vehicle ?s - supply ?d - depot)
    :precondition (and (at ?v ?d) (supply-at ?s ?d))
    :effect (and (loaded ?v ?s) (not (supply-at ?s ?d)))
  )
  (:action unload
    :parameters (?v - vehicle ?s - supply ?d - depot)
    :precondition (and (at ?v ?d) (loaded ?v ?s))
    :effect (and (not (loaded ?v ?s)) (supply-at ?s ?d))
  )
)""",
            "problem": """(define (problem logistics-01)
  (:domain logistics)
  (:objects
    truck-1 - vehicle
    depot-rear depot-mid depot-front - depot
    ammo-pallet fuel-bladder - supply
  )
  (:init
    (at truck-1 depot-rear)
    (road depot-rear depot-mid) (road depot-mid depot-rear)
    (road depot-mid depot-front) (road depot-front depot-mid)
    (supply-at ammo-pallet depot-rear)
    (supply-at fuel-bladder depot-rear)
  )
  (:goal (and (supply-at ammo-pallet depot-front) (supply-at fuel-bladder depot-front)))
)""",
        }
    ],

    # --------------------------------------------------------------
    "special_operations": [
        {
            "description": """[زمینه مأموریت]
مأموریت «گره کور» برای دستگیری یک فرمانده‌ی کلیدی دشمن در یک مجتمع سه‌ساختمانی.

[وضعیت خودی]
یک تیم دو نفره‌ی عملیات ویژه در ساختمان آماده‌سازی مستقر است.

[وضعیت دشمن]
هدف در ساختمان انتهایی مستقر است؛ تعداد محافظان نامعلوم و اطلاعات ناقص است.

[محیط]
سه ساختمان پشت‌سرهم با حیاط میانی؛ ورود از ساختمان آماده‌سازی آغاز می‌شود.

[محدودیت‌ها]
عملیات باید بی‌سروصدا و در پنجره‌ی زمانی کوتاه انجام شود؛ پشتیبانی هوایی در دسترس نیست.

[هدف عملیاتی]
هدف پس از پاک‌سازی ساختمان انتهایی دستگیر شود.""",
            "domain": """(define (domain special_operations)
  (:requirements :strips :typing)
  (:types operator building target)
  (:predicates
    (at ?o - operator ?b - building)
    (adjacent ?a - building ?b - building)
    (entry-point-cleared ?b - building)
    (secure ?b - building)
    (target-in ?t - target ?b - building)
    (captured ?t - target)
  )
  (:action move
    :parameters (?o - operator ?from - building ?to - building)
    :precondition (and (at ?o ?from) (adjacent ?from ?to))
    :effect (and (not (at ?o ?from)) (at ?o ?to))
  )
  (:action breach
    :parameters (?o - operator ?b - building)
    :precondition (at ?o ?b)
    :effect (entry-point-cleared ?b)
  )
  (:action clear-room
    :parameters (?o - operator ?b - building)
    :precondition (and (at ?o ?b) (entry-point-cleared ?b))
    :effect (secure ?b)
  )
  (:action capture-target
    :parameters (?o - operator ?t - target ?b - building)
    :precondition (and (at ?o ?b) (secure ?b) (target-in ?t ?b))
    :effect (captured ?t)
  )
)""",
            "problem": """(define (problem special-operations-01)
  (:domain special_operations)
  (:objects
    operator-1 operator-2 - operator
    bldg-staging bldg-courtyard bldg-target - building
    hostile-leader - target
  )
  (:init
    (at operator-1 bldg-staging)
    (at operator-2 bldg-staging)
    (adjacent bldg-staging bldg-courtyard)
    (adjacent bldg-courtyard bldg-target)
    (target-in hostile-leader bldg-target)
  )
  (:goal (captured hostile-leader))
)""",
        }
    ],
}


# ==================================================================
#  نوشتن فایل‌ها
# ==================================================================
def write_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    print(f"  ✓ {os.path.relpath(path, BASE_DIR)}  ({len(content)} کاراکتر)")


def validate_examples() -> bool:
    """بازرسی سریع ساختاری همه‌ی مثال‌های طلایی."""
    print("\n--- بازرسی ساختاری مثال‌های طلایی ---")
    ok_all = True
    sections = ["[زمینه مأموریت]", "[وضعیت خودی]", "[وضعیت دشمن]",
                "[محیط]", "[محدودیت‌ها]", "[هدف عملیاتی]"]

    for domain, items in FEW_SHOT_EXAMPLES.items():
        for i, ex in enumerate(items):
            tag = f"{domain}[{i}]"
            problems = []

            # توصیف
            for sec in sections:
                if sec not in ex["description"]:
                    problems.append(f"توصیف فاقد {sec}")
            if re.search(r"\(define|:action|\{", ex["description"]):
                problems.append("توصیف شامل کد است")

            # دامنه
            dom = ex["domain"]
            if dom.count("(") != dom.count(")"):
                problems.append("پرانتز دامنه نامتوازن")
            if not re.search(r"\(\s*define\s*\(\s*domain\b", dom):
                problems.append("دامنه با (define (domain شروع نمی‌شود")
            if re.search(r":preconditions|:effects|:pre\b|:post\b", dom, re.I):
                problems.append("کلیدواژه‌ی نامعتبر در دامنه")
            n_actions = len(re.findall(r"\(\s*:action\b", dom, re.I))
            if n_actions < 3:
                problems.append(f"دامنه فقط {n_actions} اقدام دارد")
            if re.search(r"[\u0600-\u06FF]", dom):
                problems.append("متن فارسی داخل دامنه")

            # مسئله
            prb = ex["problem"]
            if prb.count("(") != prb.count(")"):
                problems.append("پرانتز مسئله نامتوازن")
            if "(:goal" not in prb:
                problems.append("مسئله فاقد (:goal")
            if "(:objects" not in prb:
                problems.append("مسئله فاقد (:objects")
            dom_name = re.search(r"\(\s*domain\s+([A-Za-z0-9_-]+)", dom, re.I)
            prb_name = re.search(r"\(\s*:domain\s+([A-Za-z0-9_-]+)", prb, re.I)
            if dom_name and prb_name and dom_name.group(1) != prb_name.group(1):
                problems.append(
                    f"نام دامنه ناهمخوان: {dom_name.group(1)} != {prb_name.group(1)}")

            if problems:
                ok_all = False
                print(f"  ✗ {tag}: " + " | ".join(problems))
            else:
                print(f"  ✓ {tag}  (اقدام‌ها: {n_actions})")

    return ok_all


def main() -> int:
    print("=== ساخت داربست پرامپت‌ها (نسخه ۲) ===\n")
    os.makedirs(PROMPTS_DIR, exist_ok=True)
    print(f"پوشه‌ی پرامپت: {PROMPTS_DIR}\n")

    print("--- نوشتن فایل‌ها ---")
    write_text(os.path.join(PROMPTS_DIR, "system_prompt_description.txt"), PROMPT_DESCRIPTION)
    write_text(os.path.join(PROMPTS_DIR, "system_prompt_pddl.txt"), PROMPT_PDDL)

    few_shot_path = os.path.join(PROMPTS_DIR, "few_shot_examples.json")
    with open(few_shot_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(FEW_SHOT_EXAMPLES, f, ensure_ascii=False, indent=2)
    n_ex = sum(len(v) for v in FEW_SHOT_EXAMPLES.values())
    print(f"  ✓ {os.path.relpath(few_shot_path, BASE_DIR)}  "
          f"({len(FEW_SHOT_EXAMPLES)} دامنه، {n_ex} مثال)")

    ok = validate_examples()

    print("\n" + "=" * 55)
    if ok:
        print("✅ داربست آماده شد. همه‌ی مثال‌ها سالم‌اند.")
        print("   گام بعد:  python verify_few_shot.py   (اعتبارسنجی با Fast Downward)")
        print("   سپس:      python pilot.py --n 2")
        return 0
    else:
        print("⚠ برخی مثال‌ها مشکل ساختاری دارند؛ فهرست بالا را ببینید.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
