# کد و نتایج پایان‌نامه

## بهینه‌سازی سبد سرمایه مبتنی بر Transformer با توضیح‌پذیری دو‌سطحی مبتنی بر Shapley

این مخزن، کد، داده‌های پردازش‌شده، checkpointها و خروجی‌های بازتولیدپذیر بخش عملی پایان‌نامهٔ **مجید مومنی** را دربر می‌گیرد. هدف پروژه، یادگیری مستقیم وزن‌های یک سبد long-only از تاریخچهٔ بازار و توضیح تصمیم مدل در دو سطح است:

1. اهمیت ویژگی‌ها و پنجره‌های زمانی؛
2. مشارکت هر دارایی در عملکرد سبد.

مدل اصلی یک **Portfolio Transformer** است که از ۳۸ ویژگی، پنجرهٔ نگاه‌به‌عقب ۶۰روزه و جهان سرمایه‌گذاری ۴۰دارایی استفاده می‌کند. در سناریوی **Cap20**، وزن هر دارایی حداکثر ۲۰٪ است. این قید در گذر رو به جلو با projection دقیق capped simplex اعمال و در گذر رو به عقب با گرادیان جانشین **Straight-Through** آموزش داده می‌شود.

> این مخزن یک artifact پژوهشی برای بازتولید و ممیزی نتایج پایان‌نامه است؛ نتایج آن توصیهٔ سرمایه‌گذاری یا تضمین عملکرد آتی نیست.

## استناد

اگر از کد، داده‌های پردازش‌شده یا نتایج این مخزن استفاده می‌کنید، لطفاً به پایان‌نامه و این مخزن ارجاع دهید. مشخصات کتاب‌شناختی نهایی (سال دفاع، دانشگاه و DOI در صورت انتشار) را با نسخهٔ رسمی پایان‌نامه تطبیق دهید.

قالب پیشنهادی ارجاع:

```text
مومنی، مجید. «بهینه‌سازی سبد سرمایه مبتنی بر Transformer با استفاده از
توضیح‌پذیری دو‌سطحی مبتنی بر Shapley». پایان‌نامهٔ کارشناسی ارشد.
کد و نتایج بازتولیدپذیر: این مخزن.
```

قالب BibTeX:

```bibtex
@mastersthesis{momeni_transformer_portfolio,
  author = {مجید مومنی},
  title  = {بهینه‌سازی سبد سرمایه مبتنی بر Transformer با استفاده از توضیح‌پذیری دو‌سطحی مبتنی بر Shapley},
  note   = {کد و نتایج بازتولیدپذیر پایان‌نامه؛ مشخصات دانشگاه و سال مطابق نسخه رسمی پایان‌نامه تکمیل شود}
}
```

## خلاصهٔ روش

- ورودی هر نمونه: تانسور `60 × 40 × 38` (زمان × دارایی × ویژگی)؛
- خروجی: بردار وزن ۴۰بعدی با وزن‌های نامنفی و مجموع برابر یک؛
- تابع هدف: Sharpe تعدیل‌شده با هزینهٔ turnover؛
- تقسیم داده: زمانی و بدون shuffle تصادفی؛
- توضیح‌پذیری: WindowSHAP در سطح ویژگی، زمان و دارایی؛
- کنترل‌های ممیزی: feasibility، collapse، گرادیان projection و پایداری میان seedها.

قید سقف ۲۰٪، ریسک تمرکز روی یک دارایی را محدود می‌کند؛ به‌تنهایی تضمین‌کنندهٔ تنوع کلی یا بهبود Sharpe نیست.

## نتایج مرجع چندبذری

ارزیابی نهایی با seedهای `42`، `123`، `2026`، `3407` و `7777` انجام شده است. اعداد زیر میانگین ± انحراف معیار روی پنج seed هستند.

| سناریو | Test Sharpe | بازده سالانه | نوسان سالانه | افت بیشینه | Turnover |
|---|---:|---:|---:|---:|---:|
| Base | 2.706 ± 0.369 | 1.553 ± 0.262 | 0.283 ± 0.026 | −0.174 ± 0.032 | 0.346 ± 0.022 |
| Cap20 | 2.759 ± 0.502 | 1.461 ± 0.327 | 0.260 ± 0.018 | −0.157 ± 0.034 | 0.334 ± 0.073 |

یافته‌های اصلی:

- هر پنج اجرای Cap20 feasible و non-collapsed بودند.
- سقف در `71.35% ± 22.34%` دوره‌های test فعال شد و میانگین دارایی‌های روی سقف `1.28 ± 0.52` بود.
- اختلاف `Cap20 − Base` میان seedها جهت ثابتی نداشت؛ شواهدی برای برتری مثبت و پایدار Cap20 وجود ندارد.
- Cap20 در آزمون زوجی نسبت به Equal-weight، Buy-and-hold و Inverse-volatility برتری نشان داد؛ برتری نسبت به Markowitz تأیید نشد.
- LSTM و BiLSTM با همین پروتکل چندبذری و قید Cap20 بازآموزی نشده‌اند؛ بنابراین ادعای مقایسهٔ منصفانه با نسخهٔ مقید آن‌ها مطرح نمی‌شود.

گزارش تفصیلی در [گزارش نهایی چندبذری](outputs/runs/constrained_st_temp05_multiseed/گزارش_نهایی_چندبذری.md) و فایل‌های خام در [پوشهٔ اجرای مرجع](outputs/runs/constrained_st_temp05_multiseed/) قرار دارد.

## مسئلهٔ Collapse و راه‌حل

در اجرای اولیه، projection مستقیم به logits تقریباً یکنواخت و وزن‌هایی نزدیک Equal-weight منجر شد. audit تشخیصی، `std logits ≈ 0.00385`، turnover نزدیک صفر، شباهت کسینوسی نزدیک یک و حساسیت بسیار کم به اغتشاش ورودی را نشان داد.

روش نهایی، projection دقیق را در forward نگه می‌دارد و برای backward از Straight-Through استفاده می‌کند. این گرادیان جانشین بایاس‌دار است و این مخزن نه ادعای مشتق دقیق projection را دارد و نه تضمین نظری همگرایی.

## ساختار مخزن

```text
.
├── data/
│   ├── raw/                         # دادهٔ خام ورودی
│   └── processed/                   # آرایه‌ها و metadataی splitهای زمانی
├── docs/notes/                      # تعریف‌ها و نکات داده
├── models/checkpoints/
│   └── constrained_st_temp05_multiseed/
│       ├── base_seed_*/              # checkpointهای Base
│       └── cap20_seed_*/             # checkpointهای Cap20
├── outputs/
│   ├── constraint_diagnostic_v1/     # diagnostic grid روی train/validation
│   └── runs/constrained_st_temp05_multiseed/
│       ├── *_seed_*/                 # خروجی هر seed و سناریو
│       ├── shapley_multiseed/        # جداول تجمیع‌شدهٔ Shapley
│       └── *.csv / *.md              # گزارش‌ها و خلاصه‌ها
├── src/                              # مدل، آموزش، ارزیابی و تحلیل
├── tests/                            # آزمون‌های هستهٔ مدل
├── requirements.txt                  # وابستگی‌های حداقلی
├── requirements-lock.txt             # محیط دقیق اجرای مرجع
└── README.md
```

## نصب و بررسی سریع

نیازمندی‌ها: Python 3.10 یا 3.11 و PyTorch 2.0 یا جدیدتر. GPU سازگار با CUDA اختیاری است.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

برای نصب معمول، فقط `requirements.txt` کافی است. فایل `requirements-lock.txt` یک snapshot از محیط اجرای مرجع پایان‌نامه (شامل نسخه‌های دقیق وابستگی‌های مستقیم و غیرمستقیم) است و برای بازتولید همان محیط نگه‌داری شده است؛ چون wheel مربوط به PyTorch به سیستم‌عامل، معماری و CUDA وابسته است، ممکن است روی همهٔ سیستم‌ها بدون تغییر نصب نشود. همهٔ دستورها از ریشهٔ مخزن اجرا می‌شوند.

## بازتولید مرحله‌ای

### ۱) پیش‌پردازش داده

فایل خام در `data/raw/dataset.csv` و نسخهٔ پردازش‌شده در `data/processed/` قرار دارد. برای ساخت دوبارهٔ آرایه‌ها:

```powershell
python src/preprocess.py
```

split نهایی شامل ۱۳۳ دورهٔ train، ۴۵ دورهٔ validation و ۳۷ دورهٔ پنج‌روزهٔ test است.

### ۲) ممیزی گرادیان projection

```powershell
python src/diagnose_projection_gradients.py
```

این آزمون رفتار گرادیان را در نواحی binding و non-binding بررسی می‌کند.

### ۳) diagnostic grid بدون استفاده از test

```powershell
python src/run_constraint_diagnostics.py `
  --run-id constraint_diagnostic_local `
  --epochs 25 `
  --seed 42

python src/summarize_constraint_diagnostic_grid.py `
  --run-id constraint_diagnostic_local
```

انتخاب روش constraint و temperature فقط با train/validation انجام می‌شود؛ test در این مرحله بارگذاری نمی‌شود.

### ۴) آموزش نهایی Base و Cap20 در پنج seed

```powershell
python src/run_transformer_multiseed.py `
  --run-id reproduction_multiseed `
  --seeds 42 123 2026 3407 7777 `
  --epochs 100 `
  --patience 20 `
  --temperature 0.5 `
  --learning-rate 0.0001 `
  --entropy-coefficient 0.001 `
  --weight-decay 0.0001 `
  --gradient-clip 1.0
```

checkpoint هر seed فقط با Validation Sharpe انتخاب می‌شود و test پس از تثبیت checkpoint ارزیابی می‌شود. برای جلوگیری از بازنویسی خروجی‌های مرجع، `--run-id` جدید انتخاب کنید.

### ۵) ساخت گزارش و آزمون زوجی

```powershell
python src/finalize_multiseed_constrained_analysis.py `
  --run-id reproduction_multiseed `
  --seeds 42 123 2026 3407 7777 `
  --bootstrap-samples 5000 `
  --block-length 4
```

آزمون اصلی، paired circular moving-block bootstrap روی بازده‌های هم‌تاریخ است و اختلاف‌ها را برای هر seed جداگانه گزارش می‌کند.

### ۶) توضیح‌پذیری Shapley

برای هر checkpoint مدل Cap20 اجرا کنید (نمونهٔ seed 42):

```powershell
python src/explain.py `
  --checkpoint-path models/checkpoints/reproduction_multiseed/cap20_seed_42/transformer.pt `
  --output-dir outputs/runs/reproduction_multiseed/cap20_seed_42/explanations
```

پس از اجرای پنج seed، نتایج را تجمیع و نمودارها را تولید کنید:

```powershell
python src/aggregate_multiseed_shapley.py `
  --run-id reproduction_multiseed `
  --seeds 42 123 2026 3407 7777
```

پروتکل Shapley:

- ویژگی: ۳۸ گروه، ۳۲ permutation، آخرین تصمیم test هر seed؛
- زمان: شش پنجرهٔ ۱۰روزه، ۶۴ permutation، آخرین تصمیم test هر seed؛
- دارایی: ۴۰ دارایی، تمام ۳۷ دورهٔ test، ۲۵۶ permutation؛
- baseline ویژگی و زمان: میانگین توزیع train.

جداول تجمیع‌شدهٔ نتایج در [`shapley_multiseed`](outputs/runs/constrained_st_temp05_multiseed/shapley_multiseed) قرار دارند.

## فایل‌های نتیجهٔ مهم

| مسیر | محتوا |
|---|---|
| `multiseed_seed_level_report.csv` | نتیجهٔ هر seed، سناریو و وضعیت collapse |
| `multiseed_summary_with_collapse.csv` | میانگین، انحراف معیار، میانه، کمینه و بیشینه |
| `paired_bootstrap_comparisons.csv` | مقایسه‌های زوجی و CI 95٪ |
| `transformer_seed_results.csv` | معیارها و diagnostics خام اجراها |
| `constraint_diagnostic_v1/diagnostic_grid_comparison.csv` | نتیجهٔ diagnostic grid |
| `shapley_multiseed/*.csv` | تجمیع و پایداری توضیحات Shapley |

## کنترل نشت داده

1. پارامترهای constraint و temperature فقط با train/validation انتخاب شدند.
2. checkpoint هر seed فقط بر اساس Validation Sharpe انتخاب شد.
3. test در diagnostic grid استفاده نشد.
4. test تنها پس از تثبیت تنظیمات برای ارزیابی نهایی بارگذاری شد.
5. هیچ ابرپارامتر جدیدی بر اساس test انتخاب نشده است.

## محدودیت‌ها

- مجموعهٔ test فقط ۳۷ دوره دارد؛ بنابراین فاصله‌های اطمینان ممکن است پهن باشند.
- اثر Cap20 نسبت به Base به seed حساس است و جهت پایدار ندارد.
- Straight-Through گرادیان جانشین بایاس‌دار دارد.
- توضیح ویژگی و زمان فقط آخرین تصمیم test هر seed را پوشش می‌دهد.
- هزینهٔ معامله در تابع ارزش ائتلاف‌های Shapley برای دارایی وارد نشده است.
- LSTM و BiLSTM تحت قید Cap20 و پروتکل پنج‌بذری یکسان بازآموزی نشده‌اند.

## فایل‌های کلیدی کد

| فایل | کاربرد |
|---|---|
| `src/preprocess.py` | پاک‌سازی، مهندسی ویژگی و split زمانی |
| `src/model.py` | معماری Portfolio Transformer |
| `src/portfolio_utils.py` | تابع هدف، turnover و projectionهای capped simplex |
| `src/train.py` | آموزش، early stopping و ثبت diagnostics |
| `src/evaluate.py` | معیارها، benchmarkها و bootstrap زوجی |
| `src/analyze_constrained_checkpoint.py` | audit feasibility، collapse و حساسیت ورودی |
| `src/run_constraint_diagnostics.py` | diagnostic grid روی train/validation |
| `src/run_transformer_multiseed.py` | آموزش نهایی چندبذری |
| `src/finalize_multiseed_constrained_analysis.py` | گزارش نهایی و مقایسه‌های زوجی |
| `src/explain.py` | محاسبهٔ Shapley ویژگی، زمان و دارایی |
| `src/aggregate_multiseed_shapley.py` | تجمیع و رسم نتایج پنج‌بذری |

## وضعیت بازتولید

خروجی‌های commit‌شده در `outputs/runs/constrained_st_temp05_multiseed/` و checkpointهای متناظر در `models/checkpoints/constrained_st_temp05_multiseed/` همان نتایج جدول این README را تشکیل می‌دهند. اجرای آزمایش جدید را با `run-id` متفاوت انجام دهید تا artifactهای مرجع حفظ شوند.
