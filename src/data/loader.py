"""
تحميل وتنظيف German Credit Dataset.
هذا الـ dataset يُستخدم كـ proxy لإثبات منهجية Mithaq.
في الإنتاج: سيتم استبداله ببيانات JOF APIs الأردنية.
"""
import pandas as pd
from pathlib import Path

# أسماء الأعمدة الـ 20 للـ german.data (بدون headers)
FEATURE_NAMES = [
    "checking_account_status",   # نوع حساب الجاري (A11-A14)
    "duration_months",           # مدة القرض بالأشهر
    "credit_history",            # تاريخ الائتمان (A30-A34)
    "purpose",                   # الغرض من القرض (A40-A410)
    "credit_amount",             # مبلغ القرض
    "savings_account",           # حساب التوفير (A61-A65)
    "employment_since",          # سنوات العمل (A71-A75)
    "installment_rate",          # نسبة القسط من الدخل (1-4)
    "personal_status_sex",       # الحالة الاجتماعية والجنس
    "other_debtors",             # ضامنون آخرون
    "residence_since",           # سنوات الإقامة الحالية
    "property",                  # الممتلكات
    "age",                       # العمر بالسنوات
    "other_installment_plans",   # خطط أقساط أخرى
    "housing",                   # نوع السكن
    "existing_credits",          # عدد القروض الحالية
    "job",                       # نوع الوظيفة
    "dependents",                # عدد المعالين
    "telephone",                 # هاتف مسجل؟
    "foreign_worker",            # عامل أجنبي؟
]

TARGET_COL = "default_risk"  # 0 = جيد, 1 = سيء (خطر تعثر)

# تحديد المسار للبيانات
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "german.data"


def load_german_credit() -> pd.DataFrame:
    """
    تحميل German Credit dataset وتنظيفه.

    Returns:
        DataFrame بـ 1000 صف و 21 عمود (20 ميزة + target)
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"German Credit data file not found at {DATA_PATH}")

    df = pd.read_csv(
        DATA_PATH,
        sep=" ",
        header=None,
        names=FEATURE_NAMES + [TARGET_COL]
    )

    # German Credit: 1 = جيد, 2 = سيء → نحول لـ 0/1 (0=جيد، 1=خطر تعثر)
    df[TARGET_COL] = df[TARGET_COL].map({1: 0, 2: 1})

    return df
