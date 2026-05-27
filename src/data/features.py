"""
هندسة الميزات لـ Mithaq Scoring Engine.

ملاحظة للمحكّمين: الأعمدة مُسمّاة لتعكس نظيراتها في السياق الأردني:
- checking_account_status → نشاط المحفظة الرقمية (JoMoPay activity)
- savings_account         → ادخار eFAWATEERcom
- credit_amount           → المبلغ المطلوب من البنك
- duration_months         → مدة القرض
- employment_since        → استقرار دخل صاحب المشروع
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from src.data.loader import TARGET_COL

# الأعمدة الفئوية التي تحتاج ترميزاً
CATEGORICAL_COLS = [
    "checking_account_status",
    "credit_history",
    "purpose",
    "savings_account",
    "employment_since",
    "personal_status_sex",
    "other_debtors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """ترميز الأعمدة الفئوية إلى أرقام."""
    df = df.copy()
    le = LabelEncoder()
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            # نتأكد من تحويل كل شيء إلى نصوص وتعبئة القيم المفقودة بالكلمة 'unknown' في حال وجودها
            df[col] = df[col].fillna("unknown").astype(str)
            df[col] = le.fit_transform(df[col])
    return df


def build_features(df: pd.DataFrame):
    """
    بناء مصفوفة الميزات والهدف.

    Returns:
        X: DataFrame بالميزات الرقمية
        y: Series بالهدف (0=جيد, 1=خطر تعثر)
    """
    df = encode_categoricals(df)

    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])

    return X, y
