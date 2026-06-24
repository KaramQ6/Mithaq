"""
هندسة الميزات لـ Mithaq Scoring Engine.

- العمود الفئوي الوحيد هو القطاع (sector) ويُرمَّز بخريطة ثابتة لضمان توافق
  التدريب مع الاستدلال (نفس الترميز دائماً).
- المحافظة (governorate) حقل تحليلي فقط ويُستبعد من مصفوفة الميزات X.
- لا توجد أي ميزة ديموغرافية في X بقرار تصميمي صارم.
"""
import pandas as pd
from src.data.loader import TARGET_COL, ANALYTICAL_COLS

# الأعمدة الفئوية التي تحتاج ترميزاً (القطاع فقط)
CATEGORICAL_COLS = ["sector"]

# مستويات ثابتة لكل عمود فئوي → ترميز رقمي مستقر بين التدريب والاستدلال
CATEGORY_LEVELS = {
    "sector": ["retail", "services", "manufacturing", "agriculture", "food", "tech"],
}


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """ترميز الأعمدة الفئوية إلى أرقام بخريطة ثابتة (غير معتمدة على ترتيب البيانات)."""
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            levels = CATEGORY_LEVELS[col]
            mapping = {lvl: i for i, lvl in enumerate(levels)}
            # أي قيمة غير معروفة → -1 (سلوك دفاعي بدل الانهيار)
            df[col] = df[col].astype(str).str.lower().map(mapping).fillna(-1).astype(int)
    return df


def build_features(df: pd.DataFrame):
    """
    بناء مصفوفة الميزات والهدف.

    Returns:
        X: DataFrame بالميزات الرقمية الـ 16 (بدون المحافظة، بدون الهدف).
        y: Series بالهدف (0=جيد, 1=تعثّر).
    """
    df = encode_categoricals(df)

    y = df[TARGET_COL]
    drop_cols = [TARGET_COL] + [c for c in ANALYTICAL_COLS if c in df.columns]
    X = df.drop(columns=drop_cols)

    return X, y
