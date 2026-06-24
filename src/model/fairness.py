"""
لوحة العدالة حسب المحافظة (Fairness Dashboard).

تُثبت قصة الشمول المالي: بما أن النموذج لا يستخدم أي ميزة جغرافية أو ديموغرافية،
فإن نِسب الموافقة عبر المحافظات الأردنية الـ 12 تتحدد بالسلوك المالي وحده،
لا بمكان إقامة التاجر. نحسب لكل محافظة: نسبة الموافقة، متوسط الدرجة، ونسبة التعثّر الفعلية.
"""
import functools
from typing import List
from src.data.loader import load_mithaq_data, TARGET_COL
from src.data.features import build_features
from src.model.trainer import load_trained_model

# عتبة الموافقة الافتراضية (درجة ائتمانية ≥ 55 = موافقة/موافقة مشروطة)
APPROVAL_THRESHOLD = 55.0


@functools.lru_cache(maxsize=8)
def compute_governorate_fairness(threshold: float = APPROVAL_THRESHOLD) -> List[dict]:
    """
    حساب مقاييس العدالة لكل محافظة عبر تمرير كامل المحفظة الاصطناعية على النموذج.

    Returns:
        قائمة قواميس لكل محافظة: العدد، نسبة الموافقة، متوسط الدرجة، نسبة التعثّر الفعلية.
    """
    df = load_mithaq_data()
    X, y = build_features(df)
    model = load_trained_model()

    proba = model.predict_proba(X)[:, 1]
    scores = (1.0 - proba) * 100.0
    gov = df["governorate"].to_numpy()
    y_arr = y.to_numpy()

    rows = []
    for g in sorted(set(gov)):
        mask = gov == g
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append({
            "governorate": g,
            "count": count,
            "approval_rate": round(float((scores[mask] >= threshold).mean()), 4),
            "avg_score": round(float(scores[mask].mean()), 2),
            "actual_default_rate": round(float(y_arr[mask].mean()), 4),
        })

    # ترتيب تنازلي حسب نسبة الموافقة لعرض أوضح
    rows.sort(key=lambda r: r["approval_rate"], reverse=True)
    return rows
