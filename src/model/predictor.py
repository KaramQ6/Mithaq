"""
التنبؤ بالجدارة الائتمانية مع تفسير النتائج عبر SHAP.

SHAP (SHapley Additive exPlanations):
- يشرح لماذا حصل التاجر على هذه الدرجة
- يحدد أكثر العوامل أثّرت في القرار بأسماء عربية مقروءة
- يبني الثقة بين النظام والمسؤول الائتماني في البنك

التوصيات والعتبات مرتبطة بالإشارات السلوكية الجديدة (انضباط فواتير eFAWATEERcom،
استقرار تدفقات JoMoPay، واتساع شبكة CliQ).
"""
import shap
import functools
import pandas as pd
from dataclasses import dataclass
from typing import List
from src.data.features import encode_categoricals
from src.model.trainer import load_trained_model

# خريطة أسماء عربية مقروءة لكل ميزة (تُعرض في تفسير SHAP بدل الاسم البرمجي)
FEATURE_LABELS_AR = {
    "wallet_age_months": "عمر المحفظة الرقمية (أشهر)",
    "avg_monthly_inflow_jod": "متوسط التدفق الداخل الشهري",
    "avg_monthly_outflow_jod": "متوسط التدفق الخارج الشهري",
    "inflow_volatility": "تذبذب الدخل الشهري",
    "avg_wallet_balance_jod": "متوسط رصيد المحفظة",
    "bills_paid_12m": "عدد الفواتير المدفوعة (12 شهر)",
    "bill_ontime_ratio": "نسبة دفع الفواتير في موعدها",
    "avg_days_late": "متوسط أيام التأخر في السداد",
    "cliq_tx_count_3m": "عدد معاملات CliQ (3 أشهر)",
    "cliq_unique_counterparties": "عدد أطراف التعامل عبر CliQ",
    "cliq_inflow_outflow_ratio": "نسبة الوارد إلى الصادر في CliQ",
    "business_age_months": "عمر النشاط التجاري (أشهر)",
    "sector": "قطاع النشاط التجاري",
    "monthly_revenue_jod": "الإيراد الشهري",
    "requested_amount_jod": "المبلغ المطلوب",
    "requested_tenor_months": "مدة السداد المطلوبة (أشهر)",
}

# نحمّل النموذج والـ explainer بشكل كسلان (Lazy Loading) عند الحاجة
_model = None
_explainer = None


def _get_model():
    global _model
    if _model is None:
        _model = load_trained_model()
    return _model


def _get_explainer():
    global _explainer
    if _explainer is None:
        model = _get_model()
        # بما أننا نستخدم CalibratedClassifierCV، يجب استخراج نموذج LightGBM الأساسي للتوافق مع TreeExplainer
        if hasattr(model, "estimator"):
            base_estimator = model.estimator
        elif hasattr(model, "calibrated_classifiers_") and len(model.calibrated_classifiers_) > 0:
            base_estimator = model.calibrated_classifiers_[0].estimator
        else:
            base_estimator = model
        _explainer = shap.TreeExplainer(base_estimator)
    return _explainer


@dataclass
class CreditResult:
    credit_score: float          # 0-100 (100 = أعلى جدارة)
    default_probability: float   # 0.0-1.0 احتمال التعثر
    risk_level: str              # Low / Medium / High Risk
    recommendation: str          # قرار الموافقة
    top_factors: List[dict]      # أهم العوامل المؤثرة (بأسماء عربية)
    confidence: float            # مستوى ثقة النموذج


@functools.lru_cache(maxsize=1024)
def _predict_credit_score_cached(raw_input_tuple: tuple) -> tuple:
    """
    Predict a cached credit score, risk assessment, and SHAP-based factor summary.
    
    Parameters:
    	raw_input_tuple (tuple): Sorted input key-value pairs used to build the prediction record and cache key.
    
    Returns:
    	tuple: A tuple containing the credit score, default probability, risk level, recommendation, top factors, and confidence.
    """
    raw_input = dict(raw_input_tuple)
    model = _get_model()

    # تحويل المدخل إلى DataFrame وترميز القطاع (المحافظة تُستبعد لاحقاً عبر reindex)
    df_input = pd.DataFrame([raw_input])
    df_encoded = encode_categoricals(df_input)

    # التأكد من وجود كل أعمدة النموذج بالترتيب الصحيح (يُسقط أي عمود تحليلي مثل المحافظة)
    expected_cols = model.feature_name_ if hasattr(model, "feature_name_") else model.estimator.feature_name_
    df_encoded = df_encoded.reindex(columns=expected_cols, fill_value=0)

    # التنبؤ باحتمال التعثر (احتمال معاير حقيقي — بلا تشبع قسري يفقد المصداقية)
    default_prob = float(model.predict_proba(df_encoded)[0][1])
    credit_score = round((1 - default_prob) * 100, 1)

    # تصنيف المخاطر والتوصيات (مرتبطة بالإشارات السلوكية الجديدة)
    if credit_score >= 75:
        risk_level = "Low Risk"
        recommendation = (
            "✅ موافقة كاملة — التاجر يُظهر انضباطاً عالياً في سداد فواتير eFAWATEERcom، "
            "واستقراراً واضحاً في تدفقات محفظة JoMoPay، وشبكة CliQ واسعة. "
            "يوصى بمنح التسهيل بالشروط العادية."
        )
    elif credit_score >= 55:
        risk_level = "Medium Risk"
        recommendation = (
            "⚠️ موافقة مشروطة — مؤشرات السلوك المالي مقبولة مع بعض التذبذب في الدخل أو انضباط "
            "سداد متوسط. يوصى بتسهيل مخفّض أو متابعة دورية لنسبة دفع الفواتير وتذبذب تدفقات المحفظة."
        )
    else:
        risk_level = "High Risk"
        recommendation = (
            "❌ رفض — ضعف انتظام سداد الفواتير وارتفاع تذبذب الدخل وضيق شبكة CliQ يرفع احتمال التعثّر. "
            "يوصى ببناء سجل سلوكي أطول وتحسين الانضباط قبل إعادة التقديم."
        )

    # حساب قيم SHAP وتفسيرها بدقة ودفاعية تامة لتجنب اختلاف إصدارات المكتبة
    explainer = _get_explainer()
    shap_values = explainer.shap_values(df_encoded)

    # معالجة ذكية ودفاعية لمختلف أشكال مخرجات مكتبة SHAP
    if isinstance(shap_values, list):
        shap_arr = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
    elif hasattr(shap_values, "values"):
        vals = shap_values.values
        if len(vals.shape) == 3:
            shap_arr = vals[0, :, 1]
        elif len(vals.shape) == 2:
            shap_arr = vals[0]
        else:
            shap_arr = vals
    else:
        if len(shap_values.shape) == 3:
            shap_arr = shap_values[0, :, 1]
        elif len(shap_values.shape) == 2:
            shap_arr = shap_values[0]
        else:
            shap_arr = shap_values

    # ربط الميزات بقيم تأثيرها وفرزها حسب الأهمية (القيمة المطلقة الأكبر)
    factor_impacts = sorted(
        zip(expected_cols, shap_arr),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:5]

    top_factors = [
        {
            "factor": FEATURE_LABELS_AR.get(col, col),  # الاسم العربي المقروء
            "impact": round(float(val), 4),
            "direction": "↑ يرفع الخطر" if val > 0 else "↓ يخفض الخطر"
        }
        for col, val in factor_impacts
    ]

    confidence = float(max(model.predict_proba(df_encoded)[0]))

    return credit_score, default_prob, risk_level, recommendation, top_factors, confidence


def predict_credit_score(raw_input: dict) -> CreditResult:
    """
    حساب الدرجة الائتمانية مع تفسير SHAP باستعمال الـ Caching لسرعة استجابة فائقة.
    """
    # تحويل القاموس إلى tuple من key-value مرتب ليمرر للدالة المخبأة
    raw_input_tuple = tuple(sorted(raw_input.items()))

    score, prob, risk, rec, factors, conf = _predict_credit_score_cached(raw_input_tuple)

    return CreditResult(
        credit_score=score,
        default_probability=prob,
        risk_level=risk,
        recommendation=rec,
        top_factors=factors,
        confidence=conf,
    )
