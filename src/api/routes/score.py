from fastapi import APIRouter, HTTPException
from typing import List
from src.api.schemas import (
    CreditApplicationInput,
    CreditScoreResponse,
    GovernorateFairnessRow,
)
from src.model.predictor import predict_credit_score
from src.model.fairness import compute_governorate_fairness

router = APIRouter(prefix="/api/v1", tags=["Credit Scoring"])


@router.post(
    "/score",
    response_model=CreditScoreResponse,
    summary="تقييم الجدارة الائتمانية",
    description="""
    يحلل السلوك المالي للتاجر (JoMoPay / eFAWATEERcom / CliQ) ويعيد درجة ائتمانية
    مع تفسير كامل للقرار عبر SHAP بأسماء عربية مقروءة.

    **في الإنتاج:** البيانات تأتي مباشرة من JOF APIs (Jordan Open Finance Standards)
    بعد الحصول على موافقة العميل الصريحة.

    **في النموذج الحالي (Proof of Concept):** البيانات اصطناعية مُعلنة بشفافية لإثبات المنهجية.
    """,
)
async def calculate_credit_score(application: CreditApplicationInput):
    try:
        result = predict_credit_score(application.model_dump())
        return CreditScoreResponse(
            credit_score=result.credit_score,
            default_probability=result.default_probability,
            risk_level=result.risk_level,
            recommendation=result.recommendation,
            top_factors=result.top_factors,
            confidence=result.confidence,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/fairness",
    response_model=List[GovernorateFairnessRow],
    summary="لوحة العدالة حسب المحافظة",
    description="""
    يُثبت الشمول المالي: النموذج لا يستخدم أي ميزة جغرافية أو ديموغرافية، لذا تتحدد
    نِسب الموافقة عبر المحافظات الأردنية الـ 12 بالسلوك المالي وحده لا بمكان الإقامة.
    """,
)
async def governorate_fairness():
    try:
        return compute_governorate_fairness()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
