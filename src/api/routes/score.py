from fastapi import APIRouter, HTTPException
from src.api.schemas import CreditApplicationInput, CreditScoreResponse
from src.model.predictor import predict_credit_score

router = APIRouter(prefix="/api/v1", tags=["Credit Scoring"])


@router.post(
    "/score",
    response_model=CreditScoreResponse,
    summary="تقييم الجدارة الائتمانية",
    description="""
    يحلل بيانات العميل المالية ويعيد درجة ائتمانية مع تفسير كامل للقرار.

    **في الإنتاج:** البيانات تأتي مباشرة من JOF APIs (Jordan Open Finance Standards)
    بعد الحصول على موافقة العميل الصريحة.

    **في النموذج الحالي (Proof of Concept):** البيانات تُدخل يدوياً لإثبات منهجية النموذج.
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
