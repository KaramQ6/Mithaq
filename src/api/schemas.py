"""
نماذج Pydantic للـ API مع التحقق الصارم من صحة البيانات (Pydantic Validators).
مصممة لتعكس ما سيأتي من JOF APIs الأردنية في المستقبل (JoMoPay / eFAWATEERcom / CliQ).

⚠️ لا تحتوي على أي حقل ديموغرافي (جنس/جنسية/عمر). حقل المحافظة تحليلي فقط ولا يدخل في التقييم.
"""
from pydantic import BaseModel, Field, field_validator
from typing import List

VALID_SECTORS = {"retail", "services", "manufacturing", "agriculture", "food", "tech"}
VALID_GOVERNORATES = {
    "Amman", "Irbid", "Zarqa", "Balqa", "Madaba", "Karak",
    "Tafilah", "Maan", "Aqaba", "Mafraq", "Jerash", "Ajloun",
}


class CreditApplicationInput(BaseModel):
    """
    بيانات طلب تقييم الجدارة الائتمانية (سلوكية وعادلة).
    في البيئة الحقيقية: هذه البيانات تأتي من JOF APIs بعد موافقة العميل.
    """
    # --- JoMoPay: نشاط المحفظة الرقمية ---
    wallet_age_months: int = Field(..., ge=1, le=120, description="عمر المحفظة الرقمية بالأشهر")
    avg_monthly_inflow_jod: float = Field(..., ge=50, le=20000, description="متوسط التدفق الداخل الشهري (دينار)")
    avg_monthly_outflow_jod: float = Field(..., ge=50, le=20000, description="متوسط التدفق الخارج الشهري (دينار)")
    inflow_volatility: float = Field(..., ge=0.0, le=2.0, description="تذبذب الدخل (معامل الاختلاف) — إشارة استقرار")
    avg_wallet_balance_jod: float = Field(..., ge=0, le=15000, description="متوسط رصيد المحفظة (دينار)")

    # --- eFAWATEERcom: انضباط الفواتير ---
    bills_paid_12m: int = Field(..., ge=0, le=60, description="عدد الفواتير المدفوعة خلال 12 شهر")
    bill_ontime_ratio: float = Field(..., ge=0.0, le=1.0, description="نسبة دفع الفواتير في موعدها (الإشارة الذهبية)")
    avg_days_late: float = Field(..., ge=0, le=60, description="متوسط أيام التأخر في السداد")

    # --- CliQ: شبكة الدفع ---
    cliq_tx_count_3m: int = Field(..., ge=0, le=500, description="عدد معاملات CliQ خلال 3 أشهر")
    cliq_unique_counterparties: int = Field(..., ge=0, le=200, description="عدد أطراف التعامل الفريدة (اتساع الثقة)")
    cliq_inflow_outflow_ratio: float = Field(..., ge=0.0, le=5.0, description="نسبة الوارد إلى الصادر عبر CliQ")
    business_age_months: int = Field(..., ge=1, le=240, description="عمر النشاط التجاري بالأشهر")

    # --- سياق العمل (عادل، غير ديموغرافي) ---
    sector: str = Field(..., description="قطاع النشاط: retail/services/manufacturing/agriculture/food/tech")
    monthly_revenue_jod: float = Field(..., ge=200, le=50000, description="الإيراد الشهري (دينار)")
    requested_amount_jod: float = Field(..., ge=500, le=100000, description="المبلغ المطلوب (دينار)")
    requested_tenor_months: int = Field(..., ge=3, le=60, description="مدة السداد المطلوبة بالأشهر")

    # --- حقل تحليلي فقط (لا يدخل في التقييم) ---
    governorate: str = Field(default="Amman", description="المحافظة (تحليلية فقط — لا تؤثر في الدرجة)")

    @field_validator("sector")
    @classmethod
    def validate_sector(cls, v: str) -> str:
        if v.lower() not in VALID_SECTORS:
            raise ValueError(f"Invalid sector. Must be one of {sorted(VALID_SECTORS)}")
        return v.lower()

    @field_validator("governorate")
    @classmethod
    def validate_governorate(cls, v: str) -> str:
        if v not in VALID_GOVERNORATES:
            raise ValueError(f"Invalid governorate. Must be one of {sorted(VALID_GOVERNORATES)}")
        return v

    @field_validator("avg_monthly_outflow_jod")
    @classmethod
    def validate_outflow_reasonable(cls, v: float) -> float:
        # حد منطقي: التدفق الخارج لا يتجاوز سقف النطاق
        if v < 0:
            raise ValueError("avg_monthly_outflow_jod cannot be negative")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "wallet_age_months": 60,
                "avg_monthly_inflow_jod": 6500,
                "avg_monthly_outflow_jod": 5200,
                "inflow_volatility": 0.25,
                "avg_wallet_balance_jod": 3200,
                "bills_paid_12m": 28,
                "bill_ontime_ratio": 0.96,
                "avg_days_late": 2,
                "cliq_tx_count_3m": 180,
                "cliq_unique_counterparties": 45,
                "cliq_inflow_outflow_ratio": 1.3,
                "business_age_months": 96,
                "sector": "services",
                "monthly_revenue_jod": 7000,
                "requested_amount_jod": 9000,
                "requested_tenor_months": 18,
                "governorate": "Amman",
            }
        }


class FactorImpact(BaseModel):
    factor: str
    impact: float
    direction: str


class CreditScoreResponse(BaseModel):
    credit_score: float = Field(..., description="الدرجة الائتمانية 0-100 (100 = أعلى جدارة)")
    default_probability: float = Field(..., description="احتمالية التعثر الافتراضية")
    risk_level: str = Field(..., description="تصنيف المخاطرة العام")
    recommendation: str = Field(..., description="قرار وتوصية محرك الائتمان")
    top_factors: List[FactorImpact] = Field(..., description="أهم عوامل مبررات التقييم (SHAP) بأسماء عربية")
    confidence: float = Field(..., description="مستوى دقة التنبؤ وثقة النموذج")


class GovernorateFairnessRow(BaseModel):
    governorate: str = Field(..., description="اسم المحافظة")
    count: int = Field(..., description="عدد التجار في العينة")
    approval_rate: float = Field(..., description="نسبة الموافقة (درجة ≥ 55)")
    avg_score: float = Field(..., description="متوسط الدرجة الائتمانية")
    actual_default_rate: float = Field(..., description="نسبة التعثّر الفعلية في البيانات")
