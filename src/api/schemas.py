"""
نماذج Pydantic للـ API مع التحقق الصارم من صحة البيانات (Pydantic Validators).
مصممة لتعكس ما سيأتي من JOF APIs الأردنية في المستقبل.
"""
from pydantic import BaseModel, Field, field_validator
from typing import List


class CreditApplicationInput(BaseModel):
    """
    بيانات طلب تقييم الجدارة الائتمانية.
    في البيئة الحقيقية: هذه البيانات تأتي من JOF APIs بعد موافقة العميل.
    """
    checking_account_status: str = Field(..., description="نشاط الحساب الجاري والتدفقات الرقمية")
    duration_months: int = Field(..., ge=1, le=120, description="مدة القرض بالأشهر")
    credit_history: str = Field(..., description="تاريخ الائتمان")
    purpose: str = Field(..., description="الغرض من القرض")
    credit_amount: int = Field(..., ge=100, description="مبلغ القرض المطلوب")
    savings_account: str = Field(..., description="سجل حساب التوفير eFAWATEERcom")
    employment_since: str = Field(..., description="سنوات العمل واستقرار الدخل")
    installment_rate: int = Field(..., ge=1, le=4, description="نسبة القسط من الدخل")
    personal_status_sex: str = Field(..., description="الحالة الاجتماعية والجنس للعميل")
    other_debtors: str = Field(..., description="ضامنون آخرون")
    residence_since: int = Field(..., ge=1, le=4, description="سنوات الإقامة في المقر الحالي")
    property: str = Field(..., description="الممتلكات والأصول الرديفة")
    age: int = Field(..., ge=18, le=100, description="عمر المتقدم بالسنوات")
    other_installment_plans: str = Field(..., description="خطط أقساط تمويلية أخرى")
    housing: str = Field(..., description="نوع السكن")
    existing_credits: int = Field(..., ge=0, description="عدد القروض والتسهيلات الحالية")
    job: str = Field(..., description="نوع ووظيفة العميل")
    dependents: int = Field(..., ge=0, description="عدد المعالين قانونياً")
    telephone: str = Field(..., description="هاتف مسجل ومؤكد")
    foreign_worker: str = Field(..., description="عامل أجنبي / مواطن")

    @field_validator("checking_account_status")
    @classmethod
    def validate_checking_status(cls, v: str) -> str:
        valid_codes = {"A11", "A12", "A13", "A14"}
        if v not in valid_codes:
            raise ValueError(f"Invalid checking account status code. Must be one of {valid_codes}")
        return v

    @field_validator("savings_account")
    @classmethod
    def validate_savings_account(cls, v: str) -> str:
        valid_codes = {"A61", "A62", "A63", "A64", "A65"}
        if v not in valid_codes:
            raise ValueError(f"Invalid savings account code. Must be one of {valid_codes}")
        return v

    @field_validator("employment_since")
    @classmethod
    def validate_employment_since(cls, v: str) -> str:
        valid_codes = {"A71", "A72", "A73", "A74", "A75"}
        if v not in valid_codes:
            raise ValueError(f"Invalid employment since code. Must be one of {valid_codes}")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "checking_account_status": "A11",
                "duration_months": 24,
                "credit_history": "A34",
                "purpose": "A43",
                "credit_amount": 5000,
                "savings_account": "A61",
                "employment_since": "A73",
                "installment_rate": 3,
                "personal_status_sex": "A93",
                "other_debtors": "A101",
                "residence_since": 2,
                "property": "A121",
                "age": 32,
                "other_installment_plans": "A143",
                "housing": "A152",
                "existing_credits": 1,
                "job": "A173",
                "dependents": 1,
                "telephone": "A191",
                "foreign_worker": "A201",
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
    top_factors: List[FactorImpact] = Field(..., description="أهم عوامل مبررات التقييم (SHAP)")
    confidence: float = Field(..., description="مستوى دقة التنبؤ وثقة النموذج")
