"""
تحميل بيانات Mithaq الاصطناعية الأردنية (سلوكية وعادلة).

تعكس هذه البيانات أطروحة الشمول المالي عبر إشارات:
- JoMoPay        → نشاط المحفظة الرقمية
- eFAWATEERcom   → انضباط سداد الفواتير
- CliQ           → اتساع شبكة الدفع والثقة

تنويه: البيانات اصطناعية ومُعلنة كذلك (انظر src/data/synthetic.py).
في الإنتاج: تُستبدل بالتكامل مع JOF APIs (Jordan Open Finance) بعد موافقة العميل.

⚠️ لا تحتوي البيانات على أي ميزة ديموغرافية (جنس/جنسية/عمر) — بقرار تصميمي صارم.
"""
import pandas as pd
from pathlib import Path

# ميزات النموذج الـ 16 (12 سلوكية + 4 سياق عمل عادل)
FEATURE_NAMES = [
    # JoMoPay — نشاط المحفظة الرقمية
    "wallet_age_months",          # عمر المحفظة بالأشهر
    "avg_monthly_inflow_jod",     # متوسط التدفق الداخل الشهري (دينار)
    "avg_monthly_outflow_jod",    # متوسط التدفق الخارج الشهري (دينار)
    "inflow_volatility",          # تذبذب الدخل (معامل الاختلاف) — إشارة استقرار
    "avg_wallet_balance_jod",     # متوسط رصيد المحفظة (دينار)
    # eFAWATEERcom — انضباط الفواتير
    "bills_paid_12m",             # عدد الفواتير المدفوعة خلال 12 شهر
    "bill_ontime_ratio",          # نسبة دفع الفواتير في موعدها — الإشارة الذهبية
    "avg_days_late",              # متوسط أيام التأخر في السداد
    # CliQ — شبكة الدفع
    "cliq_tx_count_3m",           # عدد معاملات CliQ خلال 3 أشهر
    "cliq_unique_counterparties", # عدد أطراف التعامل الفريدة — اتساع الثقة
    "cliq_inflow_outflow_ratio",  # نسبة الوارد إلى الصادر عبر CliQ
    "business_age_months",        # عمر النشاط التجاري بالأشهر
    # سياق العمل (عادل، غير ديموغرافي)
    "sector",                     # القطاع (فئوي)
    "monthly_revenue_jod",        # الإيراد الشهري (دينار)
    "requested_amount_jod",       # المبلغ المطلوب (دينار)
    "requested_tenor_months",     # مدة السداد المطلوبة بالأشهر
]

# حقول تحليلية فقط (ليست مدخلات للنموذج — تُستخدم في لوحة العدالة)
ANALYTICAL_COLS = ["governorate"]

TARGET_COL = "default_risk"  # 0 = جيد, 1 = تعثّر

# مسار البيانات الاصطناعية المُولَّدة
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "mithaq_synthetic.csv"


def load_mithaq_data() -> pd.DataFrame:
    """
    تحميل بيانات Mithaq الاصطناعية. تُولَّد تلقائياً إن لم تكن موجودة.

    Returns:
        DataFrame بالميزات الـ 16 + المحافظة (تحليلية) + الهدف.
    """
    if not DATA_PATH.exists():
        # توليد تلقائي قابل للتكرار عند غياب الملف
        from src.data.synthetic import generate_synthetic_portfolio
        df = generate_synthetic_portfolio()
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        return df

    return pd.read_csv(DATA_PATH)
