"""
مولّد المحفظة الاصطناعية لـ Mithaq Scoring Engine.

تنويه شفافية (إلزامي للعرض أمام لجنة التحكيم):
- هذه البيانات اصطناعية بالكامل ومُعلنة كذلك صراحةً، وُلِّدت بقواعد سلوكية عادلة تحاكي
  إشارات JoMoPay (نشاط المحفظة) و eFAWATEERcom (انضباط الفواتير) و CliQ (شبكة الدفع)
  في السياق الأردني.
- السقف المعروف: البيانات الاصطناعية لا تُثبت قدرة تنبؤية واقعية ولا تعكس سلوك السوق الفعلي،
  بل تُثبت منهجية النموذج، عدالته، وقابليته للتفسير فقط.
- مسار الترقية الإنتاجي: استبدال هذا المولّد بالتكامل المباشر مع JOF APIs (Jordan Open Finance)
  لقراءة البيانات الحقيقية بعد موافقة العميل الصريحة.

كل ميزة تُولَّد ضمن نطاقها بتوزيعات واقعية، والميزات مترابطة منطقياً حول عامل كامن واحد
("صحة التاجر")، ثم يُولَّد الهدف بشكل سببي (causal) لضمان تفسيرات SHAP منطقية.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from src.data.loader import FEATURE_NAMES, ANALYTICAL_COLS, TARGET_COL

# القطاعات (سياق عمل عادل، غير ديموغرافي) وتأثيرها الطفيف على الخطر
SECTORS = ["retail", "services", "manufacturing", "agriculture", "food", "tech"]
SECTOR_RISK = {
    "retail": 0.00,
    "services": -0.15,      # خدمات: خطر أقل قليلاً
    "manufacturing": 0.05,
    "agriculture": 0.15,    # زراعة: خطر أعلى قليلاً
    "food": 0.00,
    "tech": -0.05,
}

# المحافظات الأردنية الـ 12 (حقل تحليلي فقط — لا يدخل في النموذج) مع أوزان تقريبية بحسب الكثافة
GOVERNORATES = [
    "Amman", "Irbid", "Zarqa", "Balqa", "Madaba", "Karak",
    "Tafilah", "Maan", "Aqaba", "Mafraq", "Jerash", "Ajloun",
]
GOV_WEIGHTS = np.array(
    [0.42, 0.18, 0.14, 0.05, 0.02, 0.035, 0.01, 0.015, 0.02, 0.055, 0.025, 0.018]
)
GOV_WEIGHTS = GOV_WEIGHTS / GOV_WEIGHTS.sum()

# مسار حفظ البيانات المُولَّدة (قابل للتكرار بالـ seed)
OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "mithaq_synthetic.csv"


def _zscore(x: np.ndarray) -> np.ndarray:
    """حساب الـ z-score لمتجه مستمر."""
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """الدالة اللوجستية sigmoid."""
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(base_logit: np.ndarray, target_rate: float = 0.30,
                         lo: float = -12.0, hi: float = 12.0, iters: int = 80) -> float:
    """
    معايرة الثابت (intercept) تلقائياً عبر البحث الثنائي بحيث تصبح نسبة الفئة الموجبة
    (التعثّر) قريبة من target_rate (الافتراضي 30%).
    """
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        rate = _sigmoid(base_logit + mid).mean()
        if rate > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def generate_synthetic_portfolio(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    توليد محفظة تجار أردنية اصطناعية قابلة للتكرار.

    Args:
        n: عدد التجار (الصفوف).
        seed: بذرة العشوائية لضمان قابلية التكرار.

    Returns:
        DataFrame بالميزات الـ 16 للنموذج + المحافظة (تحليلية) + الهدف default_risk.
    """
    rng = np.random.default_rng(seed)

    # العامل الكامن: "صحة التاجر" (أعلى = أكثر استقراراً وانضباطاً)
    health = rng.normal(0.0, 1.0, n)

    # ---------- eFAWATEERcom (انضباط الفواتير) ----------
    # نسبة الدفع في الموعد: توزيع Beta منحاز للأعلى + دفعة من صحة التاجر (الإشارة الذهبية)
    base_ontime = rng.beta(5, 2, n)
    bill_ontime_ratio = np.clip(base_ontime + 0.10 * health, 0.0, 1.0)
    # عدد الفواتير المدفوعة خلال 12 شهر: نشاط أعلى للتاجر الأنشط
    bills_lambda = np.clip(20 + 6 * health, 1, 60)
    bills_paid_12m = np.clip(rng.poisson(bills_lambda), 0, 60).astype(int)
    # متوسط أيام التأخر: مرتبط عكسياً بنسبة الدفع في الموعد
    avg_days_late = np.clip((1.0 - bill_ontime_ratio) * 42.0 + rng.normal(0, 3, n), 0.0, 60.0)

    # ---------- سياق العمل (عادل، غير ديموغرافي) ----------
    # الإيراد الشهري: توزيع log-normal، أعلى للتاجر الأصح
    monthly_revenue_jod = np.clip(
        rng.lognormal(np.log(3000) + 0.45 * health, 0.6), 200.0, 50000.0
    )
    requested_tenor_months = np.clip(np.round(rng.normal(24, 12, n)), 3, 60).astype(int)
    requested_amount_jod = np.clip(
        monthly_revenue_jod * rng.uniform(1.0, 6.0, n), 500.0, 100000.0
    )
    business_age_months = np.clip(
        np.round(40 + 28 * health + rng.normal(0, 22, n)), 1, 240
    ).astype(int)
    sector = rng.choice(SECTORS, size=n)

    # ---------- JoMoPay (نشاط المحفظة الرقمية) ----------
    wallet_age_months = np.clip(
        np.round(36 + 24 * health + rng.normal(0, 14, n)), 1, 120
    ).astype(int)
    # تذبذب الدخل (معامل الاختلاف): أقل للتاجر الأصح (إشارة استقرار)
    inflow_volatility = np.clip(0.70 - 0.30 * health + rng.normal(0, 0.15, n), 0.02, 2.0)
    avg_monthly_inflow_jod = np.clip(
        monthly_revenue_jod * rng.uniform(0.5, 1.2, n), 50.0, 20000.0
    )
    avg_monthly_outflow_jod = np.clip(
        avg_monthly_inflow_jod * rng.uniform(0.6, 1.05, n), 50.0, 20000.0
    )
    avg_wallet_balance_jod = np.clip(
        avg_monthly_inflow_jod * (0.25 + 0.15 * _sigmoid(health)) + rng.normal(0, 200, n),
        0.0, 15000.0,
    )

    # ---------- CliQ (شبكة الدفع) ----------
    cp_lambda = np.clip(14 + 11 * health, 1, 200)
    cliq_unique_counterparties = np.clip(rng.poisson(cp_lambda), 0, 200).astype(int)  # اتساع الثقة
    cliq_tx_count_3m = np.clip(
        np.round(cliq_unique_counterparties * rng.uniform(1.5, 4.0, n) + rng.poisson(8, n)),
        0, 500,
    ).astype(int)
    cliq_inflow_outflow_ratio = np.clip(1.0 + 0.20 * health + rng.normal(0, 0.4, n), 0.0, 5.0)

    # ---------- المحافظة (تحليلية فقط) ----------
    governorate = rng.choice(GOVERNORATES, size=n, p=GOV_WEIGHTS)

    # ---------- توليد الهدف بشكل سببي ----------
    debt_burden = requested_amount_jod / (monthly_revenue_jod * requested_tenor_months + 1.0)
    sector_effect = np.array([SECTOR_RISK[s] for s in sector])

    base_logit = (
        -1.4 * _zscore(bill_ontime_ratio)
        + 1.1 * _zscore(inflow_volatility)
        + 0.5 * _zscore(avg_days_late)
        - 0.6 * _zscore(np.log(wallet_age_months))
        - 0.5 * _zscore(np.log1p(cliq_unique_counterparties))
        - 0.4 * _zscore(np.log1p(business_age_months))
        + 0.9 * _zscore(debt_burden)
        + sector_effect
        + rng.normal(0, 0.5, n)
    )

    intercept = _calibrate_intercept(base_logit, target_rate=0.30)
    prob = _sigmoid(base_logit + intercept)
    default_risk = rng.binomial(1, prob).astype(int)

    data = {
        "wallet_age_months": wallet_age_months,
        "avg_monthly_inflow_jod": np.round(avg_monthly_inflow_jod, 2),
        "avg_monthly_outflow_jod": np.round(avg_monthly_outflow_jod, 2),
        "inflow_volatility": np.round(inflow_volatility, 4),
        "avg_wallet_balance_jod": np.round(avg_wallet_balance_jod, 2),
        "bills_paid_12m": bills_paid_12m,
        "bill_ontime_ratio": np.round(bill_ontime_ratio, 4),
        "avg_days_late": np.round(avg_days_late, 2),
        "cliq_tx_count_3m": cliq_tx_count_3m,
        "cliq_unique_counterparties": cliq_unique_counterparties,
        "cliq_inflow_outflow_ratio": np.round(cliq_inflow_outflow_ratio, 4),
        "business_age_months": business_age_months,
        "sector": sector,
        "monthly_revenue_jod": np.round(monthly_revenue_jod, 2),
        "requested_amount_jod": np.round(requested_amount_jod, 2),
        "requested_tenor_months": requested_tenor_months,
        "governorate": governorate,
        TARGET_COL: default_risk,
    }

    df = pd.DataFrame(data)
    # ترتيب الأعمدة وفق المخطط القياسي
    df = df[FEATURE_NAMES + ANALYTICAL_COLS + [TARGET_COL]]
    return df


def save_synthetic_portfolio(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """توليد المحفظة وحفظها في data/raw/mithaq_synthetic.csv."""
    df = generate_synthetic_portfolio(n=n, seed=seed)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    return df


if __name__ == "__main__":
    # إعادة توليد البيانات عبر سطر الأوامر: python -m src.data.synthetic
    df = save_synthetic_portfolio()
    rate = df[TARGET_COL].mean()
    print("=" * 60)
    print("  MITHAQ SYNTHETIC PORTFOLIO (بيانات اصطناعية مُعلنة بشفافية)")
    print("=" * 60)
    print(f"  الصفوف: {len(df)} | الأعمدة: {df.shape[1]}")
    print(f"  نسبة التعثّر (الفئة الموجبة): {rate:.3f}")
    print(f"  متوسط نسبة الدفع بالموعد — غير المتعثرين: "
          f"{df[df[TARGET_COL] == 0]['bill_ontime_ratio'].mean():.3f}")
    print(f"  متوسط نسبة الدفع بالموعد — المتعثرون:    "
          f"{df[df[TARGET_COL] == 1]['bill_ontime_ratio'].mean():.3f}")
    print(f"  ✅ حُفظت في: {OUTPUT_PATH}")
