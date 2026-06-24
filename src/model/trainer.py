"""
تدريب LightGBM لـ Mithaq Scoring Engine.

اختيار LightGBM على XGBoost وRandomForest:
- أسرع بـ 10x على البيانات الجدولية
- يتعامل مع القيم الناقصة تلقائياً
- أداء أفضل على البيانات غير المتوازنة (كالبيانات الائتمانية)
- يدعم SHAP explainability بشكل أصلي

يُحسب scale_pos_weight ديناميكياً (n_good / n_bad) ليطابق توازن الفئات الفعلي
للبيانات الأردنية الاصطناعية (نسبة تعثّر ≈ 30%).
"""
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss, classification_report, precision_recall_curve, auc

# حساب المسارات المطلقة بشكل ديناميكي لتجنب المشاكل في بيئات التشغيل المختلفة
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "mithaq_lgbm.pkl"
METRICS_PATH = BASE_DIR / "artifacts" / "training_metrics.txt"

# هايبربارامترز مُعدّلة لبيانات ائتمانية غير متوازنة (scale_pos_weight يُحسب ديناميكياً عند التدريب)
LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def calculate_ks_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    حساب إحصائية كولموجوروف-سميرنوف (KS Statistic).
    هو المقياس الذهبي المستخدم في البنوك لقياس قدرة النموذج على الفصل بين العملاء الجيدين والمتعثرين.
    """
    df = pd.DataFrame({"y_true": y_true, "y_proba": y_proba})
    df = df.sort_values(by="y_proba", ascending=False)

    # حساب النسب التراكمية
    total_goods = (df["y_true"] == 0).sum()
    total_bads = (df["y_true"] == 1).sum()

    df["cum_goods"] = (df["y_true"] == 0).cumsum() / total_goods
    df["cum_bads"] = (df["y_true"] == 1).cumsum() / total_bads

    # KS هي أقصى فرق مطلق بين المنحنيين التراكميين
    ks = (df["cum_bads"] - df["cum_goods"]).abs().max()
    return float(ks)


def train_model(X: pd.DataFrame, y: pd.Series) -> CalibratedClassifierCV:
    """
    تدريب نموذج LightGBM مع معايرة الاحتمالات (Probability Calibration) وحفظه.

    Returns:
        النموذج المعاير المدرب.
    """
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # حساب scale_pos_weight ديناميكياً = عدد الجيدين / عدد المتعثرين (لمطابقة توازن الفئات)
    n_good = int((y_train == 0).sum())
    n_bad = int((y_train == 1).sum())
    scale_pos_weight = round(n_good / max(n_bad, 1), 4)
    params = {**LGBM_PARAMS, "scale_pos_weight": scale_pos_weight}

    # 1. تدريب النموذج الأساسي
    base_model = LGBMClassifier(**params)
    base_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
    )

    # 2. معايرة الاحتمالات باستخدام Isotonic Regression (تحسين الدقة الاحتمالية للقرارات المصرفية)
    calibrated_model = CalibratedClassifierCV(estimator=base_model, method="isotonic", cv="prefit")
    calibrated_model.fit(X_test, y_test)

    # 3. تقييم دقيق عبر مقاييس التقييم المصرفية الفائقة
    y_proba = calibrated_model.predict_proba(X_test)[:, 1]
    auc_roc = roc_auc_score(y_test, y_proba)

    # حساب PR-AUC (أفضل للمجموعات غير المتوازنة)
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    auc_pr = auc(recall, precision)

    # حساب Brier Score (لقياس جودة المعايرة)
    brier = brier_score_loss(y_test, y_proba)

    # حساب إحصائية KS
    ks_stat = calculate_ks_statistic(y_test.to_numpy(), y_proba)

    # حفظ النموذج المعاير
    joblib.dump(calibrated_model, MODEL_PATH)

    # حفظ التقرير التفصيلي
    report = classification_report(y_test, calibrated_model.predict(X_test))
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write("        MITHAQ CREDIT MODEL PERFORMANCE REPORT    \n")
        f.write("        (Jordanian Synthetic Behavioral Base)     \n")
        f.write("==================================================\n")
        f.write(f"AUC-ROC Score         : {auc_roc:.4f} (معيار الفصل العام)\n")
        f.write(f"PR-AUC Score          : {auc_pr:.4f} (معيار الفصل غير المتوازن)\n")
        f.write(f"Kolmogorov-Smirnov    : {ks_stat:.4f} (المقياس البنكي الذهبي - KS)\n")
        f.write(f"Brier Calibration Loss: {brier:.4f} (دقة المعايرة الاحتمالية)\n")
        f.write(f"scale_pos_weight      : {scale_pos_weight} (n_good/n_bad = {n_good}/{n_bad})\n")
        f.write("--------------------------------------------------\n\n")
        f.write(report)

    print(f"✅ Model trained & calibrated | AUC: {auc_roc:.4f} | KS: {ks_stat:.4f} "
          f"| scale_pos_weight: {scale_pos_weight} | Saved to {MODEL_PATH}")
    return calibrated_model


def load_trained_model() -> CalibratedClassifierCV:
    """تحميل النموذج المحفوظ المعاير."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train_model() first."
        )
    return joblib.load(MODEL_PATH)
