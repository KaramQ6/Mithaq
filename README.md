# ⚡ Mithaq — Alternative AI Credit Scoring Engine

> محرك تقييم ائتماني بديل للمشاريع الأردنية الصغيرة والمتوسطة (MSMEs)
> **AI Expo Jordan 2026** | IEEE CIS — University of Jordan

---

## 🎯 المشكلة
تحرم الشروط المصرفية التقليدية والضمانات العينية أكثر من **43%** من المشاريع الصغيرة والمتوسطة في الأردن من الحصول على التمويل اللازم للتوسع والاستمرار، لا سيما الشركات الناشئة ورواد الأعمال الشباب والنساء في المحافظات.

## 💡 الحل
بناء محرك جدارة ائتمانية بديل يعتمد على **الذكاء الاصطناعي** لتحليل سلوك الدفع الرقمي بدلاً من الضمانات التقليدية:
- تحليل تدفقات محافظ الدفع الرقمي ونشاطها (JoMoPay).
- الالتزام وسجل الادخار من خلال مدفوعات فواتير eFAWATEERcom.
- السلوك التاريخي للمدفوعات الرقمية الفورية (CliQ).

> ⚖️ **العدالة أولاً:** النموذج لا يستخدم أي ميزة ديموغرافية (جنس/جنسية/عمر) إطلاقاً. القرار
> يُبنى على السلوك المالي وحده، وتُثبت لوحة العدالة (`/api/v1/fairness`) أن نِسب الموافقة عبر
> المحافظات الأردنية الـ 12 لا ترتبط بمكان الإقامة. وكل قرار مُفسَّر عبر **SHAP** بأسماء عربية.

## 🏗️ معمارية النظام
```
JOF APIs (Jordan Open Finance Standards)
         ↓
Feature Engineering Pipeline
         ↓
LightGBM + SHAP Explainability
         ↓
FastAPI Backend ──→ Interactive Glassmorphic Dashboard
```

---

## 🚀 التشغيل السريع للمشروع

### 1. إعداد البيئة وتثبيت الحزم
```bash
# إنشاء وتفعيل البيئة الافتراضية المعزولة
python -m venv venv
.\venv\Scripts\activate

# تثبيت الحزم المطلوبة محلياً
$env:PYTHONPATH=""; .\venv\Scripts\pip install -r requirements.txt
```

### 2. تشغيل الاختبارات للتأكد من السلامة الهيكلية
```bash
$env:PYTHONPATH=""; .\venv\Scripts\python -m pytest tests/ -v
```

### 3. توليد البيانات الأردنية الاصطناعية وتدريب النموذج
البيانات تُولَّد تلقائياً عند أول تحميل، أو يدوياً عبر:
```bash
# توليد المحفظة الاصطناعية (data/raw/mithaq_synthetic.csv)
$env:PYTHONPATH=""; .\venv\Scripts\python -m src.data.synthetic

# تدريب النموذج المعاير وحفظه + تقرير المقاييس
$env:PYTHONPATH=""; .\venv\Scripts\python -c "
from src.data.loader import load_mithaq_data
from src.data.features import build_features
from src.model.trainer import train_model
X, y = build_features(load_mithaq_data())
train_model(X, y)
"
```

### 4. تشغيل خادم FastAPI
```bash
$env:PYTHONPATH=""; .\venv\Scripts\python -m uvicorn src.api.main:app --reload --port 8000
```
- وثائق الـ API التفاعلية: `http://localhost:8000/docs`
- التقييم الائتماني: `POST /api/v1/score`
- لوحة العدالة حسب المحافظة: `GET /api/v1/fairness`

### 5. استعراض لوحة التحكم التفاعلية
الواجهة تُخدَم تلقائياً عبر uvicorn — افتح `http://localhost:8000/` في المتصفح.
> تتضمن: نموذج إدخال سلوكي، تفسير SHAP بصري، **محاكي «ماذا لو» الفوري**، ولوحة العدالة.
> (نداءات `/api` نسبية، فتعمل محلياً وعبر بوابة Emergent دون تعديل.)

---

## 📊 أداء ومواصفات النموذج

| المقياس | القيمة |
|---|---|
| الخوارزمية الأساسية | LightGBM Classifier (معاير الاحتمالات Isotonic) |
| دقة التفسير وقابلية الفهم | SHAP (Tree Explainer) بأسماء عربية |
| المساحة تحت المنحنى (AUC-ROC) | **0.94** |
| إحصائية كولموجوروف-سميرنوف (KS) | **0.74** |
| توازن الفئات | `scale_pos_weight` يُحسب ديناميكياً (نسبة تعثّر ≈ 30%) |
| الميزات | **16 ميزة سلوكية عادلة** (JoMoPay · eFAWATEERcom · CliQ · سياق العمل) — صفر ميزات ديموغرافية |
| بيانات إثبات المنهجية | محفظة أردنية اصطناعية مُعلنة بشفافية (5000 تاجر، هدف سببي) — قابلة للاستبدال بـ JOF APIs |

---

## 👥 فريق عمل ميثاق
- **IEEE CIS — University of Jordan**

---
> [!NOTE]
> هذا المشروع عبارة عن **نموذج إثبات مفهوم (Proof of Concept)** مخصص للعرض في المعرض. الهيكل والمسارات مصممة بالكامل للتكامل المباشر مع واجهات **Jordan Open Finance (JOF) APIs** فور توفر تراخيص مزودي الخدمة (TPP) من البنك المركزي الأردني.
