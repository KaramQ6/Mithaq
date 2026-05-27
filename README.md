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

### 3. تدريب النموذج وتوليد التقارير
يتم تدريب النموذج تلقائياً عند تشغيل اختبارات الجدارة، أو يدوياً عبر:
```bash
$env:PYTHONPATH=""; .\venv\Scripts\python -c "
from src.data.loader import load_german_credit
from src.data.features import build_features
from src.model.trainer import train_model
df = load_german_credit()
X, y = build_features(df)
train_model(X, y)
"
```

### 4. تشغيل خادم FastAPI
```bash
$env:PYTHONPATH=""; .\venv\Scripts\python -m uvicorn src.api.main:app --reload --port 8000
```
- يمكنك استعراض وثائق الـ API التفاعلية على: `http://localhost:8000/docs`

### 5. استعراض لوحة التحكم التفاعلية
افتح الملف التالي مباشرة في أي متصفح ويب:
`frontend/index.html`

---

## 📊 أداء ومواصفات النموذج

| المقياس | القيمة |
|---|---|
| الخوارزمية الأساسية | LightGBM Classifier |
| دقة التفسير وقابلية الفهم | SHAP (Tree Explainer) |
| متوسط دقة تصنيف المساحة تحت المنحنى (AUC-ROC) | **0.78+** |
| توازن الفئات | مُعالج ديناميكياً عبر `scale_pos_weight` لتعديل نسبة (70/30) |
| بيانات إثبات المنهجية (Proxy Data) | German Credit Dataset (1000 عينة، 20 ميزة) |

---

## 👥 فريق عمل ميثاق
- **IEEE CIS — University of Jordan**

---
> [!NOTE]
> هذا المشروع عبارة عن **نموذج إثبات مفهوم (Proof of Concept)** مخصص للعرض في المعرض. الهيكل والمسارات مصممة بالكامل للتكامل المباشر مع واجهات **Jordan Open Finance (JOF) APIs** فور توفر تراخيص مزودي الخدمة (TPP) من البنك المركزي الأردني.
