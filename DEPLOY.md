# 🚀 دليل نشر Mithaq (Vercel للفرونت + Render للباكند)

المعمارية: واجهة ثابتة على **Vercel** تنادي باكند **FastAPI + LightGBM + SHAP** على **Render**.
الاثنان مجانيان. CORS مفعّل مسبقاً (يسمح لأي أصل).

---

## 0) تحضير: ارفع المشروع لـ GitHub
```bash
git checkout -b deploy            # فرع نشر (تجنّباً للعمل المباشر على main)
git add -A
git commit -m "chore: deploy config (Render + Vercel)"
git push -u origin deploy
```
> تأكد أن `models/mithaq_lgbm.pkl` مرفوع (النموذج المُدرَّب) — الباكند يحتاجه.

---

## 1) الباكند على Render

1. ادخل [render.com](https://render.com) → **New** → **Blueprint**.
2. اربط مستودع `KaramQ6/Mithaq` → Render يقرأ `render.yaml` تلقائياً.
3. اضغط **Apply** → ينشئ خدمة `mithaq-api` ويبني (~3–5 دقائق أول مرة).
4. انسخ رابط الخدمة، مثل: `https://mithaq-api.onrender.com`
5. تحقّق: افتح `https://<your-app>.onrender.com/health` → لازم يرجّع `{"status":"operational",...}`
   ووثائق الـ API على `/docs`.

> ⚠️ **الخطة المجانية تنام بعد ~15 دقيقة خمول**؛ أول طلب بعدها يأخذ ~50 ثانية (Cold Start).
> قبل العرض أمام اللجنة بدقيقة: افتح `/health` لإيقاظ الخادم.

---

## 2) اضبط رابط الباكند في الواجهة

لو اسم خدمتك على Render **ليس** `mithaq-api`، عدّل السطر في
[frontend/index.html](frontend/index.html) (قرب أعلى الـ `<script>`):
```js
const RENDER_API = "https://mithaq-api.onrender.com"; // ← ضع رابطك الفعلي
```
ثم:
```bash
git add frontend/index.html && git commit -m "chore: set Render API URL" && git push
```

---

## 3) الفرونتإند على Vercel

1. ادخل [vercel.com](https://vercel.com) → **Add New** → **Project** → استورد `KaramQ6/Mithaq`.
2. في إعدادات الاستيراد:
   - **Root Directory:** اضغط *Edit* واختر مجلد `frontend` ✅ (مهم جداً)
   - **Framework Preset:** `Other`
   - **Build Command:** اتركه فارغاً (موقع ثابت، بلا بناء)
3. اضغط **Deploy** → خلال ثوانٍ يعطيك رابطاً مثل `https://mithaq.vercel.app`.

---

## 4) التحقق النهائي
افتح رابط Vercel → الواجهة تُحمّل، وتنادي باكند Render تلقائياً:
- زر «تاجر سليم» → درجة + تفسير SHAP عربي.
- محرّك «ماذا لو» يعيد الحساب لحظياً.
- لوحة العدالة تتعبّأ.

> لو ظهر خطأ شبكة: غالباً الباكند نائم (Cold Start) — افتح `/health` وانتظر، ثم أعد المحاولة.

---

## ملخص الروابط بعد النشر
| المكوّن | المنصة | الرابط |
|---|---|---|
| الواجهة | Vercel | `https://<project>.vercel.app` |
| الـ API | Render | `https://<app>.onrender.com` |
| توثيق API | Render | `https://<app>.onrender.com/docs` |
