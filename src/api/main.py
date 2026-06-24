import sys
# Remove global Microsoft Store packages from sys.path to prevent conflicts in virtual environment
sys.path = [p for p in sys.path if "local-packages" not in p]

import os
import time
import logging
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse, FileResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes.score import router as score_router

# إعداد المسجل الهيكلي الاحترافي للمصارف (Structured Financial Logger)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] [MITHAQ-ENGINE] %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("mithaq")

app = FastAPI(
    title="Mithaq Scoring Engine",
    description="""
    ## محرك التقييم الائتماني البديل للمشاريع الأردنية الصغيرة والمتوسطة

    **المشكلة:** 43% من المشاريع الصغيرة في الأردن محرومة من التمويل.

    **الحل:** نموذج ذكاء اصطناعي يحلل السلوك المالي الرقمي (JoMoPay / eFAWATEERcom / CliQ)
    بدلاً من الضمانات التقليدية، ودون أي ميزة ديموغرافية (جنس/جنسية/عمر).

    **التقنية:** LightGBM (معاير الاحتمالات) + SHAP Explainability + Jordan Open Finance Standards (JOF APIs)

    > Proof of Concept على بيانات أردنية اصطناعية مُعلنة بشفافية، جاهز للتكامل مع البنوك فور الحصول على ترخيص TPP.
    """,
    version="2.0.0",
    contact={
        "name": "Mithaq Team",
        "email": "team@mithaq.jo",
    },
)

# CORS للسماح للـ frontend بالوصول الكامل
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 1. وسيط قياس زمن الاستجابة والمسجل الهيكلي (Structured Request-Response Logging Middleware)
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()

    # معالجة الطلب
    response = await call_next(request)

    duration = (time.time() - start_time) * 1000
    logger.info(
        f"Method: {request.method} | Path: {request.url.path} | "
        f"Status: {response.status_code} | Latency: {duration:.2f}ms"
    )

    return response


# 2. معالج مخصص لأخطاء التحقق من المدخلات بصيغة RFC-7807 القياسية (Custom RFC-7807 Error Handling Middleware)
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = []
    for err in exc.errors():
        field = " -> ".join(map(str, err.get("loc", [])))
        msg = err.get("msg", "Error")
        errors.append({"field": field, "issue": msg})

    logger.warning(f"Validation failure on {request.url.path}: {errors}")

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "type": "https://mithaq.jo/errors/validation-error",
            "title": "خطأ في مدخلات التقييم الائتماني",
            "status": 422,
            "detail": "البيانات المرسلة غير متوافقة مع معايير المصرفية المفتوحة الأردنية (JOF API).",
            "instance": request.url.path,
            "invalid_parameters": errors
        }
    )


# 3. معالج مخصص لكافة الأخطاء غير المتوقعة بالخادم
@app.exception_handler(Exception)
async def universal_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled system panic on {request.url.path}: {str(exc)}")

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "type": "https://mithaq.jo/errors/internal-error",
            "title": "خطأ داخلي في نظام التقييم الائتماني",
            "status": 500,
            "detail": f"حدث خطأ غير متوقع أثناء معالجة الجدارة الائتمانية: {str(exc)}",
            "instance": request.url.path
        }
    )


# تضمين مسار التقييم الائتماني
app.include_router(score_router)


def _health_payload():
    return {
        "status": "operational",
        "model": "LightGBM v2.0 (Calibrated, Jordanian Synthetic Base)",
        "version": "2.0.0",
        "note": "Production-Ready Proof of Concept — Optimized for JOF Open Finance Standards"
    }


@app.get("/health", tags=["System"])
async def health_check():
    return _health_payload()


# نسخة تحت بادئة /api لتُوجَّه عبر بوابة Emergent إلى الخدمة الخلفية
@app.get("/api/health", tags=["System"])
async def health_check_api():
    return _health_payload()


# Serve index.html and frontend static files directly through FastAPI (للتشغيل المحلي عبر uvicorn)
current_dir = os.path.dirname(os.path.abspath(__file__))  # src/api/
root_dir = os.path.dirname(os.path.dirname(current_dir))  # Root directory
frontend_dir = os.path.join(root_dir, "frontend")


@app.get("/")
async def serve_frontend():
    return FileResponse(os.path.join(frontend_dir, "index.html"))
