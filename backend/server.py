"""
جسر تشغيل Mithaq داخل بيئة Emergent.

يشغّل supervisor الأمر: uvicorn server:app --host 0.0.0.0 --port 8001
من داخل /app/backend. هذا الملف يضيف جذر المستودع إلى sys.path ثم يستورد تطبيق
FastAPI الفعلي من src.api.main دون تغيير بنية المشروع الأصلية.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # /app
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.main import app  # noqa: E402,F401
