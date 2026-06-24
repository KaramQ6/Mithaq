import sys
import os

# Remove global Microsoft Store packages from sys.path to prevent conflicts
sys.path = [p for p in sys.path if "local-packages" not in p]

# التأكد من أن جذر المستودع ضمن sys.path لاستيراد حزمة src في أي بيئة
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
