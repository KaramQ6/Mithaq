import sys
import os

# Remove global Microsoft Store packages from sys.path to prevent conflicts in virtual environment
sys.path = [p for p in sys.path if "local-packages" not in p]
