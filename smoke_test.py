import os
import sys

print("Running smoke tests...")
try:
    from app import utils
    print("app.utils OK")
    from app import stt
    print("app.stt OK")
    from app import llm
    print("app.llm OK")
    from app import tts
    print("app.tts OK")
    from app import main
    print("app.main OK")
    print("All imports successful. Structure is sound.")
except Exception as e:
    print(f"Import failed: {e}")
    sys.exit(1)
