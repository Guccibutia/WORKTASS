import os

LOCAL_MODEL_ENABLED = os.getenv("NAVIGATOR_ENABLE_OLLAMA") == "1"
MODEL = "qwen2.5:0.5b"
