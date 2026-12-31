import os

MODEL = os.getenv("LOCAL_MODEL", "llama3.2:1b")
HOST = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
if "cloud" in MODEL.lower():
    raise ValueError("Choose a local Ollama model.")
OPTIONS = {"model": MODEL, "base_url": HOST, "client_kwargs": {"timeout": 120.0}}
