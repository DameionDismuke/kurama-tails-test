
import os

from google.adk.models.lite_llm import LiteLlm

PROVIDER = os.getenv("KURAMA_PROVIDER", "ollama")

GEMINI_MODEL = "gemini-flash-latest"
OLLAMA_MODEL = "qwen3:4b"

if PROVIDER == "ollama":

    MODEL = LiteLlm(
        model=f"ollama_chat/{OLLAMA_MODEL}"
    )

elif PROVIDER == "gemini":

    MODEL = GEMINI_MODEL

else:

    raise ValueError(
        f"Unsupported model provider: {PROVIDER}"
    )
