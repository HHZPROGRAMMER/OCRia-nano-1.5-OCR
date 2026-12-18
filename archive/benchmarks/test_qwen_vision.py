import base64
import json
import time
import requests

from pathlib import Path
from dotenv import dotenv_values

config = dotenv_values(".env")

KEY = config.get("API_KEY")
URL = config.get("BASE_URL") or config.get("API_URL")

assert KEY and URL

URL = URL.rstrip("/")

if not URL.endswith("/chat/completions"):
    URL += "/chat/completions"

MODEL = "qwen4-35b"

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

SOURCE = (
    ROOT / "processed/source_verification_v1"
    / "7ad2b82e980d4027a9ca490fd3efa09ff86e3bc20f6f8f2841b7bd9ba1a4d86b"
)

IMAGE = SOURCE / "source_page.png"

OUTPUT = ROOT / "benchmark/qwen_vision_test"

OUTPUT.mkdir(parents=True, exist_ok=True)

assert IMAGE.is_file(), "Image not found"

image_base64 = base64.b64encode(
    IMAGE.read_bytes()
).decode("ascii")

ocr_text = (SOURCE / "ocr.txt").read_text(
    encoding="utf-8"
)

prompt = """
Restore the text from the supplied original PDF page.

Use the image as the primary source of evidence.
Use the OCR text only as supporting evidence.

Requirements:
- Preserve the original reading order.
- Correct OCR errors.
- Preserve Uzbek Latin and Cyrillic.
- Preserve poetry lines and stanza boundaries.
- Do not mix independent columns.
- Preserve headings and paragraphs.
- Preserve all facts, names and numerical values.
- Convert mathematical formulas to LaTeX.
- Convert tables to Markdown.
- Remove verified page-number artifacts.
- Never summarize or invent content.

Return the complete restored page text.
"""

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt + "\n\nOCR TEXT:\n" + ocr_text
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            "data:image/png;base64,"
                            + image_base64
                        )
                    }
                }
            ]
        }
    ],
    "temperature": 0.0,
    "max_tokens": 16384,
    "chat_template_kwargs": {
        "enable_thinking": False
    }
}

print("===== QWEN VISION TEST =====")
print("Model:", MODEL)
print("Image:", IMAGE.name)
print("Image size MB:", round(IMAGE.stat().st_size / 1024**2, 3))
print("OCR characters:", len(ocr_text))
print("Thinking: OFF")

started = time.perf_counter()

response = requests.post(
    URL,
    headers={
        "Authorization": f"Bearer {KEY}",
        "Content-Type": "application/json"
    },
    json=payload,
    timeout=(15, 300),
    allow_redirects=False
)

print("HTTP:", response.status_code)

if not response.ok:
    print("Error:", response.text[:500].replace(KEY, "[REDACTED]"))
    raise SystemExit(1)

data = response.json()

choice = data["choices"][0]

text = choice["message"].get("content") or ""

(OUTPUT / "raw_response.json").write_text(
    json.dumps(data, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

(OUTPUT / "restored_page_49.txt").write_text(
    text,
    encoding="utf-8"
)

print("Finish reason:", choice["finish_reason"])
print("Usage:", data.get("usage"))
print("Elapsed:", round(time.perf_counter() - started, 2))
print("Output characters:", len(text))

if choice["finish_reason"] != "stop" or not text.strip():
    raise SystemExit("Incomplete or empty generation")

print("\n===== RESTORED TEXT =====\n")
print(text)

print("\nOutput:", OUTPUT)
