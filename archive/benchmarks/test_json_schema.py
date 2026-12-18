import json
import time
import requests

from pathlib import Path
from dotenv import dotenv_values

config = dotenv_values(".env")

key = config.get("API_KEY")
url = config.get("BASE_URL") or config.get("API_URL")

assert key and url

url = url.rstrip("/")

if not url.endswith("/chat/completions"):
    url += "/chat/completions"

schema = json.loads(
    Path("schemas/ocr_response_v1.json")
    .read_text(encoding="utf-8")
)

prompt = Path(
    "prompts/ocr_correction_v7.txt"
).read_text(encoding="utf-8")

sample = {
    "pages": [
        {
            "page": 1,
            "text": (
                "1.1. Илмий тадкикотлар\n\n"
                "Узбекистонда илмий тадкикотлар "
                "мухим ахамиятга эга."
            )
        },
        {
            "page": 2,
            "text": (
                "Kvadrat tenglamaning diskriminanti "
                "D=b²-4ac formula orqali aniqlanadi."
            )
        }
    ]
}

payload = {
    "model": "qwen4-35b",
    "messages": [
        {
            "role": "system",
            "content": prompt
        },
        {
            "role": "user",
            "content": json.dumps(
                sample,
                ensure_ascii=False
            )
        }
    ],
    "temperature": 0.0,
    "max_tokens": 4096,
    "chat_template_kwargs": {
        "enable_thinking": False
    },
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "ocr_restoration",
            "strict": True,
            "schema": schema
        }
    }
}

started = time.perf_counter()

response = requests.post(
    url,
    headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json"
    },
    json=payload,
    timeout=180,
    allow_redirects=False
)

print("HTTP:", response.status_code)

if not response.ok:
    print("Server response:", response.text[:500])
    raise SystemExit(1)

result = response.json()
choice = result["choices"][0]

print("Finish reason:", choice["finish_reason"])
print("Usage:", result.get("usage"))

assert choice["finish_reason"] == "stop"

content = json.loads(
    choice["message"]["content"]
)

import jsonschema
jsonschema.validate(content, schema)

assert [p["page"] for p in content["pages"]] == [1, 2]

print(json.dumps(
    content,
    ensure_ascii=False,
    indent=2
))

print("Schema validation: PASS")
print("Page coverage: PASS")

print("Elapsed:", round(
    time.perf_counter() - started, 2
))

