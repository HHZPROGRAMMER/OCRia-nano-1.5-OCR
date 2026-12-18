import json
import time
import requests

from pathlib import Path
from dotenv import dotenv_values

config = dotenv_values(".env")

API_KEY = config.get("API_KEY")
BASE_URL = config.get("BASE_URL") or config.get("API_URL")

assert API_KEY and BASE_URL

BASE_URL = BASE_URL.rstrip("/")

if not BASE_URL.endswith("/chat/completions"):
    BASE_URL += "/chat/completions"

MODEL = "qwen4-35b"

OUTPUT = Path(
    "/mnt/external_ssd/OCR_llama_index/"
    "benchmark/targeted_thinking_v2"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = r"""
You are a conservative Uzbek OCR restoration expert.

Analyze only the supplied corrupted segment.

Use the surrounding context to restore OCR errors.

Correct:
- Uzbek Cyrillic character confusions.
- Missing or substituted letters.
- Broken Unicode.
- Mojibake.
- Broken words.
- Mathematical notation.
- Accidental mixed scripts.

Preserve original meaning, names, numbers and facts.

Do not rewrite or summarize.
Do not invent missing information.
Keep internal reasoning focused on the detected error.

If reliable correction is impossible, preserve the
original segment and request appropriate recovery.


MANDATORY OUTPUT NORMALIZATION:

1. Restore Uzbek-specific Cyrillic characters:
   Қ қ, Ҳ ҳ, Ғ ғ, Ў ў.

2. Check every Uzbek word for incorrectly recognized
   Russian Cyrillic characters.

3. Use these Unicode characters:
   U+02BB for Uzbek Oʻ and Gʻ letters.
   U+02BC for the Uzbek tutuq sign.

4. Convert mathematical expressions to LaTeX,
   even when the original expression is mathematically correct.

5. Use $...$ for inline mathematics.
   Use $$...$$ for display mathematics.

6. Verify that all required corrections have been applied.

Examples:
Узбекистонда -> Ўзбекистонда
Хакикат -> Ҳақиқат
тадкикот -> тадқиқот
O'zbekiston -> Oʻzbekiston
ta'lim -> taʼlim
D=b²-4ac -> $D=b^{2}-4ac$

Do not blindly replace characters.
Preserve valid Russian and multilingual content.
Do not invent missing information.


Return only valid JSON:

{
    "corrected_text": "...",
    "status": "CLEAN or CORRECTED or NEEDS_IMAGE_REVIEW",
    "error_categories": []
}
"""

SAMPLES = [
    {
        "category": "cyrillic",
        "text": (
            "Узбекистонда илмий тадкикотлар "
            "мухим ахамиятга эга."
        ),
        "context": "Илмий тадқиқотлар ҳақидаги матн."
    },
    {
        "category": "unicode",
        "text": "O\uFFFDzbekiston Respublikasining ta'lim tizimi.",
        "context": "O'zbekistondagi ta'lim haqida."
    },
    {
        "category": "mathematics",
        "text": "Diskriminant D=b²-4ac formula orqali topiladi.",
        "context": "Kvadrat tenglama."
    }
]

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

for sample in SAMPLES:

    for thinking in [False, True]:

        print("\n" + "=" * 60)
        print("Category:", sample["category"])
        print("Thinking:", thinking)

        payload = {
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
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
            "response_format": {
                "type": "json_object"
            },
            "chat_template_kwargs": {
                "enable_thinking": thinking
            }
        }

        started = time.perf_counter()

        try:
            response = requests.post(
                BASE_URL,
                headers=headers,
                json=payload,
                timeout=180,
                allow_redirects=False
            )

            response.raise_for_status()

            result = response.json()
            choice = result["choices"][0]

            content = choice["message"].get("content") or ""

            usage = result.get("usage") or {}
            details = usage.get(
                "completion_tokens_details"
            ) or {}

            elapsed = round(
                time.perf_counter() - started, 2
            )

            print("Original:", sample["text"])
            print("Finish reason:", choice["finish_reason"])
            print("Completion tokens:",
                  usage.get("completion_tokens"))
            print("Reasoning tokens:",
                  details.get("reasoning_tokens"))
            print("Elapsed:", elapsed)

            report = {
                "input": sample,
                "thinking": thinking,
                "raw_output": content,
                "usage": usage,
                "elapsed": elapsed,
                "finish_reason": choice["finish_reason"]
            }

            try:

                assert choice["finish_reason"] == "stop"

                parsed = json.loads(content)

                assert isinstance(
                    parsed["corrected_text"], str
                )

                assert parsed["corrected_text"].strip()

                assert parsed["status"] in {
                    "CLEAN",
                    "CORRECTED",
                    "NEEDS_IMAGE_REVIEW"
                }

                assert isinstance(
                    parsed["error_categories"], list
                )

                report["validation"] = "PASS"

                print("Corrected:", parsed["corrected_text"])
                print("Status:", parsed["status"])
                print("Validation: PASS")

            except Exception as error:

                report["validation"] = "FAIL"
                report["error_type"] = type(error).__name__

                print("Validation: FAIL")

            path = OUTPUT / (
                f"{sample['category']}_thinking_{thinking}.json"
            )

            path.write_text(
                json.dumps(
                    report,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )

        except requests.RequestException as error:

            print("Request failed:", type(error).__name__)

print("\nResults:", OUTPUT)
