#!/usr/bin/env python3
"""Verify the deployed ZehnMind-26B V4.1 backend before any recovery request: identity, aliases sharing the
engine, live engine load, thinking-mode support and image input. Two tiny guarded probes only (counted as
model requests). Credentials are never printed or stored."""
import base64, io, json, re, sys, time
from pathlib import Path

sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import requests  # noqa: E402
from uzbek_corpus.config import load_api_config  # noqa: E402
from uzbek_corpus.inference_concurrency import inference_snapshot  # noqa: E402
from uzbek_corpus.model_guard import ALLOWED_MODEL, validate_outgoing_payload  # noqa: E402
from uzbek_corpus.qwen_client import get_session  # noqa: E402
import v2_common as C  # noqa: E402


def usage_event(kind, data, lat):
    u = data.get("usage") or {}
    det = u.get("completion_tokens_details") or {}
    return {"kind": kind, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": det.get("reasoning_tokens"), "latency": round(lat, 2), "served_model": data.get("model")}


def post(payload, kind, events):
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)
    api = load_api_config()
    t = time.time()
    r = get_session().post(api["chat_url"], json=payload, timeout=(15, 180), allow_redirects=False)
    lat = time.time() - t
    if r.status_code != 200:
        events.append({"kind": kind, "http": r.status_code, "latency": round(lat, 2)})
        return None, r.status_code, r.text[:300]
    d = r.json()
    events.append(usage_event(kind, d, lat))
    return d, 200, None


def main():
    api = load_api_config()
    hdr = {"Authorization": f"Bearer {api['api_key']}"}
    caps = {"model_id": ALLOWED_MODEL, "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    events = []
    # 1. identity and aliases
    m = requests.get(api["models_url"], headers=hdr, timeout=20).json()
    models = [{k: x.get(k) for k in ("id", "root", "max_model_len", "owned_by", "parent")} for x in m.get("data", [])]
    caps["served_models"] = models
    me = next((x for x in models if x["id"] == ALLOWED_MODEL), None)
    caps["identity_verified"] = me is not None
    caps["max_model_len"] = me and me.get("max_model_len")
    caps["aliases_sharing_engine"] = [x["id"] for x in models if me and x["id"] != ALLOWED_MODEL and x.get("root") == me.get("root")]
    # 2. engine load (vLLM Prometheus metrics, if exposed)
    base = api["models_url"].rsplit("/v1/", 1)[0]
    try:
        r = requests.get(base + "/metrics", headers=hdr, timeout=15)
        if r.status_code == 200 and "vllm" in r.text:
            def metric(name):
                vals = [float(v) for v in re.findall(rf"^{name}\{{[^}}]*\}} ([0-9.e+]+)$", r.text, re.M)]
                return sum(vals) if vals else None
            caps["engine_metrics"] = {"num_requests_running": metric("vllm:num_requests_running"),
                                      "num_requests_waiting": metric("vllm:num_requests_waiting"),
                                      "gpu_cache_usage_perc": metric("vllm:gpu_cache_usage_perc") or metric("vllm:kv_cache_usage_perc"),
                                      "model_names": sorted(set(re.findall(r'model_name="([^"]+)"', r.text)))}
        else:
            caps["engine_metrics"] = f"not exposed (HTTP {r.status_code})"
    except requests.RequestException as err:
        caps["engine_metrics"] = f"not reachable ({type(err).__name__})"
    caps["local_leases_in_use"] = inference_snapshot()
    # 3. thinking mode (bounded)
    p = {"model": ALLOWED_MODEL, "temperature": 0, "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": True},
         "messages": [{"role": "user", "content": "OCR: '220o S'. PDF text: '220° S'. Which is correct? Answer with the "
                                                  "correct string only."}]}
    d, code, err = post(p, "thinking_probe", events)
    if d:
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        rtok = ((d.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
        caps["explicit_thinking_supported"] = bool(rc) or bool(rtok) or "<think>" in content
        caps["reasoning_field"] = "reasoning_content" if msg.get("reasoning_content") else ("reasoning" if msg.get("reasoning") else ("inline <think>" if "<think>" in content else None))
        caps["reasoning_tokens_reported"] = rtok is not None
        caps["thinking_probe_answer"] = re.sub(r"<think>[\s\S]*?</think>", "", content).strip()[:40]
        caps["thinking_budget_control"] = "max_tokens bounds reasoning + answer (no separate budget parameter verified)"
    else:
        caps["explicit_thinking_supported"] = False
        caps["thinking_probe_error"] = f"HTTP {code}: {err}"
    # 4. image input
    try:
        import fitz
        doc = fitz.open()
        page = doc.new_page(width=220, height=90)
        page.insert_text((20, 55), "47 + 8", fontsize=30)
        png = page.get_pixmap(dpi=96).tobytes("png")
        b64 = base64.b64encode(png).decode()
        p = {"model": ALLOWED_MODEL, "temperature": 0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
             "messages": [{"role": "user", "content": [
                 {"type": "text", "text": "Transcribe exactly the text in the image. Output only the text."},
                 {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}]}
        d, code, err = post(p, "image_probe", events)
        if d:
            ans = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            caps["image_probe_answer"] = ans.strip()[:40]
            caps["image_input_supported"] = "47" in ans and "8" in ans
        else:
            caps["image_input_supported"] = False
            caps["image_probe_error"] = f"HTTP {code}: {err}"
    except Exception as e:
        caps["image_input_supported"] = False
        caps["image_probe_error"] = f"{type(e).__name__}: {e}"
    caps["probe_requests"] = events
    c = C.connect()
    c.execute("INSERT OR REPLACE INTO meta VALUES ('model_capabilities', ?)", (json.dumps(caps),))
    c.commit()
    (C.W / "audit" / "model_capabilities.json").write_text(json.dumps(caps, indent=1))
    print(json.dumps(caps, indent=1))


if __name__ == "__main__":
    main()
