"""OpenAI-compatible server for the Qwen3-VL weights already on this machine."""

import base64
import io
import json
import os
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"


def model_path() -> str:
    root = Path(os.environ.get("HF_HOME", "/content/hf")) / "hub" / "models--Qwen--Qwen3-VL-8B-Instruct" / "snapshots"
    snaps = sorted(path for path in root.iterdir() if path.is_dir()) if root.is_dir() else []
    if not snaps:
        raise SystemExit(f"Qwen weights not found under {root}")
    return str(snaps[-1])

model = None
processor = None
_load_lock = threading.Lock()


def load_model():
    global model, processor
    if model is not None:
        return
    with _load_lock:
        if model is not None:
            return
        print("loading qwen", flush=True)
        snapshot = model_path()
        print("qwen snapshot", snapshot, flush=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            snapshot,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda").eval()
        processor = AutoProcessor.from_pretrained(snapshot)
        image_processor = getattr(processor, "image_processor", None)
        if image_processor is not None and hasattr(image_processor, "max_pixels"):
            image_processor.max_pixels = 1280 * 28 * 28
        print("READY", flush=True)


def _image_from_url(url: str) -> Image.Image:
    if url.startswith("data:"):
        url = url.split(",", 1)[1]
    raw = base64.b64decode(url)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _to_model_messages(messages):
    images = []
    converted = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            converted.append({"role": message.get("role", "user"), "content": content})
            continue
        parts = []
        for part in content or []:
            if isinstance(part, str):
                parts.append({"type": "text", "text": part})
                continue
            kind = part.get("type")
            if kind == "text":
                parts.append({"type": "text", "text": part.get("text", "")})
            elif kind == "image_url":
                image_url = part.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                image = _image_from_url(url)
                images.append(image)
                parts.append({"type": "image", "image": image})
        converted.append({"role": message.get("role", "user"), "content": parts})
    return converted, images


def answer(body: dict) -> str:
    load_model()
    messages, images = _to_model_messages(body.get("messages") or [])
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    processor_kwargs = {"text": [prompt], "return_tensors": "pt"}
    if images:
        processor_kwargs["images"] = images
    inputs = processor(**processor_kwargs)
    inputs = inputs.to(model.device)
    max_new = int(body.get("max_tokens") or 256)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    prompt_len = inputs["input_ids"].shape[-1]
    text = processor.batch_decode(output[:, prompt_len:], skip_special_tokens=True)[0]
    return text.strip()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("http", self.path, flush=True)

    def _send(self, code, payload):
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/health", "/v1/models"):
            self._send(200, {"data": [{"id": MODEL_NAME}]})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        size = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(size) or b"{}")
        try:
            text = answer(body)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print("gen error", type(exc).__name__, exc, flush=True)
            self._send(500, {"error": str(exc)})
            return
        self._send(200, {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "model": body.get("model") or MODEL_NAME,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
        })


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
