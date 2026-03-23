from __future__ import annotations

import base64
import os
import re
import socket
import subprocess
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from .. import config
from ..caption_defaults import DEFAULT_TRAINING_TAG_USER_PROMPT
from ..schemas import AutoCaptionRequest
from ..storage import load_settings


_LLAMA_SERVER_CANDIDATES = (
    "llama-server.exe",
    "bin/llama-server.exe",
    "build/bin/llama-server.exe",
    "build/bin/Release/llama-server.exe",
    "build/Release/llama-server.exe",
)


def is_gguf_model_path(model_reference: str) -> bool:
    path = Path(model_reference)
    return path.is_file() and path.suffix.lower() == ".gguf"


def find_llama_server_path() -> Path | None:
    settings = load_settings()
    root = Path(settings.llama_cpp_root)

    for relative in _LLAMA_SERVER_CANDIDATES:
        candidate = root / relative
        if candidate.exists():
            return candidate.resolve()

    if root.exists():
        matches = sorted(root.rglob("llama-server.exe"), key=lambda path: (len(path.parts), str(path).lower()))
        if matches:
            return matches[0].resolve()

    return None


def resolve_mmproj_path(model_path: Path) -> Path | None:
    candidates = [
        path
        for path in model_path.parent.glob("*.gguf")
        if path.is_file() and path != model_path and "mmproj" in path.name.lower()
    ]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0].resolve()

    model_name = model_path.stem.lower()
    normalized_model_name = re.sub(r"[-_.](q\d|iq\d|f16|f32|bf16|q8_0|q\d_k_[msl]|q\d_k|xs|s|m|l)$", "", model_name)

    def score(candidate: Path) -> tuple[int, str]:
        name = candidate.stem.lower()
        value = 0
        if name == f"mmproj-{model_name}":
            value += 100
        if model_name and model_name in name:
            value += 60
        if normalized_model_name and normalized_model_name in name:
            value += 40
        if "f16" in name:
            value += 12
        if "f32" in name:
            value += 10
        if "q8_0" in name:
            value += 8
        return (value, name)

    return max(candidates, key=score).resolve()


def encode_image_as_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text.strip())
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


class LlamaCppCaptionServer:
    def __init__(self, model_path: Path, mmproj_path: Path, request: AutoCaptionRequest) -> None:
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.request = request
        self.server_path = find_llama_server_path()
        self.port = _find_free_port()
        self.process: subprocess.Popen[str] | None = None
        self.log_path: Path | None = None
        self._log_handle = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        if self.server_path is None:
            raise ValueError("llama-server.exe was not found. Run scripts/bootstrap-local-runtime.ps1 first.")

        settings = load_settings()
        log_dir = config.LOGS_ROOT / "llama_cpp"
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = log_dir / f"caption_{self.model_path.stem}_{timestamp}.log"

        command = [
            str(self.server_path),
            "-m",
            str(self.model_path),
            "--mmproj",
            str(self.mmproj_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--ctx-size",
            "8192",
            "--flash-attn",
            "off" if self.request.use_cpu else "auto",
        ]
        if self.request.use_cpu:
            command.extend(["--gpu-layers", "0", "--no-mmproj-offload"])
        else:
            command.extend(["--gpu-layers", "auto"])

        env = os.environ.copy()
        env.setdefault("HF_HOME", settings.huggingface_cache_root)
        env.setdefault("TRANSFORMERS_CACHE", settings.huggingface_cache_root)
        env.setdefault("LLAMA_CACHE", str(config.LLAMA_CACHE_ROOT))

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        log_handle = self.log_path.open("w", encoding="utf-8")
        try:
            self._log_handle = log_handle
            self.process = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                cwd=str(self.server_path.parent),
                env=env,
                text=True,
                creationflags=creationflags,
            )
        except Exception:
            log_handle.close()
            raise

        self._wait_until_ready()

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited before it became ready. See log: {self.log_path}"
                )

            try:
                with httpx.Client(timeout=2.0) as client:
                    for path in ("/health", "/v1/models", "/"):
                        response = client.get(f"{self.base_url}{path}")
                        if response.status_code < 500:
                            return
            except Exception:
                pass

            time.sleep(1)

        raise RuntimeError(f"Timed out waiting for llama-server to start. See log: {self.log_path}")

    def stop(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.process = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def caption_image(self, image: Image.Image) -> str:
        user_prompt = self.request.user_prompt.strip() or DEFAULT_TRAINING_TAG_USER_PROMPT
        messages: list[dict[str, Any]] = []
        if self.request.system_prompt.strip():
            messages.append({"role": "system", "content": self.request.system_prompt.strip()})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": encode_image_as_data_url(image),
                        },
                    },
                    {
                        "type": "text",
                        "text": user_prompt,
                    },
                ],
            }
        )

        payload: dict[str, Any] = {
            "model": self.model_path.stem,
            "messages": messages,
            "stream": False,
        }
        if self.request.max_new_tokens > 0:
            payload["max_tokens"] = self.request.max_new_tokens
        payload["temperature"] = self.request.temperature
        if self.request.top_p > 0:
            payload["top_p"] = self.request.top_p

        timeout = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=60.0)
        with httpx.Client(timeout=timeout) as client:
            response = client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            response.raise_for_status()
            payload = response.json()

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"llama.cpp returned an unexpected response: {payload}")

        message = choices[0].get("message", {})
        content = _extract_message_text(message.get("content"))
        if not content:
            raise RuntimeError(f"llama.cpp returned an empty caption: {payload}")
        return content
