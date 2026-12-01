"""Zero-dependency OpenAI-compatible API client with automatic primary/backup failover."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_dotenv(env_path: Path) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if not env_path.exists():
        return env
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        env[k] = v
        os.environ.setdefault(k, v)
    return env


def strip_think_tags(text: str) -> Tuple[str, str]:
    """Split optional <think>...</think> block from visible response."""
    if "<think>" in text and "</think>" in text:
        start = text.find("<think>")
        end = text.find("</think>") + len("</think>")
        thinking = text[start + len("<think>") : end - len("</think>")].strip()
        visible = (text[:start] + text[end:]).strip()
        return visible, thinking
    return text.strip(), ""


def chat_completion(
    model_id: str,
    messages: List[Dict[str, str]],
    api_key: str,
    base_urls: List[str],
    temperature: float = 0.7,
    max_tokens: int = 1024,
    timeout: int = 120,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Call an OpenAI-compatible /chat/completions endpoint with retry + failover."""
    last_err: Optional[str] = None
    for attempt in range(max_retries):
        for base_url in base_urls:
            url = base_url.rstrip("/") + "/chat/completions"
            payload: Dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "ContrariAI-Research/1.0",
                },
                method="POST",
            )
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    body = json.loads(raw)
                    choice = body["choices"][0]
                    msg = choice.get("message", {})
                    raw_content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or ""
                    visible, inline_think = strip_think_tags(raw_content)
                    if inline_think and not reasoning:
                        reasoning = inline_think
                    return {
                        "ok": True,
                        "base_url": base_url,
                        "model_requested": model_id,
                        "model_returned": body.get("model", model_id),
                        "content": visible,
                        "raw_content": raw_content,
                        "reasoning_content": reasoning,
                        "finish_reason": choice.get("finish_reason"),
                        "usage": body.get("usage", {}),
                        "latency_sec": round(time.time() - t0, 2),
                    }
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                # Handle models that reject `max_tokens` or `temperature`
                if e.code == 400 and ("max_completion_tokens" in err_body or "temperature" in err_body):
                    try:
                        alt_payload = {
                            "model": model_id,
                            "messages": messages,
                            "max_completion_tokens": max_tokens,
                        }
                        req2 = urllib.request.Request(
                            url,
                            data=json.dumps(alt_payload).encode("utf-8"),
                            headers={
                                "Content-Type": "application/json",
                                "Authorization": f"Bearer {api_key}",
                                "User-Agent": "ContrariAI-Research/1.0",
                            },
                            method="POST",
                        )
                        with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                            body = json.loads(resp2.read().decode("utf-8"))
                            choice = body["choices"][0]
                            msg = choice.get("message", {})
                            raw_content = msg.get("content") or ""
                            reasoning = msg.get("reasoning_content") or ""
                            visible, inline_think = strip_think_tags(raw_content)
                            if inline_think and not reasoning:
                                reasoning = inline_think
                            return {
                                "ok": True,
                                "base_url": base_url,
                                "model_requested": model_id,
                                "model_returned": body.get("model", model_id),
                                "content": visible,
                                "raw_content": raw_content,
                                "reasoning_content": reasoning,
                                "finish_reason": choice.get("finish_reason"),
                                "usage": body.get("usage", {}),
                                "latency_sec": round(time.time() - t0, 2),
                            }
                    except Exception as e2:
                        last_err = f"{base_url} HTTP 400 retry failed: {e2}"
                        continue
                last_err = f"{base_url} HTTP {e.code}: {err_body}"
            except Exception as e:
                last_err = f"{base_url} {type(e).__name__}: {e}"
        time.sleep(min(2 ** attempt, 6))

    return {
        "ok": False,
        "model_requested": model_id,
        "error": last_err or "Unknown error",
    }
