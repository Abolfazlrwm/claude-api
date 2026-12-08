"""Claude Router: Lightweight Anthropic-to-OpenRouter & Free-API Fallback Proxy + Web Dashboard.

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from catalog import estimate_cost_usd, get_catalog_models
from converter import (
    AnthropicSSEUsageTracker,
    anthropic_to_openai_request,
    openai_to_anthropic_response,
    stream_openai_to_anthropic,
)
from storage import ConfigStore, UsageStore
from updater import apply_update, check_for_updates

BASE_DIR = Path(__file__).resolve().parent
DASHBOARD_PATH = BASE_DIR / "dashboard.html"

HOST = os.environ.get("PROXY_HOST", "127.0.0.1")
PORT = int(os.environ.get("PROXY_PORT", "8787"))

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "accept-encoding",
}

FALLBACK_STATUS_CODES = {401, 402, 403, 408, 429, 500, 502, 503, 504}
COOLDOWN_STATUS_CODES = {402, 429, 500, 502, 503, 504}


class RuntimeState:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.cooldown_until: dict[str, float] = {}
        self.last_error: dict[str, str] = {}
        self.last_success: dict[str, float] = {}
        self.captured_openrouter_key: str = ""
        self.started_at: float = time.time()
        self.debug_log: list[dict] = []

    def log_event(self, method: str, path: str, status: int, detail: str = "") -> None:
        with self._lock:
            self.debug_log.append(
                {
                    "ts": round(time.time(), 2),
                    "method": method,
                    "path": path,
                    "status": status,
                    "detail": detail[:300],
                }
            )
            if len(self.debug_log) > 60:
                self.debug_log = self.debug_log[-60:]

    def get_debug_log(self) -> list[dict]:
        with self._lock:
            return list(reversed(self.debug_log))

    def set_cooldown(self, provider_id: str, seconds: int, reason: str) -> None:
        with self._lock:
            self.cooldown_until[provider_id] = time.time() + max(5, seconds)
            self.last_error[provider_id] = reason

    def set_error(self, provider_id: str, reason: str) -> None:
        with self._lock:
            self.last_error[provider_id] = reason

    def clear_cooldown(self, provider_id: str) -> None:
        with self._lock:
            self.cooldown_until.pop(provider_id, None)
            self.last_error.pop(provider_id, None)

    def mark_success(self, provider_id: str) -> None:
        with self._lock:
            self.cooldown_until.pop(provider_id, None)
            self.last_error.pop(provider_id, None)
            self.last_success[provider_id] = time.time()

    def cooldown_remaining(self, provider_id: str) -> int:
        with self._lock:
            until = self.cooldown_until.get(provider_id, 0.0)
            rem = int(until - time.time())
            return rem if rem > 0 else 0

    def get_provider_runtime(self, provider_id: str) -> dict:
        with self._lock:
            rem = self.cooldown_remaining(provider_id)
            return {
                "cooldown_remaining": rem,
                "last_error": self.last_error.get(provider_id, ""),
                "last_success": self.last_success.get(provider_id, 0),
            }


def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 10:
        return key[:3] + "..."
    return f"{key[:8]}...{key[-4:]}"


def open_http_connection(base_url: str, timeout: int = 120) -> tuple[http.client.HTTPConnection, str]:
    parsed = urlsplit(base_url.rstrip("/"))
    scheme = (parsed.scheme or "https").lower()
    host = parsed.hostname or "openrouter.ai"
    port = parsed.port
    base_path = parsed.path.rstrip("/")
    if scheme == "http":
        conn = http.client.HTTPConnection(host, port or 80, timeout=timeout)
    else:
        conn = http.client.HTTPSConnection(host, port or 443, timeout=timeout)
    return conn, base_path


def fetch_openrouter_key_info(api_key: str) -> tuple[int, dict]:
    if not api_key:
        return 400, {"error": "کلید OpenRouter تنظیم نشده است."}
    conn = http.client.HTTPSConnection("openrouter.ai", timeout=15)
    try:
        conn.request(
            "GET",
            "/api/v1/key",
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw": raw}
        return resp.status, data
    except Exception as exc:
        return 502, {"error": str(exc)}
    finally:
        conn.close()


def test_provider_connection(provider: dict, fallback_openrouter_key: str = "") -> dict:
    """Send a minimal request with a dummy tool definition to verify connectivity & Agentic tool calling."""
    api_key = (provider.get("api_key") or "").strip()
    if not api_key and provider.get("id") == "openrouter":
        api_key = fallback_openrouter_key
    if not api_key:
        return {"ok": False, "status": 0, "tool_call_supported": False, "latency_ms": 0, "message": "کلید API وارد نشده است."}

    fmt = provider.get("format", "openai")
    base_url = (provider.get("base_url") or "").strip()
    model = (provider.get("model") or "").strip()
    if provider.get("id") == "openrouter" and not model:
        model = "deepseek/deepseek-v4.1-flash-1017"

    if not base_url:
        return {"ok": False, "status": 0, "tool_call_supported": False, "latency_ms": 0, "message": "آدرس Base URL خالی است."}

    t0 = time.time()
    conn, base_path = open_http_connection(base_url, timeout=25)
    try:
        if fmt == "anthropic":
            body = json.dumps(
                {
                    "model": model,
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Call the ping tool with value 'ok'."}],
                    "tools": [
                        {
                            "name": "ping",
                            "description": "Return a ping acknowledgement.",
                            "input_schema": {
                                "type": "object",
                                "properties": {"value": {"type": "string"}},
                                "required": ["value"],
                            },
                        }
                    ],
                }
            ).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Length": str(len(body)),
            }
            conn.request("POST", f"{base_path}/messages", body=body, headers=headers)
        else:
            body = json.dumps(
                {
                    "model": model,
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Call the ping tool with value 'ok'."}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "ping",
                                "description": "Return a ping acknowledgement.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"value": {"type": "string"}},
                                    "required": ["value"],
                                },
                            },
                        }
                    ],
                    "tool_choice": "auto",
                }
            ).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "Content-Length": str(len(body)),
            }
            conn.request("POST", f"{base_path}/chat/completions", body=body, headers=headers)

        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        latency_ms = int((time.time() - t0) * 1000)

        if resp.status >= 400:
            snippet = raw[:220].replace("\n", " ")
            return {
                "ok": False,
                "status": resp.status,
                "tool_call_supported": False,
                "latency_ms": latency_ms,
                "message": f"خطای {resp.status}: {snippet}",
            }

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}

        tool_ok = False
        if fmt == "anthropic":
            for blk in data.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    tool_ok = True
                    break
        else:
            choices = data.get("choices") or []
            if choices and ((choices[0].get("message") or {}).get("tool_calls")):
                tool_ok = True

        msg = "اتصال موفق + پشتیبانی کامل از Tool Call" if tool_ok else "اتصال موفق (پاسخ متنی داد؛ Tool Call در این تست صدا زده نشد)"
        return {
            "ok": True,
            "status": resp.status,
            "tool_call_supported": tool_ok,
            "latency_ms": latency_ms,
            "message": msg,
        }
    except Exception as exc:
        latency_ms = int((time.time() - t0) * 1000)
        return {
            "ok": False,
            "status": 0,
            "tool_call_supported": False,
            "latency_ms": latency_ms,
            "message": f"خطای شبکه: {exc}",
        }
    finally:
        conn.close()


class ClaudeRouterServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        config_store: ConfigStore,
        usage_store: UsageStore,
        runtime: RuntimeState,
    ) -> None:
        self.config_store = config_store
        self.usage_store = usage_store
        self.runtime = runtime
        super().__init__(server_address, ClaudeRouterHandler)


class ClaudeRouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    @property
    def cfg_store(self) -> ConfigStore:
        return self.server.config_store  # type: ignore[attr-defined]

    @property
    def usage_store(self) -> UsageStore:
        return self.server.usage_store  # type: ignore[attr-defined]

    @property
    def runtime(self) -> RuntimeState:
        return self.server.runtime  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:
        if sys.stderr is not None and os.environ.get("PROXY_QUIET") != "1":
            super().log_message(format, *args)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_bytes: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html_bytes)

    def _read_json_body(self) -> dict | None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return None

    def _get_effective_openrouter_key(self, cfg: dict, incoming_headers=None) -> str:
        key = (cfg.get("openrouter_api_key") or "").strip()
        if key:
            return key
        for p in cfg.get("providers", []):
            if p.get("id") == "openrouter" and (p.get("api_key") or "").strip():
                return p["api_key"].strip()
        if incoming_headers is not None:
            hdr_key = (incoming_headers.get("x-api-key") or "").strip()
            if not hdr_key:
                auth = (incoming_headers.get("Authorization") or "").strip()
                if auth.lower().startswith("bearer "):
                    hdr_key = auth[7:].strip()
            if hdr_key:
                self.runtime.captured_openrouter_key = hdr_key
                return hdr_key
        return self.runtime.captured_openrouter_key

    # -------------------- GET --------------------

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        clean_path = parsed.path

        if clean_path in ("/", "/ui", "/dashboard"):
            if DASHBOARD_PATH.exists():
                self._send_html(DASHBOARD_PATH.read_bytes())
            else:
                self._send_json(404, {"error": "dashboard.html not found"})
            return

        if clean_path == "/health":
            cfg = self.cfg_store.get()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "proxy_active": bool(cfg.get("proxy_active", True)),
                    "uptime_seconds": int(time.time() - self.runtime.started_at),
                },
            )
            return

        if clean_path in ("/v1/models", "/models", "/api/v1/models"):
            cfg = self.cfg_store.get()
            models = [
                {
                    "id": s["alias"],
                    "display_name": f"{s.get('label') or s['alias']} -> {s['target']}",
                    "created_at": "2026-01-01T00:00:00Z",
                    "type": "model",
                }
                for s in cfg.get("slots", [])
            ]
            self.runtime.log_event("GET", clean_path, 200, f"{len(models)} models")
            self._send_json(
                200,
                {
                    "data": models,
                    "has_more": False,
                    "first_id": models[0]["id"] if models else None,
                    "last_id": models[-1]["id"] if models else None,
                },
            )
            return

        for prefix in ("/v1/models/", "/models/", "/api/v1/models/"):
            if clean_path.startswith(prefix):
                model_id = clean_path[len(prefix):].strip("/")
                cfg = self.cfg_store.get()
                slot = next((s for s in cfg.get("slots", []) if s["alias"] == model_id), None)
                display_name = f"{slot.get('label') or slot['alias']} -> {slot['target']}" if slot else model_id
                self.runtime.log_event("GET", clean_path, 200, f"single model {model_id}")
                self._send_json(
                    200,
                    {
                        "id": model_id,
                        "display_name": display_name,
                        "created_at": "2026-01-01T00:00:00Z",
                        "type": "model",
                    },
                )
                return

        if clean_path == "/api/panel/debug-log":
            self._send_json(200, {"events": self.runtime.get_debug_log()})
            return

        if clean_path == "/api/panel/state":
            self._handle_panel_state()
            return

        if clean_path == "/api/panel/usage":
            qs = parse_qs(parsed.query)
            days = int((qs.get("days") or ["14"])[0])
            self._send_json(200, self.usage_store.get_analytics(days=days))
            return

        if clean_path == "/api/panel/openrouter-key":
            cfg = self.cfg_store.get()
            key = self._get_effective_openrouter_key(cfg)
            status, info = fetch_openrouter_key_info(key)
            self._send_json(200, {"ok": status == 200, "status": status, "has_key": bool(key), "key_masked": mask_key(key), "info": info})
            return

        if clean_path == "/api/panel/update-status":
            qs = parse_qs(parsed.query)
            force = (qs.get("force") or ["0"])[0] in ("1", "true", "yes")
            self._send_json(200, check_for_updates(force=force))
            return

        self.runtime.log_event("GET", clean_path, 404, "unknown GET path")
        self._send_json(404, {"error": f"Unknown GET path: {clean_path}"})

    def _handle_panel_state(self) -> None:
        cfg = self.cfg_store.get()
        eff_or_key = self._get_effective_openrouter_key(cfg)
        providers_view = []
        for idx, p in enumerate(cfg.get("providers", [])):
            rt = self.runtime.get_provider_runtime(p["id"])
            raw_key = (p.get("api_key") or "").strip()
            if p["id"] == "openrouter" and not raw_key:
                raw_key = eff_or_key
            providers_view.append(
                {
                    **p,
                    "priority": idx + 1,
                    "api_key": "",
                    "has_key": bool(raw_key),
                    "key_masked": mask_key(raw_key),
                    "cooldown_remaining": rt["cooldown_remaining"],
                    "last_error": rt["last_error"],
                    "last_success": rt["last_success"],
                }
            )
        self._send_json(
            200,
            {
                "proxy_active": bool(cfg.get("proxy_active", True)),
                "usd_to_toman": cfg.get("usd_to_toman", 120000),
                "cooldown_seconds": cfg.get("cooldown_seconds", 300),
                "has_openrouter_key": bool(eff_or_key),
                "openrouter_key_masked": mask_key(eff_or_key),
                "gateway_url": f"http://{HOST}:{PORT}",
                "uptime_seconds": int(time.time() - self.runtime.started_at),
                "slots": cfg.get("slots", []),
                "providers": providers_view,
                "catalog": get_catalog_models(),
            },
        )

    # -------------------- POST --------------------

    def do_POST(self) -> None:
        clean_path = urlsplit(self.path).path

        if clean_path in ("/v1/messages", "/messages", "/api/v1/messages"):
            self._handle_messages()
            return

        if clean_path in ("/v1/messages/count_tokens", "/messages/count_tokens", "/api/v1/messages/count_tokens"):
            body = self._read_json_body() or {}
            approx_tokens = max(1, len(json.dumps(body, ensure_ascii=False)) // 4)
            self.runtime.log_event("POST", clean_path, 200, f"model={body.get('model')} tokens~{approx_tokens}")
            self._send_json(200, {"input_tokens": approx_tokens})
            return

        if clean_path == "/api/panel/slots":
            body = self._read_json_body()
            if not isinstance(body, dict) or not body.get("alias") or not body.get("target"):
                self._send_json(400, {"error": "alias and target are required"})
                return
            self.cfg_store.update_slot(str(body["alias"]), str(body["target"]))
            self._send_json(200, {"ok": True})
            return

        if clean_path == "/api/panel/toggle":
            body = self._read_json_body() or {}
            cfg = self.cfg_store.get()
            new_state = bool(body["proxy_active"]) if "proxy_active" in body else not bool(cfg.get("proxy_active", True))
            self.cfg_store.update(proxy_active=new_state)
            self._send_json(200, {"ok": True, "proxy_active": new_state})
            return

        if clean_path == "/api/panel/settings":
            body = self._read_json_body()
            if not isinstance(body, dict):
                self._send_json(400, {"error": "invalid json"})
                return
            updates = {}
            if "openrouter_api_key" in body and isinstance(body["openrouter_api_key"], str):
                updates["openrouter_api_key"] = body["openrouter_api_key"].strip()
            if "usd_to_toman" in body:
                updates["usd_to_toman"] = max(1000, int(body["usd_to_toman"]))
            if "cooldown_seconds" in body:
                updates["cooldown_seconds"] = max(10, int(body["cooldown_seconds"]))
            if updates:
                self.cfg_store.update(**updates)
            self._send_json(200, {"ok": True})
            return

        if clean_path == "/api/panel/providers":
            self._handle_providers_mutation()
            return

        if clean_path == "/api/panel/providers/test":
            body = self._read_json_body() or {}
            pid = body.get("id")
            cfg = self.cfg_store.get()
            target = next((p for p in cfg.get("providers", []) if p["id"] == pid), None)
            if not target:
                self._send_json(404, {"error": "provider not found"})
                return
            # Allow unsaved overrides during test if passed
            test_prov = dict(target)
            for field in ("api_key", "base_url", "model", "format"):
                if body.get(field):
                    test_prov[field] = body[field]
            eff_or = self._get_effective_openrouter_key(cfg)
            res = test_provider_connection(test_prov, fallback_openrouter_key=eff_or)
            if res["ok"]:
                self.runtime.mark_success(pid)
            self._send_json(200, res)
            return

        if clean_path == "/api/panel/providers/reset-cooldown":
            body = self._read_json_body() or {}
            pid = body.get("id")
            if pid:
                self.runtime.clear_cooldown(str(pid))
            self._send_json(200, {"ok": True})
            return

        if clean_path == "/api/panel/update-apply":
            res = apply_update()
            self._send_json(200 if res.get("ok") else 400, res)
            if res.get("ok") and res.get("restarting"):
                threading.Thread(target=self._delayed_restart, daemon=True).start()
            return

        if clean_path == "/api/panel/shutdown":
            self._send_json(200, {"ok": True, "message": "Server shutting down..."})
            threading.Thread(target=self._delayed_shutdown, daemon=True).start()
            return

        self.runtime.log_event("POST", clean_path, 404, "unknown POST path")
        self._send_json(404, {"error": f"Unknown POST path: {clean_path}"})

    def _delayed_shutdown(self) -> None:
        time.sleep(0.25)
        self.server.shutdown()

    def _delayed_restart(self) -> None:
        time.sleep(0.35)
        try:
            self.server.shutdown()
            self.server.server_close()
        except Exception:
            pass
        popen_kwargs: dict = {"cwd": str(BASE_DIR), "close_fds": True}
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            )
        try:
            subprocess.Popen([sys.executable, str(BASE_DIR / "proxy.py")], **popen_kwargs)
        finally:
            os._exit(0)

    def _handle_providers_mutation(self) -> None:
        body = self._read_json_body()
        if not isinstance(body, dict):
            self._send_json(400, {"error": "invalid json"})
            return
        action = body.get("action")
        cfg = self.cfg_store.get()
        providers = cfg.get("providers", [])

        if action == "update":
            pid = body.get("id")
            for p in providers:
                if p["id"] == pid:
                    if "enabled" in body:
                        p["enabled"] = bool(body["enabled"])
                    if "model" in body and isinstance(body["model"], str):
                        p["model"] = body["model"].strip()
                    if "base_url" in body and isinstance(body["base_url"], str) and body["base_url"].strip():
                        p["base_url"] = body["base_url"].strip()
                    if "name" in body and isinstance(body["name"], str) and body["name"].strip():
                        p["name"] = body["name"].strip()
                    if "format" in body and body["format"] in ("openai", "anthropic"):
                        p["format"] = body["format"]
                    if "api_key" in body and isinstance(body["api_key"], str):
                        new_key = body["api_key"].strip()
                        if new_key == "__CLEAR__":
                            p["api_key"] = ""
                        elif new_key:
                            p["api_key"] = new_key
                            if pid == "openrouter":
                                cfg["openrouter_api_key"] = new_key
                    self.runtime.clear_cooldown(pid)
                    break
            cfg["providers"] = providers
            self.cfg_store.save(cfg)
            self._send_json(200, {"ok": True})
            return

        if action == "move":
            pid = body.get("id")
            direction = body.get("direction")  # "up" or "down"
            idx = next((i for i, p in enumerate(providers) if p["id"] == pid), -1)
            if idx != -1:
                if direction == "up" and idx > 0:
                    providers[idx - 1], providers[idx] = providers[idx], providers[idx - 1]
                elif direction == "down" and idx < len(providers) - 1:
                    providers[idx + 1], providers[idx] = providers[idx], providers[idx + 1]
                cfg["providers"] = providers
                self.cfg_store.save(cfg)
            self._send_json(200, {"ok": True})
            return

        if action == "add":
            name = (body.get("name") or "").strip()
            base_url = (body.get("base_url") or "").strip()
            model = (body.get("model") or "").strip()
            if not name or not base_url or not model:
                self._send_json(400, {"error": "نام، Base URL و نام مدل الزامی هستند."})
                return
            new_prov = {
                "id": f"custom_{uuid.uuid4().hex[:8]}",
                "name": name,
                "enabled": bool(body.get("enabled", True)),
                "is_free": bool(body.get("is_free", True)),
                "format": body.get("format") if body.get("format") in ("openai", "anthropic") else "openai",
                "base_url": base_url,
                "signup_url": (body.get("signup_url") or base_url).strip(),
                "api_key": (body.get("api_key") or "").strip(),
                "model": model,
                "suggested_models": [model],
                "note": (body.get("note") or "سرویس دلخواه کاربر").strip(),
                "builtin": False,
            }
            # Insert before openrouter if openrouter is last
            insert_idx = len(providers)
            if providers and providers[-1].get("id") == "openrouter":
                insert_idx = len(providers) - 1
            providers.insert(insert_idx, new_prov)
            cfg["providers"] = providers
            self.cfg_store.save(cfg)
            self._send_json(200, {"ok": True, "provider": new_prov})
            return

        if action == "delete":
            pid = body.get("id")
            providers = [p for p in providers if p["id"] != pid or p.get("builtin")]
            cfg["providers"] = providers
            self.cfg_store.save(cfg)
            self._send_json(200, {"ok": True})
            return

        self._send_json(400, {"error": f"Unknown action: {action}"})

    # -------------------- Anthropic /v1/messages + Fallback --------------------

    def _handle_messages(self) -> None:
        cfg = self.cfg_store.get()
        if not cfg.get("proxy_active", True):
            self._send_json(
                503,
                {
                    "type": "error",
                    "error": {
                        "type": "proxy_paused",
                        "message": "پروکسی از داخل پنل موقتاً غیرفعال (متوقف) شده است. برای ادامه آن را در پنل فعال کنید.",
                    },
                },
            )
            return

        length = int(self.headers.get("Content-Length", "0") or 0)
        raw_body = self.rfile.read(length) if length > 0 else b""
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON body"}})
            return

        incoming_model = str(payload.get("model") or "")
        slot_alias, mapped_or_model = self.cfg_store.map_model_for_openrouter(incoming_model)
        eff_or_key = self._get_effective_openrouter_key(cfg, incoming_headers=self.headers)
        cooldown_sec = int(cfg.get("cooldown_seconds", 300))

        # Build active candidate chain in priority order
        candidates: list[tuple[dict, str, str]] = []
        cooldown_candidates: list[tuple[dict, str, str]] = []
        skipped_reasons: list[str] = []
        for p in cfg.get("providers", []):
            if not p.get("enabled"):
                continue
            key = (p.get("api_key") or "").strip()
            if p["id"] == "openrouter" and not key:
                key = eff_or_key
            if not key:
                skipped_reasons.append(f"{p['name']} (بدون کلید API)")
                continue
            target_model = mapped_or_model if p["id"] == "openrouter" else (p.get("model") or mapped_or_model)
            rem = self.runtime.cooldown_remaining(p["id"])
            if rem > 0:
                skipped_reasons.append(f"{p['name']} (cooldown {rem}s)")
                cooldown_candidates.append((p, key, target_model))
                continue
            candidates.append((p, key, target_model))

        # Never deadlock if all enabled providers are in cooldown; retry the last fallback (usually OpenRouter).
        if not candidates and cooldown_candidates:
            candidates = [cooldown_candidates[-1]]

        if not candidates:
            detail = "؛ ".join(skipped_reasons) if skipped_reasons else "هیچ سرویسی فعال نیست."
            self._send_json(
                503,
                {
                    "type": "error",
                    "error": {
                        "type": "no_available_provider",
                        "message": f"هیچ سرویس آماده برای پاسخگویی وجود ندارد ({detail}).",
                    },
                },
            )
            return

        last_failure_status = 502
        last_failure_body = b""
        last_failure_ct = "application/json"

        for idx, (provider, api_key, target_model) in enumerate(candidates):
            has_next = idx < len(candidates) - 1
            t0 = time.time()
            try:
                if provider.get("format") == "anthropic":
                    outcome = self._try_anthropic_upstream(
                        provider=provider,
                        api_key=api_key,
                        payload=payload,
                        target_model=target_model,
                        slot_alias=slot_alias,
                        allow_fallback=has_next,
                        t0=t0,
                    )
                else:
                    outcome = self._try_openai_upstream(
                        provider=provider,
                        api_key=api_key,
                        payload=payload,
                        requested_model=incoming_model or slot_alias,
                        target_model=target_model,
                        slot_alias=slot_alias,
                        allow_fallback=has_next,
                        t0=t0,
                    )

                if outcome["handled"]:
                    return

                # Upstream returned a fallback-eligible error before headers were sent
                st = outcome["status"]
                reason = outcome.get("reason", f"HTTP {st}")
                if has_next and st in COOLDOWN_STATUS_CODES:
                    self.runtime.set_cooldown(provider["id"], cooldown_sec, reason)
                else:
                    self.runtime.set_error(provider["id"], reason)
                last_failure_status = st
                last_failure_body = outcome.get("body", b"")
                last_failure_ct = outcome.get("content_type", "application/json")
            except Exception as exc:
                if has_next:
                    self.runtime.set_cooldown(provider["id"], cooldown_sec, str(exc))
                else:
                    self.runtime.set_error(provider["id"], str(exc))
                last_failure_status = 502
                last_failure_body = json.dumps(
                    {"type": "error", "error": {"type": "proxy_error", "message": str(exc)}}
                ).encode("utf-8")
                last_failure_ct = "application/json"

        # All providers failed
        self.send_response(last_failure_status)
        self.send_header("Content-Type", last_failure_ct)
        self.send_header("Content-Length", str(len(last_failure_body)))
        self.end_headers()
        if last_failure_body:
            self.wfile.write(last_failure_body)

    def _try_anthropic_upstream(
        self,
        *,
        provider: dict,
        api_key: str,
        payload: dict,
        target_model: str,
        slot_alias: str,
        allow_fallback: bool,
        t0: float,
    ) -> dict:
        out_payload = dict(payload)
        out_payload["model"] = target_model
        body_bytes = json.dumps(out_payload, ensure_ascii=False).encode("utf-8")

        # Build clean, deduplicated headers (avoid duplicate case-variants that trigger Cloudflare 400).
        headers = {
            "Authorization": f"Bearer {api_key}",
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "Content-Length": str(len(body_bytes)),
            "Accept": self.headers.get("Accept") or ("text/event-stream" if out_payload.get("stream") else "application/json"),
            "anthropic-version": self.headers.get("anthropic-version") or "2023-06-01",
            "User-Agent": "Claude-Router/1.0",
        }
        beta = self.headers.get("anthropic-beta")
        if beta:
            headers["anthropic-beta"] = beta

        conn, base_path = open_http_connection(provider["base_url"], timeout=300)
        parsed_in = urlsplit(self.path)
        target_path = f"{base_path}/messages"
        if parsed_in.query:
            target_path = f"{target_path}?{parsed_in.query}"

        try:
            conn.request("POST", target_path, body=body_bytes, headers=headers)
            resp = conn.getresponse()

            if allow_fallback and resp.status in FALLBACK_STATUS_CODES:
                err_body = resp.read()
                return {
                    "handled": False,
                    "status": resp.status,
                    "body": err_body,
                    "content_type": resp.getheader("Content-Type", "application/json"),
                    "reason": f"HTTP {resp.status}",
                }

            # Translate HTTP 402 (out of credits) to HTTP 400 with a clear Persian+English message
            # so Claude Desktop does not mislabel it as "Credentials rejected" or retry 10 times.
            if resp.status == 402:
                err_raw = resp.read().decode("utf-8", errors="replace")
                detail = err_raw[:240].replace("\n", " ")
                self.runtime.set_error(provider["id"], f"اتمام اعتبار (HTTP 402): {detail}")
                self.runtime.log_event("POST", self.path, 402, f"insufficient credits on {provider['id']}")
                self._send_json(
                    400,
                    {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": (
                                "اعتبار (شارژ) حساب OpenRouter شما به پایان رسیده یا برای این درخواست کافی نیست "
                                "(Insufficient OpenRouter credits / HTTP 402). "
                                "لطفاً در پنل http://127.0.0.1:8787 موجودی را بررسی و حساب را شارژ کنید "
                                "یا یک سرویس رایگان فعال نمایید."
                            ),
                        },
                    },
                )
                return {"handled": True}

            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_BY_HOP_HEADERS:
                    self.send_header(k, v)

            content_type = resp.getheader("Content-Type", "")
            is_stream = "text/event-stream" in content_type.lower()
            in_tok = 0
            cache_create_tok = 0
            cache_read_tok = 0
            out_tok = 0
            stream_interrupted = False

            if is_stream:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                tracker = AnthropicSSEUsageTracker()
                try:
                    while True:
                        chunk = resp.read1(4096)
                        if not chunk:
                            break
                        tracker.feed(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    stream_interrupted = True
                    self.runtime.log_event("POST", self.path, 499, f"client disconnected mid-stream ({provider['id']})")
                except Exception as exc:
                    stream_interrupted = True
                    self.runtime.set_error(provider["id"], f"قطع استریم: {exc}")
                    self.runtime.log_event("POST", self.path, 504, f"mid-stream error: {exc}")
                    try:
                        err_ev = (
                            "event: error\ndata: "
                            + json.dumps(
                                {
                                    "type": "error",
                                    "error": {
                                        "type": "api_error",
                                        "message": f"اتصال در میانه پاسخ قطع شد ({exc}).",
                                    },
                                },
                                ensure_ascii=False,
                            )
                            + "\n\n"
                        ).encode("utf-8")
                        self.wfile.write(err_ev)
                        self.wfile.flush()
                    except Exception:
                        pass
                in_tok = tracker.input_tokens
                cache_create_tok = tracker.cache_creation_tokens
                cache_read_tok = tracker.cache_read_tokens
                out_tok = tracker.output_tokens
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if data:
                    self.wfile.write(data)
                if resp.status < 400:
                    try:
                        parsed_resp = json.loads(data.decode("utf-8"))
                        usage = parsed_resp.get("usage") or {}
                        in_tok = int(usage.get("input_tokens") or 0)
                        cache_create_tok = int(usage.get("cache_creation_input_tokens") or 0)
                        cache_read_tok = int(usage.get("cache_read_input_tokens") or 0)
                        out_tok = int(usage.get("output_tokens") or 0)
                    except Exception:
                        pass

            latency_ms = int((time.time() - t0) * 1000)
            total_in_tok = in_tok + cache_create_tok + cache_read_tok
            if resp.status < 400 and (not stream_interrupted or total_in_tok > 0 or out_tok > 0):
                if not stream_interrupted:
                    self.runtime.mark_success(provider["id"])
                cost = estimate_cost_usd(
                    target_model,
                    in_tok,
                    out_tok,
                    is_free=bool(provider.get("is_free")),
                    cache_creation_tokens=cache_create_tok,
                    cache_read_tokens=cache_read_tok,
                )
                self.usage_store.record(
                    slot_model=slot_alias,
                    target_model=target_model,
                    provider_id=provider["id"],
                    provider_name=provider["name"],
                    is_free=bool(provider.get("is_free")),
                    input_tokens=total_in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    status_code=206 if stream_interrupted else resp.status,
                    latency_ms=latency_ms,
                )
            return {"handled": True}
        finally:
            conn.close()

    def _try_openai_upstream(
        self,
        *,
        provider: dict,
        api_key: str,
        payload: dict,
        requested_model: str,
        target_model: str,
        slot_alias: str,
        allow_fallback: bool,
        t0: float,
    ) -> dict:
        oa_payload = anthropic_to_openai_request(payload, target_model=target_model)
        body_bytes = json.dumps(oa_payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Accept": "text/event-stream" if oa_payload.get("stream") else "application/json",
            "Content-Length": str(len(body_bytes)),
        }

        conn, base_path = open_http_connection(provider["base_url"], timeout=300)
        try:
            conn.request("POST", f"{base_path}/chat/completions", body=body_bytes, headers=headers)
            resp = conn.getresponse()

            if allow_fallback and resp.status in FALLBACK_STATUS_CODES:
                err_body = resp.read()
                return {
                    "handled": False,
                    "status": resp.status,
                    "body": err_body,
                    "content_type": resp.getheader("Content-Type", "application/json"),
                    "reason": f"HTTP {resp.status}",
                }

            if resp.status == 402:
                err_raw = resp.read().decode("utf-8", errors="replace")
                detail = err_raw[:240].replace("\n", " ")
                self.runtime.set_error(provider["id"], f"اتمام اعتبار (HTTP 402): {detail}")
                self.runtime.log_event("POST", self.path, 402, f"insufficient credits on {provider['id']}")
                self._send_json(
                    400,
                    {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": (
                                f"اعتبار (شارژ) سرویس {provider['name']} به پایان رسیده یا برای این درخواست کافی نیست "
                                "(Insufficient credits / HTTP 402). "
                                "لطفاً پنل http://127.0.0.1:8787 را بررسی کنید."
                            ),
                        },
                    },
                )
                return {"handled": True}

            if resp.status >= 400:
                err_raw = resp.read().decode("utf-8", errors="replace")
                err_json = json.dumps(
                    {"type": "error", "error": {"type": "upstream_error", "message": err_raw[:500]}}
                ).encode("utf-8")
                self.send_response(resp.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_json)))
                self.end_headers()
                self.wfile.write(err_json)
                return {"handled": True}

            is_stream = bool(oa_payload.get("stream"))
            in_tok = 0
            out_tok = 0
            stream_interrupted = False

            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _write(chunk: bytes) -> None:
                    self.wfile.write(chunk)
                    self.wfile.flush()

                try:
                    in_tok, out_tok = stream_openai_to_anthropic(resp, requested_model, _write)
                except (BrokenPipeError, ConnectionResetError):
                    stream_interrupted = True
                    self.runtime.log_event("POST", self.path, 499, f"client disconnected mid-stream ({provider['id']})")
                except Exception as exc:
                    stream_interrupted = True
                    self.runtime.set_error(provider["id"], f"قطع استریم: {exc}")
                    self.runtime.log_event("POST", self.path, 504, f"mid-stream error: {exc}")
                    try:
                        err_ev = (
                            "event: error\ndata: "
                            + json.dumps(
                                {
                                    "type": "error",
                                    "error": {
                                        "type": "api_error",
                                        "message": f"اتصال در میانه پاسخ قطع شد ({exc}).",
                                    },
                                },
                                ensure_ascii=False,
                            )
                            + "\n\n"
                        ).encode("utf-8")
                        self.wfile.write(err_ev)
                        self.wfile.flush()
                    except Exception:
                        pass
            else:
                raw_resp = resp.read().decode("utf-8", errors="replace")
                oa_json = json.loads(raw_resp)
                anth_json, in_tok, out_tok = openai_to_anthropic_response(oa_json, requested_model)
                out_bytes = json.dumps(anth_json, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(out_bytes)))
                self.end_headers()
                self.wfile.write(out_bytes)

            latency_ms = int((time.time() - t0) * 1000)
            if not stream_interrupted or in_tok > 0 or out_tok > 0:
                if not stream_interrupted:
                    self.runtime.mark_success(provider["id"])
                cost = estimate_cost_usd(target_model, in_tok, out_tok, is_free=bool(provider.get("is_free")))
                self.usage_store.record(
                    slot_model=slot_alias,
                    target_model=target_model,
                    provider_id=provider["id"],
                    provider_name=provider["name"],
                    is_free=bool(provider.get("is_free")),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    status_code=206 if stream_interrupted else 200,
                    latency_ms=latency_ms,
                )
            return {"handled": True}
        finally:
            conn.close()


def create_server(
    host: str = HOST,
    port: int = PORT,
    config_store: ConfigStore | None = None,
    usage_store: UsageStore | None = None,
) -> ClaudeRouterServer:
    return ClaudeRouterServer(
        (host, port),
        config_store or ConfigStore(),
        usage_store or UsageStore(),
        RuntimeState(),
    )


if __name__ == "__main__":
    srv = None
    for attempt in range(15):
        try:
            srv = create_server(HOST, PORT)
            break
        except OSError:
            if attempt == 14:
                raise
            time.sleep(0.25)
    assert srv is not None
    if sys.stdout is not None:
        print(f"Claude Router listening on http://{HOST}:{PORT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
