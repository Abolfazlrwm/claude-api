"""Thread-safe JSON config store and SQLite usage analytics store."""

from __future__ import annotations

import copy
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from catalog import DEFAULT_PROVIDERS, DEFAULT_SLOTS

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
USAGE_DB_PATH = BASE_DIR / "usage.db"


class ConfigStore:
    def __init__(self, path: Path = CONFIG_PATH) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._data = self._load_or_init()

    def _default_config(self) -> dict:
        return {
            "proxy_active": True,
            "usd_to_toman": 120000,
            "cooldown_seconds": 300,
            "openrouter_api_key": "",
            "slots": copy.deepcopy(DEFAULT_SLOTS),
            "providers": copy.deepcopy(DEFAULT_PROVIDERS),
        }

    def _load_or_init(self) -> dict:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                cfg = self._default_config()
                for key in ("proxy_active", "usd_to_toman", "cooldown_seconds", "openrouter_api_key"):
                    if key in raw:
                        cfg[key] = raw[key]
                if isinstance(raw.get("slots"), list) and raw["slots"]:
                    cfg["slots"] = raw["slots"]
                if isinstance(raw.get("providers"), list) and raw["providers"]:
                    cfg["providers"] = raw["providers"]
                return cfg
            except Exception:
                pass
        cfg = self._default_config()
        self._write_file(cfg)
        return cfg

    def _write_file(self, data: dict) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def save(self, new_data: dict) -> dict:
        with self._lock:
            self._data = copy.deepcopy(new_data)
            self._write_file(self._data)
            return copy.deepcopy(self._data)

    def update(self, **kwargs) -> dict:
        with self._lock:
            for k, v in kwargs.items():
                self._data[k] = v
            # Keep openrouter provider api_key synced with openrouter_api_key setting
            if "openrouter_api_key" in kwargs:
                for p in self._data.get("providers", []):
                    if p.get("id") == "openrouter":
                        p["api_key"] = kwargs["openrouter_api_key"]
            self._write_file(self._data)
            return copy.deepcopy(self._data)

    def update_slot(self, alias: str, target_model: str) -> dict:
        with self._lock:
            found = False
            for s in self._data["slots"]:
                if s["alias"] == alias:
                    s["target"] = target_model
                    found = True
                    break
            if not found:
                self._data["slots"].append(
                    {
                        "alias": alias,
                        "keyword": alias.split("/")[-1],
                        "label": alias,
                        "role": "اسلات سفارشی",
                        "target": target_model,
                    }
                )
            self._write_file(self._data)
            return copy.deepcopy(self._data)

    def map_model_for_openrouter(self, incoming_model: str) -> tuple[str, str]:
        """Return (slot_alias, mapped_target_model)."""
        with self._lock:
            for s in self._data["slots"]:
                if s["alias"] == incoming_model:
                    return s["alias"], s["target"]
            lowered = incoming_model.lower()
            for s in self._data["slots"]:
                kw = (s.get("keyword") or "").lower()
                if kw and kw in lowered:
                    return s["alias"], s["target"]
            return incoming_model, incoming_model


class UsageStore:
    def __init__(self, db_path: Path = USAGE_DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS requests (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts REAL NOT NULL,
                        day TEXT NOT NULL,
                        slot_model TEXT NOT NULL,
                        target_model TEXT NOT NULL,
                        provider_id TEXT NOT NULL,
                        provider_name TEXT NOT NULL,
                        is_free INTEGER NOT NULL DEFAULT 0,
                        input_tokens INTEGER NOT NULL DEFAULT 0,
                        output_tokens INTEGER NOT NULL DEFAULT 0,
                        cost_usd REAL NOT NULL DEFAULT 0.0,
                        status_code INTEGER NOT NULL DEFAULT 200,
                        latency_ms INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_requests_day ON requests(day)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts)")

    def record(
        self,
        *,
        slot_model: str,
        target_model: str,
        provider_id: str,
        provider_name: str,
        is_free: bool,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        status_code: int,
        latency_ms: int,
        ts: float | None = None,
    ) -> None:
        now = ts if ts is not None else time.time()
        day = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO requests (
                        ts, day, slot_model, target_model, provider_id, provider_name,
                        is_free, input_tokens, output_tokens, cost_usd, status_code, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        day,
                        slot_model,
                        target_model,
                        provider_id,
                        provider_name,
                        1 if is_free else 0,
                        int(input_tokens or 0),
                        int(output_tokens or 0),
                        float(cost_usd or 0.0),
                        int(status_code),
                        int(latency_ms),
                    ),
                )

    def get_analytics(self, days: int = 14) -> dict:
        days = max(1, min(90, int(days)))
        today = datetime.now().date()
        start_day = (today - timedelta(days=days - 1)).strftime("%Y-%m-%d")
        today_str = today.strftime("%Y-%m-%d")

        with self._lock:
            with self._connect() as conn:
                total_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_requests,
                        COALESCE(SUM(CASE WHEN is_free = 1 THEN 1 ELSE 0 END), 0) AS free_requests,
                        COALESCE(SUM(CASE WHEN is_free = 0 THEN 1 ELSE 0 END), 0) AS paid_requests,
                        COALESCE(SUM(input_tokens), 0) AS input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS output_tokens,
                        COALESCE(SUM(cost_usd), 0.0) AS cost_usd
                    FROM requests
                    WHERE status_code >= 200 AND status_code < 400
                    """
                ).fetchone()

                today_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS requests,
                        COALESCE(SUM(CASE WHEN is_free = 1 THEN 1 ELSE 0 END), 0) AS free_requests,
                        COALESCE(SUM(input_tokens), 0) AS input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS output_tokens,
                        COALESCE(SUM(cost_usd), 0.0) AS cost_usd
                    FROM requests
                    WHERE day = ? AND status_code >= 200 AND status_code < 400
                    """,
                    (today_str,),
                ).fetchone()

                daily_rows = conn.execute(
                    """
                    SELECT
                        day,
                        target_model,
                        COUNT(*) AS requests,
                        COALESCE(SUM(CASE WHEN is_free = 1 THEN 1 ELSE 0 END), 0) AS free_requests,
                        COALESCE(SUM(input_tokens + output_tokens), 0) AS total_tokens,
                        COALESCE(SUM(cost_usd), 0.0) AS cost_usd
                    FROM requests
                    WHERE day >= ? AND status_code >= 200 AND status_code < 400
                    GROUP BY day, target_model
                    ORDER BY day ASC
                    """,
                    (start_day,),
                ).fetchall()

                model_rows = conn.execute(
                    """
                    SELECT
                        target_model,
                        provider_name,
                        is_free,
                        COUNT(*) AS requests,
                        COALESCE(SUM(input_tokens), 0) AS input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS output_tokens,
                        COALESCE(SUM(cost_usd), 0.0) AS cost_usd
                    FROM requests
                    WHERE status_code >= 200 AND status_code < 400
                    GROUP BY target_model, provider_name, is_free
                    ORDER BY requests DESC, cost_usd DESC
                    """
                ).fetchall()

                recent_rows = conn.execute(
                    """
                    SELECT
                        ts, day, slot_model, target_model, provider_id, provider_name,
                        is_free, input_tokens, output_tokens, cost_usd, status_code, latency_ms
                    FROM requests
                    ORDER BY id DESC
                    LIMIT 25
                    """
                ).fetchall()

        # Build complete day list for charting
        day_labels = [(today - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days - 1, -1, -1)]
        daily_map: dict[str, dict] = {
            d: {"day": d, "requests": 0, "free_requests": 0, "total_tokens": 0, "cost_usd": 0.0, "by_model": {}}
            for d in day_labels
        }
        for r in daily_rows:
            d = r["day"]
            if d not in daily_map:
                continue
            entry = daily_map[d]
            entry["requests"] += r["requests"]
            entry["free_requests"] += r["free_requests"]
            entry["total_tokens"] += r["total_tokens"]
            entry["cost_usd"] = round(entry["cost_usd"] + r["cost_usd"], 6)
            entry["by_model"][r["target_model"]] = {
                "requests": r["requests"],
                "tokens": r["total_tokens"],
                "cost_usd": round(r["cost_usd"], 6),
            }

        total_req = total_row["total_requests"] or 0
        free_req = total_row["free_requests"] or 0
        free_pct = round((free_req / total_req) * 100, 1) if total_req > 0 else 0.0

        return {
            "summary": {
                "total_requests": total_req,
                "free_requests": free_req,
                "paid_requests": total_row["paid_requests"] or 0,
                "free_percent": free_pct,
                "input_tokens": total_row["input_tokens"] or 0,
                "output_tokens": total_row["output_tokens"] or 0,
                "cost_usd": round(total_row["cost_usd"] or 0.0, 6),
                "today_requests": today_row["requests"] or 0,
                "today_free_requests": today_row["free_requests"] or 0,
                "today_tokens": (today_row["input_tokens"] or 0) + (today_row["output_tokens"] or 0),
                "today_cost_usd": round(today_row["cost_usd"] or 0.0, 6),
            },
            "daily": [daily_map[d] for d in day_labels],
            "by_model": [dict(r) for r in model_rows],
            "recent": [dict(r) for r in recent_rows],
        }
