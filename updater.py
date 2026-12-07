"""GitHub update checker and safe self-updater for Claude Router.

Zero external dependencies (Python 3 stdlib only).
Supports both Git clones (via `git fetch` / `git pull --ff-only`) and
standalone ZIP downloads (via GitHub REST API + archive download), while
strictly preserving local config.json, usage.db, and .env files.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VERSION_FILE = BASE_DIR / ".update_version"

DEFAULT_OWNER = "saleh-hekmati"
DEFAULT_REPO = "claude-api"
DEFAULT_BRANCH = "main"

CACHE_TTL_SECONDS = 300  # 5 minutes

# Files & directories that must NEVER be overwritten by ZIP updates
PROTECTED_NAMES = {
    "config.json",
    "config.json.tmp",
    "usage.db",
    "usage.db-journal",
    "usage.db-wal",
    "usage.db-shm",
    ".env",
    ".git",
    "__pycache__",
    ".update_version",
}

_lock = threading.RLock()
_cached_status: dict | None = None
_cached_at: float = 0.0


def _subprocess_kwargs(timeout: int = 12) -> dict:
    kwargs: dict = {
        "cwd": str(BASE_DIR),
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kwargs


def _run_git(args: list[str], timeout: int = 12) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(["git", *args], **_subprocess_kwargs(timeout=timeout))
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return -1, "", "git not installed"
    except subprocess.TimeoutExpired:
        return -2, "", "git command timed out"
    except Exception as exc:
        return -3, "", str(exc)


def _is_git_repo() -> bool:
    if not (BASE_DIR / ".git").exists():
        return False
    code, _, _ = _run_git(["rev-parse", "--is-inside-work-tree"], timeout=5)
    return code == 0


def _parse_github_remote(remote_url: str) -> tuple[str, str]:
    m = re.search(r"github\.com[:/]([^/]+)/([^/\s]+?)(?:\.git)?$", remote_url.strip())
    if m:
        return m.group(1), m.group(2)
    return DEFAULT_OWNER, DEFAULT_REPO


def _get_repo_info() -> tuple[str, str, str, bool]:
    """Return (owner, repo, branch, is_git)."""
    if not _is_git_repo():
        return DEFAULT_OWNER, DEFAULT_REPO, DEFAULT_BRANCH, False

    code_r, remote_url, _ = _run_git(["remote", "get-url", "origin"], timeout=5)
    owner, repo = _parse_github_remote(remote_url) if code_r == 0 and remote_url else (DEFAULT_OWNER, DEFAULT_REPO)

    code_b, branch, _ = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], timeout=5)
    if code_b != 0 or not branch or branch == "HEAD":
        branch = DEFAULT_BRANCH

    return owner, repo, branch, True


def _check_via_git(owner: str, repo: str, branch: str) -> dict:
    code_local, local_full, _ = _run_git(["rev-parse", "HEAD"], timeout=5)
    local_sha = local_full[:7] if code_local == 0 and local_full else ""

    code_msg, local_msg, _ = _run_git(["log", "-1", "--pretty=format:%s"], timeout=5)

    # Fetch latest from origin
    code_fetch, _, err_fetch = _run_git(["fetch", "origin", branch, "--quiet"], timeout=12)
    if code_fetch != 0:
        return {
            "ok": False,
            "mode": "git",
            "repo_url": f"https://github.com/{owner}/{repo}",
            "branch": branch,
            "local_sha": local_sha,
            "local_message": local_msg if code_msg == 0 else "",
            "remote_sha": "",
            "update_available": False,
            "behind_count": 0,
            "commits": [],
            "has_local_changes": False,
            "error": f"خطا در اتصال به گیت‌هاب: {err_fetch or 'fetch failed'}",
            "checked_at": int(time.time()),
        }

    ref = f"origin/{branch}"
    code_rem, remote_full, _ = _run_git(["rev-parse", ref], timeout=5)
    remote_sha = remote_full[:7] if code_rem == 0 and remote_full else ""

    code_cnt, cnt_str, _ = _run_git(["rev-list", "--count", f"HEAD..{ref}"], timeout=5)
    behind_count = int(cnt_str) if code_cnt == 0 and cnt_str.isdigit() else 0

    commits: list[dict] = []
    if behind_count > 0:
        code_log, log_out, _ = _run_git(
            ["log", "-n", "6", "--pretty=format:%h\x1f%s\x1f%cr", f"HEAD..{ref}"],
            timeout=5,
        )
        if code_log == 0 and log_out:
            for line in log_out.splitlines():
                parts = line.split("\x1f")
                if len(parts) >= 2:
                    commits.append(
                        {
                            "sha": parts[0],
                            "message": parts[1],
                            "date": parts[2] if len(parts) > 2 else "",
                        }
                    )

    # Check if tracked files have uncommitted edits (untracked files like config.json are ignored)
    code_st, st_out, _ = _run_git(["status", "--porcelain", "--untracked-files=no"], timeout=5)
    has_local_changes = bool(code_st == 0 and st_out.strip())

    return {
        "ok": True,
        "mode": "git",
        "repo_url": f"https://github.com/{owner}/{repo}",
        "branch": branch,
        "local_sha": local_sha,
        "local_message": local_msg if code_msg == 0 else "",
        "remote_sha": remote_sha,
        "update_available": behind_count > 0,
        "behind_count": behind_count,
        "commits": commits,
        "has_local_changes": has_local_changes,
        "error": "",
        "checked_at": int(time.time()),
    }


def _github_api_json(url: str, timeout: int = 10) -> dict | list:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Claude-Router-Updater/1.0",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _check_via_github_api(owner: str, repo: str, branch: str) -> dict:
    local_sha = VERSION_FILE.read_text(encoding="utf-8").strip()[:7] if VERSION_FILE.exists() else ""
    try:
        data = _github_api_json(
            f"https://api.github.com/repos/{owner}/{repo}/commits?sha={branch}&per_page=5",
            timeout=10,
        )
        if not isinstance(data, list) or not data:
            raise ValueError("Empty response from GitHub API")

        latest = data[0]
        remote_full = str(latest.get("sha") or "")
        remote_sha = remote_full[:7]
        commit_obj = latest.get("commit") or {}
        latest_msg = (commit_obj.get("message") or "").splitlines()[0]
        commit_date_str = ((commit_obj.get("committer") or {}).get("date")) or ""

        update_available = False
        commits: list[dict] = []

        if local_sha:
            if local_sha != remote_sha:
                update_available = True
                for item in data:
                    s = str(item.get("sha") or "")[:7]
                    if s == local_sha:
                        break
                    c = item.get("commit") or {}
                    commits.append(
                        {
                            "sha": s,
                            "message": (c.get("message") or "").splitlines()[0],
                            "date": ((c.get("committer") or {}).get("date") or "")[:10],
                        }
                    )
        else:
            # First check on a ZIP download: compare latest commit timestamp with local proxy.py mtime
            proxy_mtime = (BASE_DIR / "proxy.py").stat().st_mtime if (BASE_DIR / "proxy.py").exists() else 0.0
            if commit_date_str:
                try:
                    remote_dt = datetime.fromisoformat(commit_date_str.replace("Z", "+00:00"))
                    remote_ts = remote_dt.timestamp()
                    if remote_ts > proxy_mtime + 120:
                        update_available = True
                        commits.append({"sha": remote_sha, "message": latest_msg, "date": commit_date_str[:10]})
                except Exception:
                    pass

        return {
            "ok": True,
            "mode": "zip",
            "repo_url": f"https://github.com/{owner}/{repo}",
            "branch": branch,
            "local_sha": local_sha or "ZIP",
            "local_message": "",
            "remote_sha": remote_sha,
            "update_available": update_available,
            "behind_count": len(commits) if update_available else 0,
            "commits": commits,
            "has_local_changes": False,
            "error": "",
            "checked_at": int(time.time()),
        }
    except Exception as exc:
        return {
            "ok": False,
            "mode": "zip",
            "repo_url": f"https://github.com/{owner}/{repo}",
            "branch": branch,
            "local_sha": local_sha or "ZIP",
            "local_message": "",
            "remote_sha": "",
            "update_available": False,
            "behind_count": 0,
            "commits": [],
            "has_local_changes": False,
            "error": f"خطا در بررسی گیت‌هاب: {exc}",
            "checked_at": int(time.time()),
        }


def check_for_updates(force: bool = False) -> dict:
    """Check GitHub for newer commits. Results are cached for 5 minutes unless force=True."""
    global _cached_status, _cached_at
    with _lock:
        if not force and _cached_status is not None and (time.time() - _cached_at) < CACHE_TTL_SECONDS:
            return dict(_cached_status)

    owner, repo, branch, is_git = _get_repo_info()
    if is_git:
        result = _check_via_git(owner, repo, branch)
    else:
        result = _check_via_github_api(owner, repo, branch)

    with _lock:
        _cached_status = result
        _cached_at = time.time()
    return dict(result)


def invalidate_cache() -> None:
    global _cached_status, _cached_at
    with _lock:
        _cached_status = None
        _cached_at = 0.0


def _apply_via_git(branch: str) -> dict:
    _, old_full, _ = _run_git(["rev-parse", "HEAD"], timeout=5)
    old_sha = old_full[:7] if old_full else ""

    code_st, st_out, _ = _run_git(["status", "--porcelain", "--untracked-files=no"], timeout=5)
    if code_st == 0 and st_out.strip():
        return {
            "ok": False,
            "restarting": False,
            "error": "در فایل‌های پروژه تغییرات محلی ثبت‌نشده وجود دارد. برای حفظ تغییرات شما، آپدیت خودکار انجام نشد.",
        }

    code_pull, out_pull, err_pull = _run_git(["pull", "--ff-only", "origin", branch], timeout=30)
    if code_pull != 0:
        return {
            "ok": False,
            "restarting": False,
            "error": f"خطا در دریافت آپدیت از گیت‌هاب: {err_pull or out_pull or 'git pull failed'}",
        }

    _, new_full, _ = _run_git(["rev-parse", "HEAD"], timeout=5)
    new_sha = new_full[:7] if new_full else ""
    invalidate_cache()
    return {
        "ok": True,
        "restarting": True,
        "old_sha": old_sha,
        "new_sha": new_sha,
        "message": f"آپدیت با موفقیت دریافت شد ({old_sha} → {new_sha}). در حال راه‌اندازی مجدد سرور...",
    }


def _apply_via_zip(owner: str, repo: str, branch: str) -> dict:
    zip_url = f"https://github.com/{owner}/{repo}/archive/refs/heads/{branch}.zip"
    req = urllib.request.Request(zip_url, headers={"User-Agent": "Claude-Router-Updater/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_zip = resp.read()
    except Exception as exc:
        return {"ok": False, "restarting": False, "error": f"خطا در دانلود بسته آپدیت: {exc}"}

    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            members = zf.namelist()
            if not members:
                return {"ok": False, "restarting": False, "error": "فایل آپدیت خالی است."}

            prefix = members[0].split("/", 1)[0] + "/"
            updated_files = 0
            for member in members:
                if not member.startswith(prefix) or member.endswith("/"):
                    continue
                rel = member[len(prefix):]
                if not rel or rel.startswith("/") or ".." in Path(rel).parts:
                    continue
                top_name = Path(rel).parts[0]
                if top_name in PROTECTED_NAMES or top_name.startswith(".env") or top_name.endswith(".exe"):
                    continue

                target_path = (BASE_DIR / rel).resolve()
                if not str(target_path).startswith(str(BASE_DIR.resolve())):
                    continue
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target_path, "wb") as dst:
                    dst.write(src.read())
                updated_files += 1

        # Record latest SHA if available from GitHub API
        latest_sha = ""
        try:
            data = _github_api_json(
                f"https://api.github.com/repos/{owner}/{repo}/commits/{branch}",
                timeout=8,
            )
            if isinstance(data, dict) and data.get("sha"):
                latest_sha = str(data["sha"])[:7]
                VERSION_FILE.write_text(latest_sha, encoding="utf-8")
        except Exception:
            pass

        invalidate_cache()
        return {
            "ok": True,
            "restarting": True,
            "old_sha": "",
            "new_sha": latest_sha,
            "message": f"تعداد {updated_files} فایل با موفقیت بروزرسانی شد. در حال راه‌اندازی مجدد سرور...",
        }
    except Exception as exc:
        return {"ok": False, "restarting": False, "error": f"خطا در استخراج فایل‌های آپدیت: {exc}"}


def apply_update() -> dict:
    """Apply the latest update from GitHub safely without touching user config/db."""
    owner, repo, branch, is_git = _get_repo_info()
    if is_git:
        return _apply_via_git(branch)
    return _apply_via_zip(owner, repo, branch)
