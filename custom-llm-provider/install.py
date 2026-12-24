#!/usr/bin/env python3
"""Install an OpenAI-compatible provider in Pi without exposing the API token."""

from __future__ import annotations

import argparse
import fcntl
import getpass
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

TOKEN_ENV_PREFIX = "CUSTOM_LLM_TOKEN_"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
TIMEOUT_SECONDS = 15


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def make_opener() -> urllib.request.OpenerDirector:
    # Do not implicitly forward authorization through an ambient proxy or redirect.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


class InstallerError(Exception):
    def __init__(self, category: str, status: int | None = None):
        super().__init__(category)
        self.category = category
        self.status = status


def fail(category: str, status: int | None = None) -> None:
    if status is None:
        print(f"Ошибка: {category}", file=sys.stderr)
    else:
        print(f"Ошибка: {category} (HTTP {status})", file=sys.stderr)
    raise InstallerError(category, status)


def agent_dir(args: argparse.Namespace) -> Path:
    if args.agent_dir:
        return Path(args.agent_dir).expanduser()
    configured = os.environ.get("PI_CODING_AGENT_DIR")
    return Path(configured).expanduser() if configured else Path.home() / ".pi" / "agent"


def parse_base_url(raw: str) -> tuple[str, bool]:
    if not raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        fail("invalid-address")
    try:
        parts = urlsplit(raw)
    except ValueError:
        fail("invalid-address")
    if parts.scheme not in {"https", "http"} or not parts.hostname or parts.username or parts.password or "@" in parts.netloc:
        fail("invalid-address")
    try:
        _ = parts.port
    except ValueError:
        fail("invalid-address")
    if parts.query or parts.fragment:
        fail("invalid-address")
    hostname = parts.hostname.lower()
    if parts.scheme == "http" and hostname not in {"localhost", "127.0.0.1", "::1"}:
        fail("insecure-address")
    path = parts.path.rstrip("/")
    if path.endswith("/models"):
        path = path[:-len("/models")].rstrip("/")
    if re.search(r"(?i)(?:^|/)(?:sk-|key-|token-)[a-z0-9_-]{12,}(?:/|$)", path):
        fail("address-contains-credential")
    versioned = path.endswith("/v1")
    port = parts.port
    default_port = (parts.scheme == "https" and port == 443) or (parts.scheme == "http" and port == 80)
    host_for_url = f"[{hostname}]" if ":" in hostname else hostname
    netloc = host_for_url + (f":{port}" if port is not None and not default_port else "")
    return urlunsplit((parts.scheme.lower(), netloc, path, "", "")), versioned


def request_models(base_url: str, token: str, versioned: bool) -> list[dict[str, Any]]:
    paths = ["/models"]
    if not versioned:
        paths.append("/v1/models")
    for index, suffix in enumerate(paths):
        url = base_url.rstrip("/") + suffix
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
        try:
            with make_opener().open(request, timeout=TIMEOUT_SECONDS) as response:
                if response.status < 200 or response.status >= 300:
                    fail("catalog-http", response.status)
                data = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and index == 0 and len(paths) == 2:
                continue
            fail("catalog-http", exc.code)
        except (urllib.error.URLError, TimeoutError, OSError):
            fail("catalog-network")
        if len(data) > MAX_RESPONSE_BYTES:
            fail("catalog-too-large")
        try:
            payload = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError):
            fail("catalog-invalid-json")
        models = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(models, list) or not models:
            fail("catalog-empty")
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in models:
            model_id = item.get("id") if isinstance(item, dict) else None
            if (not isinstance(model_id, str) or not model_id or len(model_id) > 512
                    or any(ord(ch) < 32 or ord(ch) == 127 for ch in model_id) or model_id in seen):
                fail("catalog-invalid-models")
            try:
                model_id.encode("utf-8")
            except UnicodeEncodeError:
                fail("catalog-invalid-models")
            seen.add(model_id)
            lowered = model_id.lower()
            if any(word in lowered for word in ("embed", "embedding", "image", "audio", "classifier")):
                continue
            result.append({"id": model_id, "name": model_id, "input": ["text"], "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}, "contextWindow": 128000, "maxTokens": 16384})
        if not result:
            fail("catalog-no-chat-models")
        return result
    fail("catalog-http")
    return []


def safe_ids(base_url: str) -> tuple[str, str]:
    digest = hashlib.sha256(base_url.encode("utf-8")).hexdigest()[:16]
    return f"custom-{digest}", TOKEN_ENV_PREFIX + digest.upper()


def read_config(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        fail("config-unsafe")
    if not path.exists():
        return {"$schema": "https://pi.dev/schemas/models.schema.json", "providers": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        fail("config-invalid")
    if not isinstance(data, dict) or ("providers" in data and not isinstance(data["providers"], dict)):
        fail("config-invalid")
    data.setdefault("providers", {})
    return data


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    temp_path = Path(temp_name)
    try:
        os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def write_secret(path: Path, token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags, stat.S_IRUSR | stat.S_IWUSR)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or (hasattr(os, "getuid") and info.st_uid != os.getuid()):
            fail("secret-file-unsafe")
        os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(token + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def write_private_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    temp_path = Path(temp_name)
    try:
        os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(value + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def config_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), stat.S_IRUSR | stat.S_IWUSR)
    os.fchmod(fd, stat.S_IRUSR | stat.S_IWUSR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def hidden_token(stream=None) -> str:
    # Python's getpass otherwise warns and falls back to visible input when
    # terminal echo cannot be disabled. Treat that as a hard failure.
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        return getpass.getpass("Токен: ", stream=stream)


def read_credentials() -> tuple[str, str]:
    # Pi may invoke the script with stdin/stdout redirected while the user's
    # controlling terminal is still available. Prefer that terminal so the
    # token prompt is visible and getpass can disable echo.
    if os.name == "posix":
        try:
            with open("/dev/tty", "r+", encoding="utf-8", errors="strict") as tty:
                print("API address (Base URL): ", end="", file=tty, flush=True)
                base_url = tty.readline().rstrip("\r\n").strip()
                previous_stdin = sys.stdin
                try:
                    sys.stdin = tty
                    token = hidden_token(stream=tty)
                finally:
                    sys.stdin = previous_stdin
                return base_url, token
        except (OSError, UnicodeError, getpass.GetPassWarning):
            pass
    if sys.stdin.isatty() and sys.stdout.isatty():
        return input("API address (Base URL): ").strip(), hidden_token()
    fail("interactive-tty-required")
    return "", ""


def launch_pi(target_dir: Path, argv: list[str]) -> int:
    child_env = os.environ.copy()
    files = sorted(target_dir.glob("custom-llm-provider.*.envname"))
    if not files:
        fail("launch-state")
    for env_file in files:
        try:
            suffix = env_file.name[len("custom-llm-provider."):-len(".envname")]
            if not re.fullmatch(r"[0-9a-f]{16}", suffix) or env_file.is_symlink():
                fail("launch-state")
            env_name = env_file.read_text(encoding="ascii").strip()
            secret_path = target_dir / f"custom-llm-provider.{suffix}.token"
            if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", env_name) or secret_path.is_symlink():
                fail("launch-state")
            secret_stat = secret_path.stat()
            if not stat.S_ISREG(secret_stat.st_mode) or secret_stat.st_mode & 0o077:
                fail("secret-file-unsafe")
            token = secret_path.read_text(encoding="utf-8").rstrip("\r\n")
        except (OSError, UnicodeError):
            fail("secret-unavailable")
        if not token:
            fail("secret-empty")
        child_env[env_name] = token
    try:
        return subprocess.call(["pi", *argv], env=child_env)
    except OSError:
        fail("pi-unavailable")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Install a custom OpenAI-compatible provider for Pi")
    parser.add_argument("--agent-dir", help="Pi agent directory")
    parser.add_argument("--dry-run", action="store_true", help="discover models without writing files")
    parser.add_argument("--launch-pi", nargs=argparse.REMAINDER, help="launch Pi with the stored token")
    args = parser.parse_args()
    target_dir = agent_dir(args)
    if args.launch_pi is not None:
        try:
            return launch_pi(target_dir, args.launch_pi)
        except InstallerError:
            return 1

    try:
        if os.environ.get("LLM_BASE_URL") or os.environ.get("LLM_API_TOKEN"):
            base_raw = os.environ.get("LLM_BASE_URL", "").strip()
            token = os.environ.get("LLM_API_TOKEN", "")
            if not base_raw or not token:
                fail("protected-environment-incomplete")
        else:
            base_raw, token = read_credentials()
        if not token:
            fail("token-empty")
        base_url, versioned = parse_base_url(base_raw)
        models = request_models(base_url, token, versioned)
        provider_id, env_name = safe_ids(base_url)
        config_path = target_dir / "models.json"
        secret_path = target_dir / f"custom-llm-provider.{provider_id.removeprefix('custom-')}.token"
        env_path = target_dir / f"custom-llm-provider.{provider_id.removeprefix('custom-')}.envname"
        provider = {"name": "Custom LLM", "baseUrl": base_url, "api": "openai-completions", "apiKey": f"${env_name}", "models": models}
        if not args.dry_run:
            lock_fd = config_lock(config_path)
            try:
                config = read_config(config_path)
                providers = config["providers"]
                existing = providers.get(provider_id)
                if existing is not None and existing != provider:
                    fail("provider-conflict")
                # Persist the config first, then private support files. If a later
                # file operation fails, Pi still never receives an inline token.
                providers[provider_id] = provider
                atomic_write_json(config_path, config)
                write_secret(secret_path, token)
                write_private_text(env_path, env_name)
            finally:
                os.close(lock_fd)
        else:
            config = read_config(config_path)
            existing = config["providers"].get(provider_id)
            if existing is not None and existing != provider:
                fail("provider-conflict")
        print(f"Готово: каталог получен; моделей: {len(models)}; генерация не проверена.")
        print(f"Конфигурация: {config_path}")
        print(f"Запуск Pi с защищённым окружением: {sys.executable} {Path(__file__).resolve()} --launch-pi")
        return 0
    except InstallerError:
        return 1
    except (EOFError, KeyboardInterrupt):
        print("Остановлено", file=sys.stderr)
        return 130
    except OSError:
        print("Ошибка: filesystem", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
