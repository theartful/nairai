"""
nairAI launcher: start services from a deployment YAML, respect dependencies, verify health.

Usage:
  python -m nairAI.main [--config path]
  python nairAI/main.py --config nairAI/config/medgemma.yaml

Loads the config YAML, topologically sorts services by dependencies, starts each in order,
polls GET {base_url}/health until healthy (or timeout), then reports when all are up.
Then waits for Ctrl+C (SIGINT) or SIGTERM; on cancel, terminates all child services and exits.
Child stdout/stderr are forwarded to the parent (user).
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

try:
    import requests
except ImportError:
    requests = None


# -----------------------------------------------------------------------------
# Discovery: available runnable server modules under nairAI
# -----------------------------------------------------------------------------
def _nairai_root() -> Path:
    return Path(__file__).resolve().parent


def discover_services() -> dict[str, dict]:
    """Scan nairAI/services and nairAI/mock for runnable server modules (have app + uvicorn in __main__)."""
    root = _nairai_root()
    out: dict[str, dict] = {}
    for subdir in ("services", "mock"):
        d = root / subdir
        if not d.is_dir():
            continue
        for f in d.glob("*.py"):
            if f.name.startswith("_"):
                continue
            stem = f.stem
            # Heuristic: module is runnable if it looks like a server (we don't import here)
            if subdir == "services":
                mod = f"nairAI.services.{stem}"
            else:
                mod = f"nairAI.mock.{stem}"
            out[stem] = {"module": mod, "path": str(f)}
    return out


# -----------------------------------------------------------------------------
# Config and topology
# -----------------------------------------------------------------------------
def _load_config(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    if yaml is None:
        raise RuntimeError("PyYAML is required; install with: pip install pyyaml")
    raw = yaml.safe_load(path.read_text())
    if not raw or "services" not in raw:
        raise ValueError("Config must contain 'services' list")
    return raw["services"]


def _topological_order(services: list[dict]) -> list[dict]:
    """Order services so dependencies come first. Names must be unique."""
    by_name = {s["name"]: s for s in services}
    for s in services:
        for dep in s.get("dependencies") or []:
            if dep not in by_name:
                raise ValueError(f"Unknown dependency: {dep}")
    order: list[dict] = []
    seen: set[str] = set()

    def visit(name: str) -> None:
        if name in seen:
            return
        s = by_name[name]
        for dep in s.get("dependencies") or []:
            visit(dep)
        seen.add(name)
        order.append(s)

    for s in services:
        visit(s["name"])
    return order


def _args_to_argv(args: dict) -> list[str]:
    """Convert args dict to argv: --key value; keys as kebab-case."""
    argv = []
    for k, v in args.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        elif v is not None and v is not False:
            argv.append(flag)
            argv.append(str(v))
    return argv


def _health_url(host: str, port: int) -> str:
    if host in ("0.0.0.0", ""):
        host = "127.0.0.1"
    return f"http://{host}:{port}/health"


def _wait_healthy(url: str, timeout_sec: float = 60, interval: float = 1.0) -> bool:
    if requests is None:
        raise RuntimeError("requests is required; install with: pip install requests")
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            r = requests.get(url, timeout=2)
            if r.ok:
                return True
        except Exception:
            pass
        time.sleep(interval)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch nairAI services from YAML config and verify health.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_nairai_root() / "config" / "medgemma.yaml",
        help="Path to deployment YAML (default: config/medgemma.yaml under nairAI)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered service modules and exit.",
    )
    parser.add_argument(
        "--health-timeout",
        type=float,
        default=60.0,
        help="Seconds to wait per service /health (default: 60)",
    )
    args = parser.parse_args()

    if args.list:
        for name, info in sorted(discover_services().items()):
            print(f"  {name}: {info['module']}")
        return 0

    config_path = args.config
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    services = _load_config(config_path)
    ordered = _topological_order(services)

    # Ensure nairAI is on PYTHONPATH so "python -m nairAI.xxx" works
    root = _nairai_root()
    parent = str(root.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)

    try:
        import subprocess
    except ImportError:
        subprocess = None
    if not subprocess:
        print("subprocess required", file=sys.stderr)
        return 1

    processes: list[tuple[dict, object]] = []  # (service_config, Popen)

    for svc in ordered:
        name = svc["name"]
        module = svc.get("module")
        if not module:
            print(f"[{name}] missing 'module' in config", file=sys.stderr)
            _terminate_all(processes)
            return 1
        cmd = [sys.executable, "-m", module] + _args_to_argv(svc.get("args") or {})
        proc = subprocess.Popen(
            cmd,
            cwd=root.parent,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        processes.append((svc, proc))

        args_dict = svc.get("args") or {}
        host = args_dict.get("host", "0.0.0.0")
        port = args_dict.get("port")
        if port is None:
            print(f"[{name}] no 'port' in args; cannot check health", file=sys.stderr)
            _terminate_all(processes)
            return 1
        url = _health_url(host, int(port))
        print(f"[{name}] started, waiting for {url} ...", flush=True)
        if not _wait_healthy(url, timeout_sec=args.health_timeout):
            print(f"[{name}] health check failed (timeout).", file=sys.stderr)
            _terminate_all(processes)
            return 1
        print(f"[{name}] healthy", flush=True)

    print("System fully operational. Press Ctrl+C to stop all services.", flush=True)

    def _on_signal(signum: int, frame: object) -> None:
        sig_name = "SIGTERM" if signum == signal.SIGTERM else "SIGINT"
        print(f"\n[{sig_name}] Shutting down all services...", flush=True)
        _terminate_all(processes)
        sys.exit(130 if signum == signal.SIGINT else 143)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    while True:
        time.sleep(3600)


def _terminate_all(processes: list) -> None:
    import subprocess as _subprocess
    for _svc, proc in processes:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except _subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
