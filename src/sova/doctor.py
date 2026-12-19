"""Environment diagnostics for `python -m sova doctor`.

Does NOT load any AI model and does NOT stream frames from any camera.
Camera probes are non-blocking with a 2-second timeout each.
"""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.table import Table

from sova.config import ConfigError, config_hash, load_config

KEY_PACKAGES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("opencv-python", "cv2"),
    ("ultralytics", "ultralytics"),
    ("pyyaml", "yaml"),
    ("pyserial", "serial"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("tqdm", "tqdm"),
    ("rich", "rich"),
    ("torch", "torch"),
)

CAMERA_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4)
CAMERA_PROBE_TIMEOUT_S: float = 2.0


@dataclass(frozen=True)
class CheckResult:
    check: str
    status: str  # PASS | WARN | FAIL
    detail: str


def _check_os() -> CheckResult:
    return CheckResult("OS", "PASS", f"{platform.system()} {platform.release()} ({platform.platform()})")


def _check_python() -> CheckResult:
    vi = sys.version_info
    ver_str = f"{vi.major}.{vi.minor}.{vi.micro} ({sys.executable})"
    if (3, 10) <= (vi.major, vi.minor) <= (3, 12):
        return CheckResult("Python", "PASS", ver_str)
    if (vi.major, vi.minor) == (3, 13):
        return CheckResult("Python", "WARN", f"{ver_str} (spec asks for 3.10-3.12)")
    return CheckResult("Python", "FAIL", f"{ver_str} (unsupported; expected 3.10-3.12)")


def _check_packages() -> list[CheckResult]:
    results: list[CheckResult] = []
    for pkg_name, import_name in KEY_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "unknown")
            results.append(CheckResult(f"pkg: {pkg_name}", "PASS", str(version)))
        except Exception as exc:
            results.append(CheckResult(f"pkg: {pkg_name}", "FAIL", f"import failed: {exc}"))
    return results


def _check_torch_device() -> CheckResult:
    try:
        import torch

        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            return CheckResult("torch device", "PASS", f"cuda ({dev_name})")
        return CheckResult("torch device", "PASS", "cpu (cuda not available)")
    except Exception as exc:
        return CheckResult("torch device", "FAIL", f"torch check failed: {exc}")


def _probe_single_camera(index: int, timeout_s: float = CAMERA_PROBE_TIMEOUT_S) -> tuple[str, str]:
    """Probe a single camera index in an isolated subprocess with a hard timeout."""
    code = (
        "import sys, cv2; "
        f"cap = cv2.VideoCapture({index}); "
        "ok = cap.isOpened(); "
        "cap.release() if ok else None; "
        "sys.exit(0 if ok else 3)"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "WARN", f"timed out after {timeout_s:.1f}s"
    except Exception as exc:
        return "WARN", f"probe error: {exc}"

    if proc.returncode == 0:
        return "PASS", "available"
    if proc.returncode == 3:
        return "WARN", "not detected"
    stderr_summary = (proc.stderr or "").strip().splitlines()
    detail = stderr_summary[-1] if stderr_summary else f"exit code {proc.returncode}"
    return "WARN", detail


def _check_cameras(indices: Sequence[int] = CAMERA_INDICES) -> CheckResult:
    found: list[str] = []
    timed_out: list[str] = []
    for idx in indices:
        status, detail = _probe_single_camera(idx)
        if status == "PASS":
            found.append(str(idx))
        elif "timed out" in detail:
            timed_out.append(str(idx))
    if found:
        suffix = f"; timed out: {', '.join(timed_out)}" if timed_out else ""
        return CheckResult("cameras (0-4)", "PASS", f"available index(es): {', '.join(found)}{suffix}")
    suffix = f" (timed out: {', '.join(timed_out)})" if timed_out else ""
    return CheckResult("cameras (0-4)", "WARN", f"no camera detected on indices 0-4{suffix}")


def _check_serial_ports() -> CheckResult:
    try:
        from serial.tools import list_ports

        ports = list(list_ports.comports())
    except Exception as exc:
        return CheckResult("serial ports", "FAIL", f"enumeration failed: {exc}")

    if not ports:
        return CheckResult("serial ports", "WARN", "none detected")
    desc = ", ".join(f"{p.device} ({p.description})" for p in ports)
    return CheckResult("serial ports", "PASS", desc)


def _check_disk_space(target_dir: Path | None = None) -> CheckResult:
    path = target_dir if target_dir is not None else Path.cwd()
    usage = shutil.disk_usage(path)
    free_gb = usage.free / (1024**3)
    total_gb = usage.total / (1024**3)
    status = "PASS" if free_gb >= 5.0 else ("WARN" if free_gb >= 1.0 else "FAIL")
    return CheckResult("free disk space", status, f"{free_gb:.1f} GB free / {total_gb:.1f} GB total")


def _check_config(
    config_path: str | Path | None = None,
    override_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> CheckResult:
    try:
        cfg = load_config(config_path=config_path, override_path=override_path, overrides=overrides)
        digest = config_hash(cfg)
        return CheckResult(
            "config validity",
            "PASS",
            f"valid (traffic_side={cfg.traffic_side}, hash={digest})",
        )
    except ConfigError as exc:
        return CheckResult("config validity", "FAIL", str(exc))
    except Exception as exc:
        return CheckResult("config validity", "FAIL", f"unexpected error: {exc}")


def collect_checks(
    config_path: str | Path | None = None,
    override_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> list[CheckResult]:
    checks: list[CheckResult] = [
        _check_os(),
        _check_python(),
    ]
    checks.extend(_check_packages())
    checks.append(_check_torch_device())
    checks.append(_check_cameras())
    checks.append(_check_serial_ports())
    checks.append(_check_disk_space())
    checks.append(_check_config(config_path, override_path, overrides))
    return checks


def run_doctor(
    config_path: str | Path | None = None,
    override_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> int:
    console = Console()
    checks = collect_checks(config_path=config_path, override_path=override_path, overrides=overrides)

    table = Table(title="SOVA Doctor")
    table.add_column("Check", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Detail")

    style_map = {"PASS": "green", "WARN": "yellow", "FAIL": "red"}
    has_fail = False
    for item in checks:
        if item.status == "FAIL":
            has_fail = True
        color = style_map.get(item.status, "white")
        table.add_row(item.check, f"[{color}]{item.status}[/{color}]", item.detail)

    console.print(table)
    return 1 if has_fail else 0
