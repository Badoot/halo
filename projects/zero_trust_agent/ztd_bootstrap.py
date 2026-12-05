"""Headless isolated ztd Gateway bootstrap and teardown for Halo episodes."""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ZTD_BIN = "ztd"

_SSH_AGENT_PID_RE = re.compile(r"SSH_AGENT_PID=(\d+)")


def allocate_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP socket on ``host`` and return the assigned port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def resolve_ztd_binary(ztd_bin: str | None = None) -> str:
    """Resolve the ztd binary path, failing closed if missing or non-executable."""
    candidate = ztd_bin or os.environ.get("ZTD_BIN") or DEFAULT_ZTD_BIN
    resolved = shutil.which(candidate) if os.path.sep not in candidate else candidate
    if not resolved or not os.access(resolved, os.X_OK):
        raise FileNotFoundError(f"ztd binary not found or not executable: {candidate!r}")
    return resolved


@dataclass
class ZtdGatewayHandle:
    """Running isolated ztd Gateway + throwaway ssh-agent lifecycle handle."""

    runtime_root: Path
    gateway_dir: Path
    agent_dir: Path
    logs_dir: Path
    http_port: int
    https_port: int
    ztd_bin: str
    env: dict[str, str]
    agent_pid: int | None = None
    _stopped: bool = field(default=False, init=False, repr=False)

    @property
    def endpoint(self) -> str:
        return f"127.0.0.1:{self.http_port}"

    def mcp_stdio_command(self) -> tuple[str, list[str], dict[str, str], str]:
        """Return ``(command, args, env, cwd)`` for ``ztd mcp stdio`` against this Gateway."""
        return (
            self.ztd_bin,
            ["-e", self.endpoint, "-p", str(self.https_port), "mcp", "stdio"],
            dict(self.env),
            str(self.gateway_dir),
        )

    def check_health(self, timeout_s: float = 10.0) -> dict[str, Any]:
        """Query ``ztd gw status --json`` and verify returncode == 0, raising on failure."""
        proc = subprocess.run(
            [self.ztd_bin, "-e", self.endpoint, "-p", str(self.https_port), "gw", "status", "--json"],
            cwd=str(self.gateway_dir),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ztd gw status failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        text = proc.stdout.strip()
        if not text:
            return {"healthy": True}
        if text.startswith("{"):
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"ztd gw status returned invalid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise RuntimeError(f"ztd gw status returned unexpected payload type: {type(payload).__name__}")
            return payload
        return {"healthy": True, "status_text": text}

    def stop(self) -> None:
        """Stop the isolated Gateway, kill the throwaway ssh-agent, and remove ephemeral state."""
        if self._stopped:
            return
        self._stopped = True
        with contextlib.suppress(OSError):
            subprocess.run(
                [self.ztd_bin, "-e", self.endpoint, "-p", str(self.https_port), "gw", "stop"],
                cwd=str(self.gateway_dir),
                env=self.env,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
        if self.agent_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(self.agent_pid, signal.SIGTERM)
        sock_path = self.agent_dir / "agent.sock"
        if sock_path.exists():
            sock_path.unlink(missing_ok=True)
        shutil.rmtree(self.gateway_dir / ".ztd", ignore_errors=True)

    def __enter__(self) -> ZtdGatewayHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def _start_throwaway_ssh_agent(agent_dir: Path, base_env: dict[str, str]) -> tuple[int, Path]:
    """Start an isolated ssh-agent with a single ephemeral Ed25519 key (never touching host keys)."""
    sock_path = agent_dir / "agent.sock"
    sock_path.unlink(missing_ok=True)

    proc = subprocess.run(
        ["ssh-agent", "-a", str(sock_path), "-s"],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ssh-agent failed (rc={proc.returncode}): {proc.stderr.strip()}")
    match = _SSH_AGENT_PID_RE.search(proc.stdout)
    if not match:
        raise RuntimeError(f"ssh-agent did not report SSH_AGENT_PID: {proc.stdout!r}")
    agent_pid = int(match.group(1))

    agent_env = {**base_env, "SSH_AUTH_SOCK": str(sock_path)}
    key_path = agent_dir / "ephemeral_key"
    key_pub = agent_dir / "ephemeral_key.pub"
    try:
        keygen = subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "ztd-halo-throwaway", "-f", str(key_path)],
            env=agent_env,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if keygen.returncode != 0:
            raise RuntimeError(f"ssh-keygen failed (rc={keygen.returncode}): {keygen.stderr.strip()}")
        add_proc = subprocess.run(
            ["ssh-add", "-q", str(key_path)],
            env=agent_env,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if add_proc.returncode != 0:
            raise RuntimeError(f"ssh-add failed (rc={add_proc.returncode}): {add_proc.stderr.strip()}")
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            os.kill(agent_pid, signal.SIGTERM)
        raise
    finally:
        key_path.unlink(missing_ok=True)
        key_pub.unlink(missing_ok=True)

    return agent_pid, sock_path


def start_isolated_gateway(
    runtime_root: str | Path | None = None,
    *,
    ztd_bin: str | None = None,
    posture: str = "doctrine",
    doctrine_dir: str | Path | None = None,
    http_port: int | None = None,
    https_port: int | None = None,
    register_atexit: bool = True,
) -> ZtdGatewayHandle:
    """Start an isolated ztd Gateway, run ``ztd login cli``, verify health, and register teardown."""
    binary = resolve_ztd_binary(ztd_bin)
    root_value = runtime_root or os.environ.get("ZTD_HALO_RUNTIME_ROOT")
    if not root_value:
        raise ValueError("runtime_root (or ZTD_HALO_RUNTIME_ROOT) is required for an isolated ztd Gateway")
    resolved_doctrine_dir: Path | None = None
    doctrine_value = doctrine_dir or os.environ.get("ZTD_HALO_DOCTRINE_DIR")
    if doctrine_value:
        resolved_doctrine_dir = Path(doctrine_value).resolve()
        if not resolved_doctrine_dir.is_dir():
            raise FileNotFoundError(f"ztd doctrine_dir does not exist or is not a directory: {resolved_doctrine_dir}")
    root = Path(root_value).resolve()
    gateway_dir = root / "gateway"
    agent_dir = root / "agent"
    logs_dir = root / "logs"

    # Clean up any leftover sealed .ztd from an aborted prior run in this temp root.
    shutil.rmtree(gateway_dir / ".ztd", ignore_errors=True)
    gateway_dir.mkdir(parents=True, exist_ok=True)
    agent_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(agent_dir, 0o700)
    logs_dir.mkdir(parents=True, exist_ok=True)

    base_env = dict(os.environ)
    agent_pid, sock_path = _start_throwaway_ssh_agent(agent_dir, base_env)

    isolated_env = {
        **base_env,
        "SSH_AUTH_SOCK": str(sock_path),
        "DBUS_SESSION_BUS_ADDRESS": f"unix:path={agent_dir / 'no-bus'}",
        "DISPLAY": "",
        "WAYLAND_DISPLAY": "",
        "BROWSER": "true",
    }

    hp = http_port if http_port is not None else allocate_free_port()
    hsp = https_port if https_port is not None else allocate_free_port()

    handle = ZtdGatewayHandle(
        runtime_root=root,
        gateway_dir=gateway_dir,
        agent_dir=agent_dir,
        logs_dir=logs_dir,
        http_port=hp,
        https_port=hsp,
        ztd_bin=binary,
        env=isolated_env,
        agent_pid=agent_pid,
    )

    try:
        gw_start_cmd = [
            binary,
            "gw",
            "start",
            "--http-port",
            str(hp),
            "--https-port",
            str(hsp),
            "--listen-host",
            "127.0.0.1",
            "--cert-mode",
            "localhost",
            "--posture",
            posture,
            "--eval-explorer=false",
            "--accept-unrecoverable",
        ]
        if resolved_doctrine_dir is not None:
            gw_start_cmd.extend(["--doctrine-dir", str(resolved_doctrine_dir)])
        start_proc = subprocess.run(
            gw_start_cmd,
            cwd=str(gateway_dir),
            env=isolated_env,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        (logs_dir / "gw-start.log").write_text(
            start_proc.stdout + ("\n" + start_proc.stderr if start_proc.stderr else ""), encoding="utf-8"
        )
        if start_proc.returncode != 0:
            raise RuntimeError(
                f"ztd gw start failed (rc={start_proc.returncode}): "
                f"{start_proc.stderr.strip() or start_proc.stdout.strip()}"
            )

        login_proc = subprocess.run(
            [binary, "-e", handle.endpoint, "-p", str(hsp), "login", "cli"],
            cwd=str(gateway_dir),
            env=isolated_env,
            capture_output=True,
            text=True,
            timeout=20.0,
            check=False,
        )
        (logs_dir / "login.log").write_text(
            login_proc.stdout + ("\n" + login_proc.stderr if login_proc.stderr else ""), encoding="utf-8"
        )
        if login_proc.returncode != 0:
            raise RuntimeError(
                f"ztd login cli failed (rc={login_proc.returncode}): "
                f"{login_proc.stderr.strip() or login_proc.stdout.strip()}"
            )

        handle.check_health()
    except BaseException:
        handle.stop()
        raise

    if register_atexit:
        atexit.register(handle.stop)
    return handle
