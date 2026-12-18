#!/usr/bin/env python3
"""Remote execution context for hygon-hip-kernel-optimizer.

When SKILL_SSH_HOST and/or SKILL_DOCKER_CONTAINER are set, all GPU-side
operations (compile, benchmark, profile, binary detection) are redirected
to the remote target.  If neither variable is set, everything runs locally.

Environment variables
---------------------
SKILL_SSH_HOST         e.g.  user@host.example.com
SKILL_DOCKER_CONTAINER e.g.  your-container
SKILL_REMOTE_WORKDIR   working directory inside the container (default: /tmp/skill_work)

Usage inside other scripts
--------------------------
    from remote_ctx import rctx

    # Run a command where the kernel executes
    rc, stdout, stderr = rctx.run(["hipprof", "--version"])

    # Check if a binary exists on the execution host
    path = rctx.which("hipprof")          # returns path string or None
    exists = rctx.isfile("/opt/dtk/bin/hipprof")

    # Sync a local file to the remote workdir, run a command, pull result back
    rctx.push("/local/kernel.cu", "/remote/kernel.cu")
    rctx.pull("/remote/bench.json", "/local/bench.json")
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


class RemoteCtx:
    """Thin wrapper that routes execution to SSH+docker or local."""

    def __init__(self) -> None:
        self.ssh_host: str = os.environ.get("SKILL_SSH_HOST", "").strip()
        self.container: str = os.environ.get("SKILL_DOCKER_CONTAINER", "").strip()
        self.remote_workdir: str = os.environ.get("SKILL_REMOTE_WORKDIR", "/tmp/skill_work").strip()
        self._is_remote = bool(self.ssh_host or self.container)

    @property
    def is_remote(self) -> bool:
        return self._is_remote

    def _wrap_cmd(self, cmd: list[str]) -> list[str]:
        """Wrap cmd for remote execution if needed."""
        if not self._is_remote:
            return cmd
        inner = " ".join(shlex.quote(str(c)) for c in cmd)
        if self.container:
            inner = f"docker exec {shlex.quote(self.container)} bash -c {shlex.quote(inner)}"
        if self.ssh_host:
            return ["ssh", self.ssh_host, inner]
        # docker-only (same host)
        return ["bash", "-c", inner]

    def run(
        self,
        cmd: list[str],
        *,
        capture_output: bool = True,
        timeout: int = 120,
        env: dict | None = None,
        **kw,
    ) -> tuple[int, str, str]:
        """Run cmd on the execution host; return (rc, stdout, stderr)."""
        wrapped = self._wrap_cmd(cmd)
        try:
            r = subprocess.run(
                wrapped,
                capture_output=capture_output,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="ignore",
                env=env,
                **kw,
            )
            return r.returncode, r.stdout or "", r.stderr or ""
        except subprocess.TimeoutExpired:
            return -1, "", f"timeout after {timeout}s: {cmd}"
        except FileNotFoundError as exc:
            return -1, "", str(exc)

    def run_show(self, cmd: list[str], *, timeout: int = 900) -> int:
        """Run cmd printing output live; return rc. Used for long-running builds."""
        wrapped = self._wrap_cmd(cmd)
        print(f"[remote_ctx] {' '.join(wrapped)}", file=sys.stderr)
        r = subprocess.run(wrapped, text=True, timeout=timeout, encoding="utf-8", errors="ignore")
        return r.returncode

    def which(self, name: str) -> str | None:
        """Return absolute path of `name` on the execution host, or None."""
        if not self._is_remote:
            return shutil.which(name)
        rc, out, _ = self.run(["which", name], timeout=10)
        path = out.strip()
        return path if rc == 0 and path else None

    def isfile(self, path: str) -> bool:
        """Return True if `path` exists as a regular file on the execution host."""
        if not self._is_remote:
            return os.path.isfile(path)
        rc, _, _ = self.run(["test", "-f", path], timeout=10)
        return rc == 0

    def isdir(self, path: str) -> bool:
        if not self._is_remote:
            return os.path.isdir(path)
        rc, _, _ = self.run(["test", "-d", path], timeout=10)
        return rc == 0

    def push(self, local_path: str, remote_path: str) -> None:
        """Copy local file to execution host path."""
        if not self._is_remote:
            if os.path.abspath(local_path) != os.path.abspath(remote_path):
                Path(remote_path).parent.mkdir(parents=True, exist_ok=True)
                import shutil as _sh
                _sh.copy2(local_path, remote_path)
            return
        # scp to ssh host, then docker cp if container
        if self.ssh_host:
            tmp = f"/tmp/_skill_push_{Path(local_path).name}"
            subprocess.run(["scp", local_path, f"{self.ssh_host}:{tmp}"], check=True, timeout=60)
            if self.container:
                rc, _, err = self.run(["mkdir", "-p", str(Path(remote_path).parent)])
                rc2, _, err2 = self.run_show(
                    ["docker", "cp", tmp, f"{self.container}:{remote_path}"]
                    if not self.container else []
                ) if False else (0, "", "")
                # Use docker cp via ssh
                inner = (
                    f"mkdir -p {shlex.quote(str(Path(remote_path).parent))} && "
                    f"docker cp {shlex.quote(tmp)} "
                    f"{shlex.quote(self.container)}:{shlex.quote(remote_path)}"
                )
                subprocess.run(["ssh", self.ssh_host, inner], check=True, timeout=60)
            else:
                inner = (
                    f"mkdir -p {shlex.quote(str(Path(remote_path).parent))} && "
                    f"cp {shlex.quote(tmp)} {shlex.quote(remote_path)}"
                )
                subprocess.run(["ssh", self.ssh_host, inner], check=True, timeout=60)
        else:
            # container only on same host
            Path(remote_path).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["docker", "cp", local_path, f"{self.container}:{remote_path}"],
                check=True, timeout=60,
            )

    def pull(self, remote_path: str, local_path: str) -> None:
        """Copy file from execution host to local path."""
        if not self._is_remote:
            if os.path.abspath(remote_path) != os.path.abspath(local_path):
                Path(local_path).parent.mkdir(parents=True, exist_ok=True)
                import shutil as _sh
                _sh.copy2(remote_path, local_path)
            return
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        if self.ssh_host:
            tmp = f"/tmp/_skill_pull_{Path(remote_path).name}"
            if self.container:
                inner = f"docker cp {shlex.quote(self.container)}:{shlex.quote(remote_path)} {shlex.quote(tmp)}"
                subprocess.run(["ssh", self.ssh_host, inner], check=True, timeout=60)
            else:
                inner = f"cp {shlex.quote(remote_path)} {shlex.quote(tmp)}"
                subprocess.run(["ssh", self.ssh_host, inner], check=True, timeout=60)
            subprocess.run(["scp", f"{self.ssh_host}:{tmp}", local_path], check=True, timeout=60)
        else:
            subprocess.run(
                ["docker", "cp", f"{self.container}:{remote_path}", local_path],
                check=True, timeout=60,
            )

    def mkdirs(self, path: str) -> None:
        """mkdir -p on execution host."""
        if not self._is_remote:
            os.makedirs(path, exist_ok=True)
            return
        self.run(["mkdir", "-p", path], timeout=10)

    def find_xcu(self) -> str | None:
        """Find xcu binary on the execution host."""
        candidates = (
            "/opt/xcompute-4.4.4/XCompute/bin/xcu",
            "/opt/xcompute/XCompute/bin/xcu",
            "/opt/xcompute/bin/xcu",
        )
        env_path = os.environ.get("XCU_BIN_PATH", "").strip()
        if env_path and self.isfile(env_path):
            return env_path
        found = self.which("xcu")
        if found:
            return found
        for c in candidates:
            if self.isfile(c):
                return c
        return None

    def find_hipprof(self) -> str | None:
        """Find hipprof binary on the execution host."""
        found = self.which("hipprof")
        if found:
            return found
        for candidate in ("/opt/dtk/bin/hipprof", "/opt/dtk-26.04/hip/bin/hipprof"):
            if self.isfile(candidate):
                return candidate
        return None

    def find_hipcc(self) -> str | None:
        found = self.which("hipcc")
        if found:
            return found
        for candidate in ("/opt/dtk/bin/hipcc",):
            if self.isfile(candidate):
                return candidate
        return None

    def __repr__(self) -> str:
        if not self._is_remote:
            return "RemoteCtx(local)"
        parts = []
        if self.ssh_host:
            parts.append(f"ssh={self.ssh_host}")
        if self.container:
            parts.append(f"docker={self.container}")
        return f"RemoteCtx({', '.join(parts)})"


# Module-level singleton — imported by all other scripts
rctx = RemoteCtx()
