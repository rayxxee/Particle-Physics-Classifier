"""
Colab Pro CLI runner for GPU-accelerated training, HPO, and PyTorch Geometric tests.

Wraps the `google-colab-cli` binary installed in WSL Ubuntu (`/home/rayyan/.local/bin/colab`)
and always tears down provisioned VMs on completion or failure.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tarfile
from pathlib import Path
from typing import Iterable

from src.utils.logging_config import get_logger

log = get_logger(__name__)

DEFAULT_WSL_COLAB = "/home/rayyan/.local/bin/colab"
DEFAULT_WSL_DISTRO = "Ubuntu"


class ColabRunner:
    """Wrapper around `google-colab-cli` (via WSL Ubuntu on Windows or native Linux)."""

    def __init__(
        self,
        colab_bin: str = DEFAULT_WSL_COLAB,
        wsl_distro: str = DEFAULT_WSL_DISTRO,
        workspace_dir: str | Path = ".",
    ) -> None:
        self.colab_bin = colab_bin
        self.wsl_distro = wsl_distro
        self.workspace_dir = Path(workspace_dir).resolve()

    def _run(
        self,
        cmd: str,
        check: bool = True,
        timeout: int = 3600,
        stream: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        if os.name == "nt":
            full_cmd = ["wsl", "-d", self.wsl_distro, "--", "bash", "-lc", cmd]
        else:
            full_cmd = ["bash", "-lc", cmd]

        log.info("Running Colab CLI command", cmd=cmd)
        proc = subprocess.run(
            full_cmd,
            capture_output=not stream,
            text=True,
            timeout=timeout,
        )
        if check and proc.returncode != 0:
            out = proc.stdout or ""
            err = proc.stderr or ""
            raise RuntimeError(
                f"Colab command failed ({proc.returncode}): {cmd}\n"
                f"STDOUT: {out}\nSTDERR: {err}"
            )
        return proc

    def to_wsl_path(self, path: str | Path) -> str:
        """Convert a Windows path to a WSL `/mnt/<drive>/...` path."""
        p = Path(path).resolve()
        if os.name != "nt":
            return str(p)
        drive = p.drive.rstrip(":").lower()
        rest = p.as_posix().split(":", 1)[-1]
        return f"/mnt/{drive}{rest}"

    def list_sessions(self) -> str:
        return self._run(f"{self.colab_bin} sessions", check=False).stdout

    def usage(self) -> str:
        return self._run(f"{self.colab_bin} usage", check=False).stdout

    def provision(
        self,
        session: str = "ppc-gpu",
        gpu_priority: Iterable[str] = ("L4", "T4", "A100"),
    ) -> str:
        """Provision a Colab GPU session, falling back across GPU tiers if needed."""
        errors: list[str] = []
        for gpu in gpu_priority:
            res = self._run(
                f"{self.colab_bin} new -s {session} --gpu {gpu}",
                check=False,
                timeout=300,
            )
            if res.returncode == 0:
                log.info("Colab GPU session provisioned", session=session, gpu=gpu)
                return gpu
            errors.append(f"{gpu}: {res.stderr.strip() or res.stdout.strip()}")
        raise RuntimeError(f"Failed to provision Colab GPU session {session}: {errors}")

    def stop(self, session: str = "ppc-gpu") -> None:
        """Stop and release the Colab VM session."""
        res = self._run(f"{self.colab_bin} stop -s {session}", check=False, timeout=120)
        log.info("Colab session stopped", session=session, rc=res.returncode)

    def exec_code(self, session: str, python_code: str, timeout: int = 3600) -> str:
        """Execute inline Python code on the Colab VM via stdin."""
        cmd = f"{self.colab_bin} exec -s {session} --timeout 0"
        if os.name == "nt":
            full_cmd = ["wsl", "-d", self.wsl_distro, "--", "bash", "-lc", cmd]
        else:
            full_cmd = ["bash", "-lc", cmd]
        proc = subprocess.run(
            full_cmd,
            input=python_code,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Colab exec failed ({proc.returncode}): {proc.stderr or proc.stdout}"
            )
        return proc.stdout

    def exec_script(
        self,
        session: str,
        script_path: str | Path,
        timeout: int = 3600,
        stream: bool = True,
    ) -> str:
        """Execute a local Python script file on the Colab VM via `colab exec -f`."""
        wsl_script = self.to_wsl_path(script_path)
        cmd = f"{self.colab_bin} exec -s {session} --timeout 0 -f '{wsl_script}'"
        res = self._run(cmd, check=True, timeout=timeout, stream=stream)
        return res.stdout or ""

    def upload(self, session: str, local_path: str | Path, remote_path: str) -> None:
        wsl_local = self.to_wsl_path(local_path)
        self._run(
            f"{self.colab_bin} upload -s {session} '{wsl_local}' '{remote_path}'",
            check=True,
            timeout=600,
        )

    def download(self, session: str, remote_path: str, local_path: str | Path) -> None:
        wsl_local = self.to_wsl_path(local_path)
        self._run(
            f"{self.colab_bin} download -s {session} '{remote_path}' '{wsl_local}'",
            check=True,
            timeout=600,
        )

    def export_log(self, session: str, output_path: str | Path) -> None:
        wsl_out = self.to_wsl_path(output_path)
        self._run(
            f"{self.colab_bin} log -s {session} -o '{wsl_out}'",
            check=False,
            timeout=120,
        )

    def create_workspace_tarball(self, output_tar: str | Path) -> Path:
        """Package repo source/configs/tests/scripts cleanly (excluding large/temp dirs)."""
        out = Path(output_tar).resolve()
        exclude_dirs = {
            ".git",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "graphify-out",
            "node_modules",
            "mlruns",
            "data/raw",
            "data/processed",
            "models",
            "eval_output",
        }
        with tarfile.open(out, "w:gz") as tar:
            for item in self.workspace_dir.rglob("*"):
                rel = item.relative_to(self.workspace_dir)
                rel_posix = rel.as_posix()
                if any(
                    rel_posix == ex or rel_posix.startswith(ex + "/")
                    for ex in exclude_dirs
                ):
                    continue
                if item.name.startswith(".graphify") or item.suffix == ".pyc":
                    continue
                tar.add(item, arcname=rel_posix)
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Pro GPU Runner")
    parser.add_argument("action", choices=["sessions", "usage", "stop", "run-train"])
    parser.add_argument("--session", type=str, default="ppc-gpu")
    parser.add_argument("--gpu", type=str, default="A100")
    parser.add_argument("--script", type=str, default="scripts/colab_train_suite.py")
    args = parser.parse_args()

    runner = ColabRunner()
    if args.action == "sessions":
        print(runner.list_sessions())
    elif args.action == "usage":
        print(runner.usage())
    elif args.action == "stop":
        runner.stop(args.session)
    elif args.action == "run-train":
        tar_path = Path("ppc_repo.tar.gz")
        try:
            runner.provision(args.session, gpu_priority=(args.gpu, "T4", "L4"))
            runner.create_workspace_tarball(tar_path)
            runner.upload(args.session, tar_path, "/content/ppc_repo.tar.gz")
            runner.exec_script(args.session, args.script)
            runner.download(args.session, "/content/ppc_artifacts.tar.gz", "ppc_artifacts.tar.gz")
            runner.export_log(args.session, "notebooks/colab_pro_training_run.ipynb")
        finally:
            runner.stop(args.session)
            if tar_path.exists():
                tar_path.unlink()


if __name__ == "__main__":
    main()
