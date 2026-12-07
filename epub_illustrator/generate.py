"""Optional image rendering through local ComfyUI runners.

Uses the qwen21edit runner (reference image keeps style consistent) when a
reference image is supplied, otherwise the qwen21t2i runner. Runner scripts
come from the Hermes skills directory; override with runner_dir.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_RUNNER_DIR = Path(
    r"C:\Users\kanet\AppData\Local\hermes\skills"
)


def _runner_paths(runner_dir: Path | None):
    base = runner_dir or DEFAULT_RUNNER_DIR
    return base / "qwen21edit" / "scripts" / "qwen21edit.py", \
        base / "qwen21t2i" / "scripts" / "qwen21t2i.py"


def comfy_up(host: str = "http://127.0.0.1:8188", timeout: int = 5) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(host + "/system_stats", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def render(prompt: str, out_dir: Path, prefix: str, *,
           reference: str | None = None, host: str = "http://127.0.0.1:8188",
           runner_dir: Path | None = None, aspect: str | None = None,
           megapixels: float | None = None, steps: int | None = None,
           timeout_s: int = 1200) -> dict | None:
    """Render one prompt. Returns the runner's JSON result or None on failure."""
    edit_runner, t2i_runner = _runner_paths(runner_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if reference and edit_runner.exists():
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                         encoding="utf-8") as f:
            f.write(prompt)
            prompt_file = f.name
        cmd = [sys.executable, str(edit_runner), "--prompt-file", prompt_file,
               "--ref", reference, "--out", str(out_dir), "--prefix", prefix,
               "--host", host]
    elif t2i_runner.exists():
        cmd = [sys.executable, str(t2i_runner), prompt,
               "--out", str(out_dir), "--host", host]
        if aspect:
            cmd += ["--aspect", aspect]
        if megapixels:
            cmd += ["--megapixels", str(megapixels)]
    else:
        return None
    if steps:
        cmd += ["--steps", str(steps)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    if proc.returncode != 0:
        return {"status": "error", "error": proc.stderr[-500:]}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"status": "ok", "raw": proc.stdout[-500:]}