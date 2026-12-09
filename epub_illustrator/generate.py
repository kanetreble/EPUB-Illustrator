"""Optional image rendering through local ComfyUI runners.

Uses the qwen21edit runner (reference image keeps style consistent) when a
reference image is supplied, otherwise the qwen21t2i runner. Runner scripts
come from the Hermes skills directory; override with runner_dir.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_RUNNER_DIR = Path(
    r"C:\Users\kanet\AppData\Local\hermes\skills"
)


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")
    return s or "entity"


def resolve_sheet(name: str, sheets_dir: Path,
                  library: Path | None) -> str | None:
    """Existing sheet for `name`: this run's output folder first, then the
    shared library — so a character drawn once is reused, not regenerated.
    A library hit is mirrored into sheets_dir so the run's folder is
    self-contained. Returns the path, or None when nothing exists yet."""
    named = sheets_dir / (_slug(name) + ".png")
    if named.exists():
        return str(named)
    src = None
    if library:
        lib = library / (_slug(name) + ".png")
        if lib.exists():
            src = str(lib)
    if src is None:
        return None
    sheets_dir.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(src, named)
    except OSError:
        return src
    return str(named)


def save_named_sheet(src: str, sheets_dir: Path, name: str,
                     library: Path | None = None) -> str:
    """Store a freshly rendered sheet under the character's NAME in the
    output folder (easy to review), mirroring it into the shared library
    so later books/runs reuse it instead of redrawing. The runner's qwen_
    output is MOVED (renamed), not copied — no duplicate files left behind."""
    dest = sheets_dir / (_slug(name) + ".png")
    sheets_dir.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(src, dest)
        try:
            Path(src).unlink()   # rename semantics: drop the qwen_ original
        except OSError:
            pass                 # locked/odd path — leave the original alone
    except OSError:
        return src
    if library:
        try:
            library.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dest, library / dest.name)
        except OSError:
            pass
    return str(dest)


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


def _extract_image(stdout: str) -> str | None:
    """Pull the saved image path out of a runner's stdout.

    qwen21edit prints 'DONE {json-with-file}' lines; qwen21t2i prints one
    JSON object with outputs[0].file.
    """
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("DONE "):
            try:
                item = json.loads(line[5:])
            except json.JSONDecodeError:
                continue
            if item.get("file"):
                return item["file"]
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict):
        outs = data.get("outputs") or []
        if outs and isinstance(outs[0], dict):
            return outs[0].get("file") or outs[0].get("filename")
    return None


def render(prompt: str, out_dir: Path, prefix: str, *,
           reference: str | None = None, host: str = "http://127.0.0.1:8188",
           runner_dir: Path | None = None, aspect: str | None = None,
           megapixels: float | None = None, steps: int | None = None,
           seed: int | None = None, timeout_s: int = 1200) -> dict | None:
    """Render one prompt. Returns {'status': ..., 'file': ..., 'seed': ...}
    or None. The seed is RANDOMISED per generation unless one is given —
    every image gets its own draw."""
    edit_runner, t2i_runner = _runner_paths(runner_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if seed is None:
        seed = random.SystemRandom().randrange(2**53)
    if reference and edit_runner.exists():
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                         encoding="utf-8") as f:
            f.write(prompt)
            prompt_file = f.name
        cmd = [sys.executable, str(edit_runner), "--prompt-file", prompt_file,
               "--ref", reference, "--out", str(out_dir), "--prefix", prefix,
               "--host", host, "--seed", str(seed)]
        if aspect:
            # edit runner wants a plain A:B ratio, not the ResolutionSelector
            # vocabulary ("16:9 (Widescreen)" -> "16:9")
            cmd += ["--aspect", aspect.split(" (")[0]]
        if megapixels:
            cmd += ["--megapixels", str(megapixels)]
    elif t2i_runner.exists():
        cmd = [sys.executable, str(t2i_runner), prompt,
               "--out", str(out_dir), "--host", host, "--seed", str(seed)]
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
        return {"status": "timeout", "seed": seed}
    if proc.returncode != 0:
        return {"status": "error", "error": proc.stderr[-500:], "seed": seed}
    return {"status": "ok", "file": _extract_image(proc.stdout), "seed": seed}