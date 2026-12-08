"""Stdlib-only web UI for EPUB-Illustrator.

    python webui.py [--port 8371] [--open]

Serves webui.html (the UI) plus a small JSON API:

  POST /api/run          {settings...}      start a background job
  GET  /api/jobs                            job list summaries
  GET  /api/job?id=N                        full job state (log, results)
  GET  /api/file?path=C:\\...               serve a local file (images)

Paths are typed in the form (everything is local); the reference image path
is handed straight to the ComfyUI runner. Runs serialize behind one lock so
the LLM/ComfyUI are never hit by two jobs at once.
"""

from __future__ import annotations

import argparse
import itertools
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from epub_illustrator import chunker, generate, prompts
from epub_illustrator.epub import read_book
from epub_illustrator.llm import LLMError

HERE = Path(__file__).resolve().parent

JOBS: dict[int, dict] = {}
JOBS_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()  # one run at a time (shared LLM + ComfyUI)
_ids = itertools.count(1)


def _new_job() -> dict:
    return {"state": "queued", "phase": None, "log": [], "total": None,
            "results": [], "meta": None, "error": None, "out_dir": None}


def _log(job: dict, msg: str) -> None:
    with JOBS_LOCK:
        job["log"].append(msg)


def run_job(job: dict, settings: dict) -> None:
    """Entry point for the worker thread."""
    try:
        with RUN_LOCK:
            _run(job, settings)
        with JOBS_LOCK:
            job["state"] = "done"
            job["phase"] = None
    except Exception as e:  # surface everything in the UI
        with JOBS_LOCK:
            job["state"] = "error"
            job["phase"] = None
            job["error"] = f"{type(e).__name__}: {e}"
        _log(job, f"error: {job['error']}")


def _run(job: dict, s: dict) -> None:
    with JOBS_LOCK:
        job["state"] = "running"

    epub_path = Path(s.get("epub") or "")
    if not epub_path.is_file():
        raise FileNotFoundError(f"no such file: {epub_path}")

    out_dir = Path(s["out"]) if s.get("out") else \
        epub_path.with_suffix("").parent / (epub_path.stem + "_illustration")
    out_dir.mkdir(parents=True, exist_ok=True)
    with JOBS_LOCK:
        job["out_dir"] = str(out_dir)

    # 1. parse
    _log(job, f"Reading {epub_path.name} ...")
    book = read_book(str(epub_path))
    _log(job, f"title: {book.title}  author: {book.author or '?'}")
    _log(job, f"chapters: {len(book.chapters)}  words: {book.word_count:,}")

    # 2. chunk
    n = max(1, int(s.get("pages_per_image") or 3))
    min_pages, max_pages = (n - 1, n) if n >= 4 else (n, n)
    chunks = chunker.chunk_book(
        book, words_per_page=int(s.get("words_per_page") or 275),
        min_pages=min_pages, max_pages=max_pages)
    _log(job, f"chunks: {len(chunks)} "
              f"(~{min_pages}-{max_pages} pages each)")
    limit = int(s["limit"]) if s.get("limit") else None
    if limit:
        chunks = chunks[:limit]
        _log(job, f"limiting to first {len(chunks)} chunks")
    with JOBS_LOCK:
        job["total"] = len(chunks)

    # 3. style
    reference = (s.get("reference") or "").strip() or None
    style = (s.get("style") or "").strip() or None
    llm_url = (s.get("llm_url") or "").strip() or "http://127.0.0.1:9931"
    model = (s.get("model") or "").strip() or None
    use_llm = not s.get("no_llm")

    if use_llm and reference:
        with JOBS_LOCK:
            job["phase"] = "analyzing reference style"
        _log(job, f"analyzing reference image style ({reference}) ...")
        try:
            style = prompts.describe_style(llm_url, reference, model=model)
            _log(job, f"style: {style[:160]}")
        except LLMError as e:
            _log(job, f"warning: style analysis failed ({e}); continuing without")
    elif reference and not use_llm:
        _log(job, "warning: reference given but --no-llm; style not analyzed")

    # 4. prompts
    for i, ch in enumerate(chunks, 1):
        with JOBS_LOCK:
            job["phase"] = f"prompt {i}/{len(chunks)}"
        if use_llm:
            try:
                prompt = prompts.build_prompt(
                    llm_url, ch, book.title, style, model=model,
                    excerpt_chars=int(s.get("excerpt_chars") or 2500))
            except LLMError as e:
                _log(job, f"[{i}/{len(chunks)}] LLM error ({e}); heuristic fallback")
                prompt = prompts.heuristic_prompt(ch, style)
            if not prompt:
                prompt = prompts.heuristic_prompt(ch, style)
        else:
            prompt = prompts.heuristic_prompt(ch, style)
        item = {"id": i, "chapter": ch.chapter,
                "pages": [ch.page_start, ch.page_end],
                "word_count": ch.word_count, "prompt": prompt, "image": None}
        with JOBS_LOCK:
            job["results"].append(item)

    # 5. optional rendering
    if s.get("generate"):
        comfy = (s.get("comfy_host") or "").strip() or "http://127.0.0.1:8188"
        if not generate.comfy_up(comfy):
            _log(job, f"ComfyUI not reachable at {comfy}; skipping renders")
        else:
            images_dir = out_dir / "images"
            runner_dir = Path(s["runner_dir"]) if s.get("runner_dir") else None
            for r in list(job["results"]):
                with JOBS_LOCK:
                    job["phase"] = f"rendering image {r['id']}"
                _log(job, f"rendering image {r['id']} ...")
                res = generate.render(
                    r["prompt"], images_dir, f"chunk_{r['id']:03d}",
                    reference=reference, host=comfy, runner_dir=runner_dir,
                    aspect=(s.get("aspect") or "").strip() or None,
                    megapixels=float(s["megapixels"]) if s.get("megapixels") else None)
                if res and res.get("file"):
                    with JOBS_LOCK:
                        r["image"] = res["file"]
                    _log(job, f"  image {r['id']}: {res['file']}")
                elif res:
                    _log(job, f"  render issue: {res.get('status')} "
                              f"{(res.get('error') or '')[:120]}")

    # 6. write outputs (same as CLI)
    meta = {
        "book": {"title": book.title, "author": book.author,
                 "words": book.word_count, "chapters": len(book.chapters)},
        "settings": {
            "pages_per_image": n,
            "words_per_page": int(s.get("words_per_page") or 275),
            "style": style, "reference": reference,
            "llm": llm_url if use_llm else None,
            "chunks_total": len(chunks),
        },
        "generated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
    }
    with JOBS_LOCK:
        job["meta"] = meta
    (out_dir / "prompts.json").write_text(
        json.dumps({"meta": meta, "items": job["results"]}, indent=2,
                   ensure_ascii=False), encoding="utf-8")

    lines = [f"# {book.title} — illustration prompts", ""]
    if book.author:
        lines += [f"*{book.author}*", ""]
    if style:
        lines += [f"**Art style:** {style}", ""]
    lines += [f"{len(job['results'])} prompts "
              f"(~{n} pages each, {int(s.get('words_per_page') or 275)} wpp)", ""]
    for r in job["results"]:
        lines += [f"## {r['id']}. {r['chapter']} "
                  f"(pp. {r['pages'][0]}–{r['pages'][1]})", "", r["prompt"], ""]
        if r["image"]:
            lines += [f"![image {r['id']}]({r['image']})", ""]
    (out_dir / "prompts.md").write_text("\n".join(lines), encoding="utf-8")

    _log(job, f"wrote {out_dir / 'prompts.json'} and prompts.md")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body, ctype: str = "application/json") -> None:
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        if ctype in ("application/json", "text/html", "text/plain"):
            ctype += "; charset=utf-8"
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # -- GET ----------------------------------------------------------
    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path == "/":
            self._send(200, (HERE / "webui.html").read_bytes(), "text/html")
        elif u.path == "/api/jobs":
            with JOBS_LOCK:
                out = [{"id": jid, "state": j["state"], "phase": j.get("phase"),
                        "results": len(j["results"]), "error": j.get("error")}
                       for jid, j in JOBS.items()]
            self._send(200, out)
        elif u.path == "/api/job":
            q = parse_qs(u.query)
            try:
                jid = int((q.get("id") or ["-1"])[0])
            except ValueError:
                jid = -1
            job = JOBS.get(jid)
            if job is None:
                self._send(404, {"error": f"no such job: {jid}"})
                return
            with JOBS_LOCK:
                self._send(200, json.loads(json.dumps(job)))
        elif u.path == "/api/file":
            q = parse_qs(u.query)
            p = (q.get("path") or [""])[0]
            f = Path(p)
            if not f.is_file():
                self._send(404, {"error": f"no such file: {p}"})
                return
            ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
            self._send(200, f.read_bytes(), ctype)
        else:
            self._send(404, {"error": "not found"})

    # -- POST ----------------------------------------------------------
    def do_POST(self) -> None:
        u = urlparse(self.path)
        if u.path == "/api/run":
            length = int(self.headers.get("Content-Length") or 0)
            try:
                settings = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as e:
                self._send(400, {"error": f"bad JSON: {e}"})
                return
            jid = next(_ids)
            job = _new_job()
            with JOBS_LOCK:
                JOBS[jid] = job
            threading.Thread(target=run_job, args=(job, settings),
                             daemon=True).start()
            self._send(200, {"id": jid})
        else:
            self._send(404, {"error": "not found"})


def main() -> int:
    ap = argparse.ArgumentParser(description="EPUB-Illustrator web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8371)
    ap.add_argument("--open", action="store_true", help="open a browser when ready")
    args = ap.parse_args()
    url = f"http://{args.host}:{args.port}/"
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"EPUB-Illustrator webui at {url}")
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())