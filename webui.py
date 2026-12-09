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
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from epub_illustrator import chunker, generate, prompts
from epub_illustrator.epub import read_book
from epub_illustrator.llm import LLMError

HERE = Path(__file__).resolve().parent
UPLOAD_DIR = HERE / "uploads"  # files picked via the browser's file dialog

JOBS: dict[int, dict] = {}
JOBS_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()  # one run at a time (shared LLM + ComfyUI)
REVIEW: dict[int, threading.Event] = {}  # jid -> pause event (sheet review)
DEFAULT_SHEET_LIBRARY = Path.home() / ".epub-illustrator" / "sheets"
_ids = itertools.count(1)


def _slug(name: str) -> str:
    s = re.sub(r"[^\w\- ]", "", name).strip().lower().replace(" ", "_")
    return s or "entity"


def _new_job() -> dict:
    return {"state": "queued", "phase": None, "log": [], "total": None,
            "results": [], "meta": None, "error": None, "out_dir": None,
            "entities": None}


def _log(job: dict, msg: str) -> None:
    with JOBS_LOCK:
        job["log"].append(msg)


def run_job(job: dict, settings: dict) -> None:
    """Entry point for the worker thread."""
    try:
        with RUN_LOCK:
            _run(job, settings)
        with JOBS_LOCK:
            # a cancelled-at-review run keeps its state
            if job["state"] == "running":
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

    # 3a. entity list: use what the UI sent, else detect from the book so
    # the run always knows which references it needs BEFORE writing prompts
    entities = [e for e in (s.get("entities") or [])
                if isinstance(e, dict) and (e.get("name") or "").strip()]
    if not entities and use_llm:
        with JOBS_LOCK:
            job["phase"] = "detecting entities"
        _log(job, "no entities given; detecting from book ...")
        try:
            sample = "\n\n".join(f"== {c.title} ==\n{c.text[:1500]}"
                                 for c in book.chapters[:12])
            entities = prompts.detect_entities(llm_url, sample[:30000],
                                               model=model)
            if entities:
                _log(job, "detected: " +
                     ", ".join(e["name"] for e in entities))
            else:
                _log(job, "detected: (none)")
        except LLMError as e:
            _log(job, f"entity detection failed ({e}); continuing without")

    # 3b. entity reference sheets (characters / locations / items)
    comfy = (s.get("comfy_host") or "").strip() or "http://127.0.0.1:8188"
    runner_dir = Path(s["runner_dir"]) if s.get("runner_dir") else None
    lib_in = str(s.get("sheet_library") or "").strip()
    library = Path(lib_in).expanduser() if lib_in else DEFAULT_SHEET_LIBRARY
    generated_any = False
    if entities:
        _log(job, "entities: " + ", ".join(e["name"].strip() for e in entities))
        _log(job, f"sheet library: {library}")
        missing = [e for e in entities if not e.get("image")]
        if missing and s.get("generate_sheets", True):
            if not generate.comfy_up(comfy):
                _log(job, f"ComfyUI not reachable at {comfy}; "
                          f"sheets not generated (descriptions only)")
            else:
                sheets_dir = out_dir / "sheets"
                sheets_dir.mkdir(exist_ok=True)
                for e in missing:
                    existing = generate.resolve_sheet(
                        e["name"], sheets_dir, library)
                    if existing:
                        # drawn before (this folder or the shared library):
                        # reuse it instead of regenerating
                        with JOBS_LOCK:
                            e["image"] = existing
                        _log(job, f"  reusing existing sheet for "
                                  f"{e['name'].strip()}: {existing}")
                        continue
                    with JOBS_LOCK:
                        job["phase"] = f"sheet: {e['name']}"
                    _log(job, f"generating reference sheet for "
                              f"{e['name'].strip()} ...")
                    res = generate.render(
                        prompts.sheet_prompt(e["name"], e.get("kind") or
                                             "character", e.get("description"),
                                             style),
                        sheets_dir, _slug(e["name"]), reference=None,
                        host=comfy, runner_dir=runner_dir)
                    if res and res.get("file"):
                        # save under the character's NAME for easy review,
                        # mirroring into the shared library for later reuse
                        saved = generate.save_named_sheet(
                            res["file"], sheets_dir, e["name"], library)
                        with JOBS_LOCK:
                            e["image"] = saved
                        generated_any = True
                        _log(job, f"  sheet (seed {res.get('seed')}): {saved}")
                    else:
                        _log(job, f"  sheet issue: {(res or {}).get('status')} "
                                  f"{((res or {}).get('error') or '')[:120]}")

    # expose entities (+ render context) for the review UI / regeneration
    with JOBS_LOCK:
        job["entities"] = entities
        job["_ctx"] = {"style": style, "comfy": comfy,
                       "runner_dir": str(runner_dir) if runner_dir else None,
                       "library": str(library)}

    # pause for review when THIS run generated sheets: the user confirms
    # (or regenerates individual sheets) before prompts/renders proceed
    if generated_any:
        ev = threading.Event()
        REVIEW[job["id"]] = ev
        with JOBS_LOCK:
            job["state"] = "review"
            job["phase"] = "sheets ready — review below"
        _log(job, "paused for sheet review (confirm or cancel in the UI)")
        ev.wait(timeout=3600)  # a forgotten review auto-continues after 1h
        REVIEW.pop(job["id"], None)
        with JOBS_LOCK:
            confirmed = job.get("_confirmed", True)  # timeout -> continue
            job["state"] = "running" if confirmed else "cancelled"
            job["phase"] = None
        if not confirmed:
            _log(job, "cancelled at review")
            return
        _log(job, "confirmed — writing prompts and rendering")

    # 4. prompts
    for i, ch in enumerate(chunks, 1):
        with JOBS_LOCK:
            job["phase"] = f"prompt {i}/{len(chunks)}"
        if use_llm:
            try:
                prompt = prompts.build_prompt(
                    llm_url, ch, book.title, style, model=model,
                    excerpt_chars=int(s.get("excerpt_chars") or 2500),
                    entities=entities)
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
        # an entity sheet mentioned in this chunk guides its render
        primary = prompts.mention_primary(ch.text, entities) if entities else None
        if primary and primary.get("image"):
            item["ref"] = primary["image"]
        with JOBS_LOCK:
            job["results"].append(item)

    # 5. optional rendering
    if s.get("generate"):
        if not generate.comfy_up(comfy):
            _log(job, f"ComfyUI not reachable at {comfy}; skipping renders")
        else:
            images_dir = out_dir / "images"
            for r in list(job["results"]):
                with JOBS_LOCK:
                    job["phase"] = f"rendering image {r['id']}"
                ref = r.get("ref") or reference
                _log(job, f"rendering image {r['id']} ..." +
                     (f" (ref: {Path(ref).name})" if ref else ""))
                res = generate.render(
                    r["prompt"], images_dir, f"chunk_{r['id']:03d}",
                    reference=ref, host=comfy, runner_dir=runner_dir,
                    aspect=(s.get("aspect") or "").strip() or None,
                    megapixels=float(s["megapixels"]) if s.get("megapixels") else None)
                if res:
                    with JOBS_LOCK:
                        if res.get("seed") is not None:
                            r["seed"] = res["seed"]
                        if res.get("file"):
                            r["image"] = res["file"]
                    if res.get("file"):
                        _log(job, f"  image {r['id']} (seed {res.get('seed')}): "
                                  f"{res['file']}")
                    else:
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
                snap = {k: v for k, v in job.items() if not k.startswith("_")}
            self._send(200, json.loads(json.dumps(snap)))
        elif u.path == "/api/file":
            q = parse_qs(u.query)
            p = (q.get("path") or [""])[0]
            f = Path(p)
            if not f.is_file():
                self._send(404, {"error": f"no such file: {p}"})
                return
            ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
            self._send(200, f.read_bytes(), ctype)
        elif u.path == "/api/models":
            # proxy the OpenAI-compatible server's model list for the dropdown
            q = parse_qs(u.query)
            base = (q.get("url") or ["http://127.0.0.1:9931"])[0].rstrip("/")
            import urllib.request
            try:
                with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
                    data = json.loads(r.read().decode("utf-8"))
                models = [m.get("id") for m in data.get("data", []) if m.get("id")]
                self._send(200, {"models": models})
            except Exception as e:
                self._send(200, {"models": [], "error": str(e)})
        else:
            self._send(404, {"error": "not found"})

    # -- POST ----------------------------------------------------------
    def do_POST(self) -> None:
        u = urlparse(self.path)
        if u.path == "/api/upload":
            q = parse_qs(u.query)
            name = Path((q.get("name") or ["upload.epub"])[0]).name
            if not name:
                name = "upload.epub"
            length = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(length)
            UPLOAD_DIR.mkdir(exist_ok=True)
            dest = UPLOAD_DIR / name
            dest.write_bytes(data)
            self._send(200, {"path": str(dest), "bytes": len(data)})
        elif u.path == "/api/run":
            length = int(self.headers.get("Content-Length") or 0)
            try:
                settings = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as e:
                self._send(400, {"error": f"bad JSON: {e}"})
                return
            jid = next(_ids)
            job = _new_job()
            job["id"] = jid
            with JOBS_LOCK:
                JOBS[jid] = job
            threading.Thread(target=run_job, args=(job, settings),
                             daemon=True).start()
            self._send(200, {"id": jid})
        elif u.path == "/api/detect":
            length = int(self.headers.get("Content-Length") or 0)
            try:
                s = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as e:
                self._send(400, {"error": f"bad JSON: {e}"})
                return
            epub_path = Path(s.get("epub") or "")
            if not epub_path.is_file():
                self._send(400, {"error": f"no such file: {epub_path}"})
                return
            try:
                book = read_book(str(epub_path))
                sample = "\n\n".join(
                    f"== {c.title} ==\n{c.text[:1500]}"
                    for c in book.chapters[:12])
                ents = prompts.detect_entities(
                    (s.get("llm_url") or "").strip() or "http://127.0.0.1:9931",
                    sample[:30000],
                    model=(s.get("model") or "").strip() or None)
                self._send(200, {"entities": ents})
            except LLMError as e:
                self._send(200, {"entities": [], "error": str(e)})

        elif u.path in ("/api/confirm", "/api/cancel"):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                s = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as e:
                self._send(400, {"error": f"bad JSON: {e}"})
                return
            jid = int(s.get("job") or -1)
            job = JOBS.get(jid)
            if job is None:
                self._send(404, {"error": f"unknown job {jid}"})
                return
            confirmed = u.path == "/api/confirm"
            with JOBS_LOCK:
                job["_confirmed"] = confirmed
            ev = REVIEW.get(jid)
            if ev:
                ev.set()
            self._send(200, {"ok": True, "confirmed": confirmed})

        elif u.path == "/api/regen_sheet":
            length = int(self.headers.get("Content-Length") or 0)
            try:
                s = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError as e:
                self._send(400, {"error": f"bad JSON: {e}"})
                return
            job = JOBS.get(int(s.get("job") or -1))
            name = (s.get("name") or "").strip()
            feedback = (s.get("feedback") or "").strip()
            ent = None
            if job:
                with JOBS_LOCK:
                    ent = next((e for e in job.get("entities") or []
                                if (e.get("name") or "").strip() == name),
                               None)
            if ent is None:
                self._send(404, {"error": f"no entity {name!r} in that job"})
                return
            ctx = (job.get("_ctx") or {}) if job else {}
            out_dir = job.get("out_dir") if job else None
            if not out_dir:
                self._send(500, {"error": "job has no out_dir"})
                return
            sheets_dir = Path(out_dir) / "sheets"
            sheets_dir.mkdir(parents=True, exist_ok=True)
            # fresh render (new seed); the job thread is parked at the pause,
            # so ComfyUI is free to use
            res = generate.render(
                prompts.sheet_prompt(name, ent.get("kind") or "character",
                                     ent.get("description"), ctx.get("style"),
                                     feedback=feedback),
                sheets_dir, _slug(name), reference=None,
                host=ctx.get("comfy") or "http://127.0.0.1:8188",
                runner_dir=Path(ctx["runner_dir"]) if ctx.get("runner_dir")
                else None)
            if res and res.get("file"):
                saved = generate.save_named_sheet(
                    res["file"], sheets_dir, name,
                    Path(ctx["library"]).expanduser()
                    if ctx.get("library") else None)
                with JOBS_LOCK:
                    ent["image"] = saved
                    if feedback:
                        ent["feedback"] = feedback  # keep for later reference
                self._send(200, {"image": saved, "seed": res.get("seed")})
            else:
                self._send(200, {"image": None,
                                 "error": (res or {}).get("error")
                                 or (res or {}).get("status") or "failed"})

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