"""Command-line interface for EPUB-Illustrator.

    python -m epub_illustrator book.epub --reference style.png --out prompts/

Reads the EPUB, estimates pages from word count, chunks the book into
3-4 page segments, derives an art style from the reference image (local
vision LLM), then generates one Qwen 2.1 image prompt per chunk.
Writes prompts.json + prompts.md; optionally renders images via ComfyUI.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import chunker, epub, generate, prompts
from .llm import LLMError

DEFAULT_LLM_URL = "http://127.0.0.1:9931"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="epub_illustrator",
        description="Generate Qwen 2.1 image prompts for every 3-4 pages of an EPUB.")
    p.add_argument("epub_file", help="path to the .epub file")
    p.add_argument("--reference", help="reference image defining the art style")
    p.add_argument("--entities", help="JSON file: [{name, kind, description, "
                                      "image}] reference sheets for named "
                                      "characters/locations/items")
    p.add_argument("--style", help="art style text (skips reference-image analysis)")
    p.add_argument("--out", default=None,
                   help="output directory (default: <epub-stem>_illustration)")
    p.add_argument("--pages-per-image", type=int, default=3,
                   help="target pages per illustration (default 3; 4 also valid)")
    p.add_argument("--words-per-page", type=int, default=275,
                   help="words per estimated page (default 275)")
    p.add_argument("--llm-url", default=DEFAULT_LLM_URL,
                   help=f"OpenAI-compatible LLM server (default {DEFAULT_LLM_URL})")
    p.add_argument("--model", default=None,
                   help="model id (default: the server's loaded model)")
    p.add_argument("--no-llm", action="store_true",
                   help="skip LLM; build heuristic prompts from excerpt text")
    p.add_argument("--excerpt-chars", type=int, default=2500,
                   help="max excerpt chars sent to the LLM per chunk (default 2500)")
    p.add_argument("--limit", type=int, default=None,
                   help="process only the first N chunks (pilot runs)")
    p.add_argument("--generate", action="store_true",
                   help="also render images via local ComfyUI")
    p.add_argument("--runner-dir", default=None,
                   help="dir containing qwen21edit/ and qwen21t2i/ skill scripts")
    p.add_argument("--comfy-host", default="http://127.0.0.1:8188")
    p.add_argument("--aspect", default=None, help="t2i aspect, e.g. '16:9 (Widescreen)'")
    p.add_argument("--megapixels", type=float, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    epub_path = Path(args.epub_file)
    if not epub_path.exists():
        print(f"error: no such file: {epub_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out) if args.out else epub_path.with_suffix("").parent / \
        (epub_path.stem + "_illustration")
    out_dir.mkdir(parents=True, exist_ok=True)

    entities = None
    if args.entities:
        entities = json.loads(Path(args.entities).read_text(encoding="utf-8"))

    # 1. parse
    print(f"Reading {epub_path.name} ...")
    book = epub.read_book(str(epub_path))
    print(f"  title: {book.title}  author: {book.author or '?'}")
    print(f"  chapters: {len(book.chapters)}  words: {book.word_count:,}")

    # 2. chunk: window of [N-1, N] pages when N >= 4, fixed N otherwise
    n = max(1, args.pages_per_image)
    min_pages, max_pages = (n - 1, n) if n >= 4 else (n, n)
    chunks = chunker.chunk_book(
        book, words_per_page=args.words_per_page,
        min_pages=min_pages, max_pages=max_pages)
    print(f"  chunks: {len(chunks)} "
          f"(~{min_pages}-{max_pages} pages each, {args.words_per_page} words/page)")
    if args.limit:
        chunks = chunks[:args.limit]
        print(f"  limiting to first {len(chunks)} chunks")

    # 3. style
    style: str | None = args.style
    if not style and args.reference:
        print(f"Analyzing reference image style ({args.reference}) ...")
        try:
            style = prompts.describe_style(args.llm_url, args.reference,
                                           model=args.model)
            print(f"  style: {style[:160]}")
        except LLMError as e:
            print(f"  warning: style analysis failed ({e}); continuing without",
                  file=sys.stderr)
    elif args.reference and args.no_llm:
        print("  warning: --reference without LLM; style not analyzed "
              "(use --style or drop --no-llm)", file=sys.stderr)

    # 4. prompts
    use_llm = not args.no_llm
    results = []
    for i, ch in enumerate(chunks, 1):
        if use_llm:
            try:
                prompt = prompts.build_prompt(
                    args.llm_url, ch, book.title, style,
                    model=args.model, excerpt_chars=args.excerpt_chars,
                    entities=entities)
            except LLMError as e:
                print(f"  [{i}/{len(chunks)}] LLM error ({e}); heuristic fallback")
                prompt = prompts.heuristic_prompt(ch, style)
            if not prompt:
                # model returned empty (often front-matter chunks): fallback
                prompt = prompts.heuristic_prompt(ch, style)
        else:
            prompt = prompts.heuristic_prompt(ch, style)
        ref = None
        if entities:
            primary = prompts.mention_primary(ch.text, entities)
            if primary and primary.get("image"):
                ref = primary["image"]
        results.append({
            "id": i,
            "chapter": ch.chapter,
            "pages": [ch.page_start, ch.page_end],
            "word_count": ch.word_count,
            "prompt": prompt,
            "image": None,
            "ref": ref,
        })
        print(f"  [{i}/{len(chunks)}] chunk '{ch.chapter}' pp.{ch.page_start}-"
              f"{ch.page_end}: {prompt[:100]}...")

    # 5. optional rendering
    if args.generate:
        runner_dir = Path(args.runner_dir) if args.runner_dir else None
        if not generate.comfy_up(args.comfy_host):
            print(f"ComfyUI not reachable at {args.comfy_host}; skipping --generate")
        else:
            images_dir = out_dir / "images"
            for r in results:
                print(f"  rendering image {r['id']} ...")
                res = generate.render(
                    r["prompt"], images_dir, f"chunk_{r['id']:03d}",
                    reference=r.get("ref") or args.reference,
                    host=args.comfy_host,
                    runner_dir=runner_dir, aspect=args.aspect,
                    megapixels=args.megapixels)
                if res and res.get("seed") is not None:
                    r["seed"] = res["seed"]
                    print(f"    seed {res['seed']}")
                if res and res.get("file"):
                    r["image"] = res["file"]
                elif res:
                    print(f"    render issue: {res.get('status')} "
                          f"{res.get('error', '')[:120]}", file=sys.stderr)

    # 6. write outputs
    meta = {
        "book": {"title": book.title, "author": book.author,
                 "words": book.word_count, "chapters": len(book.chapters)},
        "settings": {
            "pages_per_image": args.pages_per_image,
            "words_per_page": args.words_per_page,
            "style": style,
            "reference": args.reference,
            "llm": args.llm_url if use_llm else None,
            "chunks_total": len(chunks),
        },
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "prompts.json").write_text(
        json.dumps({"meta": meta, "items": results}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    lines = [f"# {book.title} — illustration prompts", ""]
    if book.author:
        lines += [f"*{book.author}*", ""]
    if style:
        lines += [f"**Art style:** {style}", ""]
    lines += [f"{len(results)} prompts "
              f"(~{args.pages_per_image} pages each, {args.words_per_page} wpp)", ""]
    for r in results:
        lines += [
            f"## {r['id']}. {r['chapter']} (pp. {r['pages'][0]}–{r['pages'][1]})",
            "",
            r["prompt"],
            "",
        ]
        if r["image"]:
            lines += [f"![image {r['id']}]({r['image']})", ""]
    (out_dir / "prompts.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nWrote {out_dir / 'prompts.json'} and {out_dir / 'prompts.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())