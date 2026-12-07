"""Style extraction from a reference image + per-chunk image-prompt building.

Prompt style follows the official Qwen Image 2.1 PE-T2I guidance: describe the
finished image as an observer in ONE English paragraph — medium, style,
subject and background first; then spatial layout, lighting, palette, mood.
No empty quality boosters ("8K", "masterpiece").
"""

from __future__ import annotations

import re

from . import llm
from .chunker import Chunk

STYLE_SYSTEM = (
    "You are an art director. You are shown one reference image. "
    "Describe its ART STYLE only — rendering medium (e.g. watercolour, "
    "ink and wash, 3D render, oil painting), line quality, palette, lighting "
    "and overall mood — in 2 to 4 sentences of plain English. Do NOT describe "
    "the subjects or scene content. Output only the style description."
)

PROMPT_SYSTEM = """\
You write prompts for Qwen Image 2.1 text-to-image. You are given an excerpt \
of a book chapter. Choose the single most illustrative moment or scene in the \
excerpt and write ONE prompt describing the finished image.

Rules:
- One continuous English paragraph, written as an observer of the finished \
image (not as a story summary).
- Open with medium, art style, subject and background.
- Then locate major foreground and background elements, their placement, \
lighting, palette and mood.
- Quote any exact visible in-image text verbatim in double quotes; otherwise \
add no text.
- Name recurring characters concretely by appearance when the excerpt gives \
clues; never invent proper nouns not in the excerpt.
- No empty quality boosters ("8K", "masterpiece", "trending").
- No meta language ("this image shows", "a prompt for").
- If a STYLE block is given, its style applies to the image; weave it in \
naturally, do not repeat it verbatim.
Output only the prompt paragraph.\
"""


def describe_style(base_url: str, reference_image: str, *,
                   model: str | None = None, timeout: int = 600) -> str:
    """Analyze a reference image and return a reusable art-style description."""
    messages = [
        {"role": "system", "content": STYLE_SYSTEM},
        {"role": "user", "content": llm.image_message(
            reference_image, "Describe the art style of this reference image.")},
    ]
    return llm.chat(base_url, messages, model=model, timeout=timeout,
                    temperature=0.3, max_tokens=400)


def heuristic_prompt(chunk: Chunk, style: str | None) -> str:
    """No-LLM fallback: first substantive sentences of the chunk."""
    sents = re.split(r"(?<=[.!?…])\s+", chunk.text)
    picked = [s for s in sents if len(s.split()) >= 8][:3]
    body = " ".join(picked) if picked else chunk.text[:400]
    prefix = f"{style} Illustration. " if style else "Illustration. "
    return f"{prefix}Scene from '{chunk.chapter}': {body}"


def build_prompt(base_url: str, chunk: Chunk, book_title: str,
                 style: str | None, *, model: str | None = None,
                 excerpt_chars: int = 2500, timeout: int = 600) -> str:
    excerpt = chunk.text[:excerpt_chars]
    if len(chunk.text) > excerpt_chars:
        excerpt += " […]"
    user = (
        f"BOOK: {book_title}\n"
        f"CHAPTER: {chunk.chapter}\n"
        f"ESTIMATED PAGES: {chunk.page_start}-{chunk.page_end}\n"
    )
    if style:
        user += f"\nSTYLE (apply to the image):\n{style}\n"
    user += f"\nEXCERPT:\n{excerpt}"
    messages = [
        {"role": "system", "content": PROMPT_SYSTEM},
        {"role": "user", "content": user},
    ]
    out = llm.chat(base_url, messages, model=model, timeout=timeout,
                   temperature=0.6, max_tokens=700)
    return re.sub(r"\s+", " ", out).strip()