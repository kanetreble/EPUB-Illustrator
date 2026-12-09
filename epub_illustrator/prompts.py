"""Style extraction from a reference image + per-chunk image-prompt building.

Prompt style follows the official Qwen Image 2.1 PE-T2I guidance: describe the
finished image as an observer in ONE English paragraph — medium, style,
subject and background first; then spatial layout, lighting, palette, mood.
No empty quality boosters ("8K", "masterpiece").
"""

from __future__ import annotations

import json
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
- If a NAMED SUBJECTS block is given, keep each subject's FACE, HAIR, EYES \
and BUILD exactly as its sheet draws them; CLOTHING, carried items and \
surroundings follow THIS scene — describe what the excerpt says the subject \
wears, holds or stands in, even when it differs from the sheet.
- If reference sheet images are attached, match the drawn face, hair and \
build, but describe any scene-specific appearance the excerpt gives \
(a different outfit, a held item, a new location, weather, lighting) \
instead of repeating the sheet's own outfit or background.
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


def _mentions(name: str, text: str) -> bool:
    """Case-insensitive whole-word-ish search for an entity name."""
    name = name.strip()
    if not name or not text:
        return False
    return re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I) is not None


def mention_primary(text: str, entities: list[dict] | None) -> dict | None:
    """The entity whose name appears in `text` (longest name wins) — used to
    pick which reference sheet guides a chunk's image."""
    best = None
    for e in entities or []:
        if _mentions(e.get("name") or "", text):
            if best is None or len(e["name"].strip()) > len(best["name"].strip()):
                best = e
    return best


ENTITIES_SYSTEM = """\
You are an illustrator's assistant. You are given chapter titles and text \
openings from a book. List the recurring named entities that should have \
reference sheets for illustration consistency: main characters first, then \
important locations and items. For each entity give:
- "name": the name as it appears in the text
- "kind": "character", "location" or "item"
- "description": 2-3 sentences of concrete VISUAL detail inferable from the \
text (age, build, hair, eyes, clothing, distinguishing features; for places: \
layout, materials, light, scale; for items: shape, material, colour, wear). \
Use "" when the text gives no visual clues.
Return ONLY a JSON array — no prose, no code fences.\
"""


def detect_entities(base_url: str, sample_text: str, *,
                    model: str | None = None, timeout: int = 600) -> list[dict]:
    """Ask the LLM to propose reference-sheet entities from book text."""
    out = llm.chat(base_url, [
        {"role": "system", "content": ENTITIES_SYSTEM},
        {"role": "user", "content": sample_text},
    ], model=model, timeout=timeout, temperature=0.2, max_tokens=2500)
    return _parse_entities_json(out)


def _entity_from(it) -> dict | None:
    if isinstance(it, dict) and str(it.get("name") or "").strip():
        return {
            "name": str(it["name"]).strip(),
            "kind": it.get("kind") or "character",
            "description": str(it.get("description") or "").strip(),
            "image": None,
        }
    return None


def _parse_entities_json(text: str) -> list[dict]:
    text = re.sub(r"```[a-zA-Z]*", "", text)
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            out = [e for e in (_entity_from(it) for it in data) if e]
            if out:
                return out
    # salvage: parse each {...} object on its own (tolerates a truncated tail)
    out = []
    for om in re.finditer(r"\{[^{}]*\}", text):
        try:
            e = _entity_from(json.loads(om.group(0)))
        except json.JSONDecodeError:
            continue
        if e:
            out.append(e)
    return out


def sheet_prompt(name: str, kind: str, description: str | None,
                 style: str | None, feedback: str | None = None) -> str:
    """Prompt for generating a reference sheet image (t2i) for an entity.
    `feedback` is the reviewer's note on a previous attempt (what to change
    and/or why it missed) — folded in so a redraw actually differs."""
    base = (description or "").strip()
    if kind == "location":
        what = (f'Reference sheet for the location "{name}"'
                + (f": {base}" if base else "")
                + ". One detailed concept illustration showing the place's "
                "layout, materials, lighting and scale, from a typical viewpoint.")
    elif kind == "item":
        what = (f'Reference sheet for the object "{name}"'
                + (f": {base}" if base else "")
                + ". One detailed illustration of the object on a plain "
                "background, shown from two or three angles, revealing shape, "
                "material, colour and wear.")
    else:
        what = (f'Character reference sheet for "{name}"'
                + (f": {base}" if base else "")
                + ". Multiple views of the SAME person arranged on one sheet "
                "— front view, three-quarter view, side profile and a facial "
                "close-up — with consistent outfit and proportions, on a plain "
                "neutral background.")
    if style:
        what += f" Style: {style}"
    fb = (feedback or "").strip()
    if fb:
        what += (f" Redraw feedback: {fb} — apply it: change what the "
                 f"feedback names (features, clothing, props, pose, "
                 f"background) and keep everything else consistent with "
                 f"the description above.")
    return what


def heuristic_prompt(chunk: Chunk, style: str | None) -> str:
    """No-LLM fallback: first substantive sentences of the chunk."""
    sents = re.split(r"(?<=[.!?…])\s+", chunk.text)
    picked = [s for s in sents if len(s.split()) >= 8][:3]
    body = " ".join(picked) if picked else chunk.text[:400]
    prefix = f"{style} Illustration. " if style else "Illustration. "
    return f"{prefix}Scene from '{chunk.chapter}': {body}"


def build_prompt(base_url: str, chunk: Chunk, book_title: str,
                 style: str | None, *, model: str | None = None,
                 excerpt_chars: int = 2500, timeout: int = 600,
                 entities: list[dict] | None = None) -> str:
    excerpt = chunk.text[:excerpt_chars]
    if len(chunk.text) > excerpt_chars:
        excerpt += " […]"
    mentioned = [e for e in (entities or [])
                 if _mentions(e.get("name") or "", excerpt)]
    user = (
        f"BOOK: {book_title}\n"
        f"CHAPTER: {chunk.chapter}\n"
        f"ESTIMATED PAGES: {chunk.page_start}-{chunk.page_end}\n"
    )
    if style:
        user += f"\nSTYLE (apply to the image):\n{style}\n"
    with_desc = [e for e in mentioned if (e.get("description") or "").strip()]
    if with_desc:
        user += ("\nNAMED SUBJECTS IN THIS EXCERPT (face/hair/build stay as "\
                 "drawn; clothing, items and location follow the scene):\n")
        for e in with_desc:
            user += f"- {e['name'].strip()}: {e['description'].strip()}\n"
    user += f"\nEXCERPT:\n{excerpt}"
    # Attach the drawn reference sheets so the prompt matches the render:
    # the writer LLM sees the same character art ComfyUI will be given.
    sheets = [e for e in mentioned if e.get("image")][:2]
    content: object = user
    if sheets:
        parts = []
        for e in sheets:
            parts.append({"type": "image_url",
                          "image_url": {"url": llm._data_url(e["image"])}})
            parts.append({"type": "text",
                          "text": f"Reference sheet for {e['name'].strip()} "\
                                  f"(base appearance: face, hair, build as "\
                                  f"drawn; scene-specific clothing, items "\
                                  f"and location come from the excerpt):"})
        parts.append({"type": "text", "text": user})
        content = parts
    messages = [
        {"role": "system", "content": PROMPT_SYSTEM},
        {"role": "user", "content": content},
    ]
    out = llm.chat(base_url, messages, model=model, timeout=timeout,
                   temperature=0.6, max_tokens=700)
    return re.sub(r"\s+", " ", out).strip()