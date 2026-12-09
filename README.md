# EPUB-Illustrator

Turn an EPUB book into a list of image prompts for **Qwen Image 2.1** — one
illustration per ~3–4 pages, styled after a reference image you provide.

Pure standard-library Python (3.11+). No pip installs required.

## What it does

1. **Reads the EPUB** (zipfile + XML, no dependencies): metadata, spine,
   TOC chapter titles, per-chapter paragraph text.
2. **Estimates pages** from word count (default 275 words/page) and chunks
   the book into segments of ~3–4 pages at paragraph boundaries.
3. **Analyzes your reference image** with a local vision LLM
   (llama.cpp OpenAI-compatible server, default `http://127.0.0.1:9931`)
   to extract a reusable art-style description — or take `--style "..."`.
4. **Generates one image prompt per chunk** with the local LLM, following
   Qwen's official PE-T2I prompt guidance (single observer paragraph,
   medium/style/subject/background, spatial layout, lighting, palette, mood).
5. **Optionally renders the images** through local ComfyUI
   (`--generate`): qwen21edit when a reference image is given (style stays
   consistent), qwen21t2i otherwise.

## Web UI

```bash
cd C:\Applications\GitHub\EPUB-Illustrator
python webui.py            # http://127.0.0.1:8371  (add --open to launch a browser)
```

Stdlib-only server (`webui.py` + `webui.html`, no dependencies). Type the
EPUB and reference-image **paths** into the form (or use the Browse buttons,
which upload the file), press Generate, and watch progress live: log lines,
a progress bar, and prompt cards with rendered images as they arrive. Runs
serialize behind one lock, so the LLM/ComfyUI are never hit twice at once.
Outputs land in the same `prompts.json` / `prompts.md` layout as the CLI.

The **Reference sheets** panel adds named characters, locations or items
whose look must stay consistent: upload your own sheet image per entity (or
let ComfyUI draft missing ones), and "Detect from book" asks the LLM to
propose entities. Descriptions are woven into every prompt; a chunk that
mentions an entity uses that entity's sheet as its ComfyUI reference.

When a run **generates** sheets it pauses for review before writing prompts:
the sheet gallery lets you **Regenerate** any sheet (fresh seed, rendered
while the run waits) and then **Confirm & run illustrations** (or **Cancel
run**). A forgotten review auto-continues after an hour. Runs that only use
uploaded sheets never pause.

Each review card has a **feedback box**: describe what should be different
—or why the first sheet missed—and Regenerate folds it into the redraw
prompt (and keeps it with the entity for later reference). Sheets are saved
under the character's **name** (`sheets/<name>.png` in the run's output
folder) and mirrored into a shared **sheet library** (default
`~\.epub-illustrator\sheets`; change it under Advanced → Sheet library).
Later runs check the output folder first, then the library, and **reuse** an
existing sheet instead of redrawing it. Prompts written from a sheet keep
the drawn face, hair and build, but describe scene-specific clothing, items
and locations from the excerpt.

## Usage

```bash
cd C:\Applications\GitHub\EPUB-Illustrator

# Full run: style from a reference image, prompts via local LLM
python -m epub_illustrator "C:\Users\kanet\OneDrive\Books\SomeBook.epub" \
    --reference style.png --out somebook_illustration

# Pilot: only the first 3 chunks
python -m epub_illustrator book.epub --reference style.png --limit 3

# Also render images (needs ComfyUI at 127.0.0.1:8188)
python -m epub_illustrator book.epub --reference style.png --generate

# No LLM at all: heuristic prompts from excerpt text
python -m epub_illustrator book.epub --no-llm --out prompts/

# 4-page chunks instead of 3
python -m epub_illustrator book.epub --pages-per-image 4
```

## Output

In the output directory:

- `prompts.json` — machine-readable: book meta, settings, and per-chunk
  `{id, chapter, pages, word_count, prompt, image}`.
- `prompts.md` — human-readable list of prompts grouped by chapter with
  estimated page ranges.
- `images/` — rendered PNGs when `--generate` succeeds.

## Key options

| Flag | Default | Meaning |
|---|---|---|
| `--reference IMG` | – | reference image; its art style is extracted and applied to every prompt |
| `--entities FILE.json` | – | reference sheets `[{name, kind, description, image}]`; mentioned entities are woven into prompts and pick the ComfyUI reference for their chunks |
| `--style TEXT` | – | style description override (skips image analysis) |
| `--out DIR` | `<stem>_illustration` | output directory |
| `--pages-per-image N` | 3 | pages per illustration (N≥4 uses an N−1..N window) |
| `--words-per-page N` | 275 | page-size estimate |
| `--llm-url URL` | `http://127.0.0.1:9931` | OpenAI-compatible server (llama.cpp) |
| `--model ID` | server's loaded model | model override |
| `--no-llm` | – | heuristic prompts, no LLM calls |
| `--limit N` | – | only the first N chunks (pilot runs) |
| `--generate` | – | render images via ComfyUI (`--comfy-host`, `--runner-dir`, `--aspect`, `--megapixels`) |

## Notes

- Page numbers are **estimates** (EPUBs reflow); they give a rough position
  in the book, not exact pagination.
- The LLM server must have a vision-capable model loaded for `--reference`
  analysis; text-only is fine for prompt generation. `--no-llm` works fully
  offline.
- `--generate` reuses the Hermes skill runners
  (`qwen21edit/scripts/qwen21edit.py`, `qwen21t2i/scripts/qwen21t2i.py`);
  point `--runner-dir` elsewhere to override.