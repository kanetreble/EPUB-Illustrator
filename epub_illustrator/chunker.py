"""Split a parsed book into illustration chunks of ~3-4 estimated pages.

EPUBs have no fixed pagination, so pages are estimated from word count
(words_per_page, default 275 ~ a typical paperback page of prose). Chunks
close at paragraph boundaries and target `min_pages..max_pages` words;
oversized paragraphs are split at sentence boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .epub import Book

SENTENCE_RE = re.compile(r"(?<=[.!?…])[\"')\]]*\s+")


@dataclass
class Chunk:
    index: int
    chapter: str
    page_start: int
    page_end: int
    word_count: int
    text: str


def _split_long_paragraph(par: str, max_words: int) -> list[str]:
    sentences = SENTENCE_RE.split(par)
    out, cur, n = [], [], 0
    for s in sentences:
        sw = len(s.split())
        if cur and n + sw > max_words:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += sw
    if cur:
        out.append(" ".join(cur))
    return [o for o in out if o.strip()]


def chunk_book(book: Book, *, words_per_page: int = 275,
               min_pages: int = 3, max_pages: int = 4) -> list[Chunk]:
    if min_pages < 1:
        raise ValueError("min_pages must be >= 1")
    if max_pages < min_pages:
        max_pages = min_pages
    min_words = min_pages * words_per_page
    max_words = max_pages * words_per_page

    chunks: list[Chunk] = []
    cur_paras: list[str] = []
    cur_words = 0
    cur_chapter = ""
    total_words_seen = 0
    chunk_start_words = 0

    def page_of(words: int) -> int:
        return max(1, round(words / words_per_page))

    def flush():
        nonlocal cur_paras, cur_words, chunk_start_words
        if cur_paras:
            text = "\n\n".join(cur_paras)
            chunks.append(Chunk(
                index=len(chunks),
                chapter=cur_chapter,
                page_start=page_of(chunk_start_words),
                page_end=page_of(chunk_start_words + cur_words),
                word_count=cur_words,
                text=text,
            ))
        cur_paras, cur_words = [], 0
        chunk_start_words = total_words_seen

    for chapter in book.chapters:
        for par in chapter.paragraphs:
            pw = len(par.split())
            if pw > max_words:
                # paragraph alone exceeds a chunk: split it into sentences
                for piece in _split_long_paragraph(par, max_words):
                    if cur_words >= min_words:
                        flush()
                    cur_paras.append(piece)
                    cur_words += len(piece.split())
                    total_words_seen += len(piece.split())
                cur_chapter = cur_chapter or chapter.title
                continue
            if cur_words >= min_words and cur_paras:
                # close at a paragraph boundary within the min..max window
                flush()
                cur_chapter = chapter.title
            if not cur_paras:
                cur_chapter = chapter.title
            cur_paras.append(par)
            cur_words += pw
            total_words_seen += pw

    flush()
    return chunks