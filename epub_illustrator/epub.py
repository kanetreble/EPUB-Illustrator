"""EPUB parsing with the standard library only.

Reads container.xml -> OPF -> spine, extracts per-chapter paragraph text
and book metadata. No third-party dependencies.
"""

from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from posixpath import normpath

CONTAINER_XML = "META-INF/container.xml"
OPF_NS = "{http://www.idpf.org/2007/opf}"
DC_NS = "{http://purl.org/dc/elements/1.1/}"
CONTAINER_NS = "{urn:oasis:names:tc:opendocument:xmlns:container}"

BLOCK_TAGS = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6",
              "li", "blockquote", "section", "article", "td"}
SKIP_TAGS = {"script", "style", "svg", "head", "nav"}


@dataclass
class Chapter:
    title: str
    paragraphs: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs)

    @property
    def word_count(self) -> int:
        return sum(len(p.split()) for p in self.paragraphs)


@dataclass
class Book:
    title: str = "Unknown title"
    author: str = ""
    chapters: list[Chapter] = field(default_factory=list)
    cover_href: str | None = None

    @property
    def word_count(self) -> int:
        return sum(c.word_count for c in self.chapters)


class _TextExtractor(HTMLParser):
    """Collect block-level text into paragraphs; skip script/style/svg."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.paragraphs: list[str] = []
        self._buf: list[str] = []
        self._skip_depth = 0
        self._block_depth = 0
        self.first_heading: str | None = None

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag in BLOCK_TAGS:
            self._block_depth += 1
            self._flush()
            if tag in {"h1", "h2", "h3"} and self.first_heading is None:
                attrs_d = dict(attrs)
                self._pending_heading = True
        elif tag == "br":
            self._buf.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag in BLOCK_TAGS and self._block_depth:
            self._block_depth -= 1
            self._flush()

    def handle_data(self, data):
        if not self._skip_depth and data:
            self._buf.append(data)

    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf = []
        if text:
            self.paragraphs.append(text)

    def close(self):
        super().close()
        self._flush()


def _decode(data: bytes) -> str:
    m = re.match(rb"\s*<\?xml[^>]*encoding=[\"']([\w-]+)", data[:200])
    encodings = []
    if m:
        encodings.append(m.group(1).decode("ascii", "replace"))
    encodings += ["utf-8", "utf-8-sig", "latin-1"]
    for enc in encodings:
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", "replace")


def _resolve(base: str, href: str) -> str:
    """Resolve an href relative to a zip member path (dir-like)."""
    href = href.split("#")[0]
    if "/" in base:
        base_dir = base.rsplit("/", 1)[0] + "/"
    else:
        base_dir = ""
    return normpath(base_dir + href).lstrip("/")


class _AnchorExtractor(HTMLParser):
    """Collect (href, text) for <a> elements — used for HTML5 nav docs."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors: list[tuple[str, str]] = []
        self._cur_href: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._cur_href = dict(attrs).get("href")
            self._buf = []

    def handle_endtag(self, tag):
        if tag == "a" and self._cur_href is not None:
            text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if text:
                self.anchors.append((self._cur_href, text))
            self._cur_href = None

    def handle_data(self, data):
        if self._cur_href is not None:
            self._buf.append(data)


def _read_toc(zf, names: set[str], opf_path: str,
              manifest: dict[str, dict]) -> dict[str, str]:
    """Map resolved spine href -> chapter title, from NCX or HTML5 nav."""
    toc: dict[str, str] = {}

    # NCX (EPUB 2)
    for item in manifest.values():
        if "ncx" not in item["type"] and not item["href"].endswith(".ncx"):
            continue
        href = _resolve(opf_path, item["href"])
        if href not in names:
            continue
        try:
            root = ET.fromstring(_decode(zf.read(href)))
        except ET.ParseError:
            continue
        for navpoint in root.iter():
            if not navpoint.tag.endswith("navPoint"):
                continue
            label = None
            src = None
            for child in navpoint.iter():
                if child.tag.endswith("navLabel"):
                    for t in child.iter():
                        if t.tag.endswith("text") and t.text:
                            label = t.text.strip()
                if child.tag.endswith("content") and child.get("src"):
                    src = child.get("src")
            if label and src:
                toc.setdefault(_resolve(href, src), label)

    # HTML5 nav (EPUB 3)
    for item in manifest.values():
        if "nav" not in item["props"].split():
            continue
        href = _resolve(opf_path, item["href"])
        if href not in names:
            continue
        parser = _AnchorExtractor()
        try:
            parser.feed(_decode(zf.read(href)))
            parser.close()
        except Exception:
            continue
        for anchor_href, text in parser.anchors:
            toc.setdefault(_resolve(href, anchor_href), text)

    return toc


def read_book(path: str) -> Book:
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())

        # container.xml -> OPF path
        if CONTAINER_XML not in names:
            raise ValueError(f"{path}: not a valid EPUB (no container.xml)")
        croot = ET.fromstring(_decode(zf.read(CONTAINER_XML)))
        rootfile = croot.find(f"{CONTAINER_NS}rootfiles/{CONTAINER_NS}rootfile")
        if rootfile is None:
            raise ValueError(f"{path}: container.xml has no rootfile")
        opf_path = rootfile.get("full-path")
        if opf_path not in names:
            raise ValueError(f"{path}: OPF '{opf_path}' missing from archive")

        opf = ET.fromstring(_decode(zf.read(opf_path)))

        # metadata
        book = Book()
        t = opf.find(f"{OPF_NS}metadata/{DC_NS}title")
        if t is not None and t.text:
            book.title = t.text.strip()
        c = opf.find(f"{OPF_NS}metadata/{DC_NS}creator")
        if c is not None and c.text:
            book.author = c.text.strip()

        # manifest
        manifest: dict[str, dict] = {}
        manifest_el = opf.find(f"{OPF_NS}manifest")
        for item in (manifest_el if manifest_el is not None else []):
            iid = item.get("id")
            if not iid:
                continue
            manifest[iid] = {
                "href": item.get("href", ""),
                "type": item.get("media-type", ""),
                "props": item.get("properties", "") or "",
            }
        for iid, item in manifest.items():
            if "cover-image" in item["props"]:
                book.cover_href = _resolve(opf_path, item["href"])

        toc = _read_toc(zf, names, opf_path, manifest)

        # spine (linear only). Some generators (e.g. Ebook-lib, used by Novel
        # Studio) write an EMPTY spine — fall back to manifest document order.
        spine = opf.find(f"{OPF_NS}spine")
        itemrefs = list(spine) if spine is not None else []
        if itemrefs:
            items = []
            for itemref in itemrefs:
                idref = itemref.get("idref")
                if not idref or itemref.get("linear") == "no":
                    continue
                item = manifest.get(idref)
                if item and "html" in item["type"]:
                    items.append(item)
        else:
            items = [it for it in manifest.values()
                     if "html" in it["type"] and "nav" not in it["props"]]
        for item in items:
            href = _resolve(opf_path, item["href"])
            if href not in names:
                continue
            chapter = _read_xhtml(zf.read(href), href)
            if toc.get(href):
                chapter.title = toc[href]
            if chapter.paragraphs:
                book.chapters.append(chapter)

    return book


def _read_xhtml(data: bytes, href: str) -> Chapter:
    html = _decode(data)
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        # very malformed HTML: fall back to regex strip
        text = re.sub(r"<[^>]+>", " ", html)
        parser = _TextExtractor()
        for chunk in re.split(r"\n\s*\n", text):
            t = re.sub(r"\s+", " ", chunk).strip()
            if t:
                parser.paragraphs.append(t)

    title = parser.first_heading or href.rsplit("/", 1)[-1]
    return Chapter(title=title, paragraphs=parser.paragraphs)