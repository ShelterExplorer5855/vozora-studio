"""Importadores de guiones en TXT, Markdown (.md/.markdown) y SubRip (.srt)."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".srt"}

_SRT_TIMESTAMP_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})(?:\s+.*)?$"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ASS_TAG_RE = re.compile(r"\{\\[^}]+\}")
_MD_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|$)", re.DOTALL)
_MD_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_REF_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s+\S+.*$", re.MULTILINE)
_MD_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$", re.MULTILINE)
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_MD_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?")
_MD_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


@dataclass(frozen=True)
class SrtCue:
    """Entrada individual parseada de un archivo SubRip (.srt)."""

    index: int
    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True)
class ImportedDocument:
    """Resultado normalizado de importar un archivo TXT, Markdown o SRT."""

    text: str
    source_format: str
    source_name: str
    paragraph_count: int
    char_count: int
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    srt_cues: Tuple[SrtCue, ...] = field(default_factory=tuple)


def _normalize_newlines(raw: str) -> str:
    return raw.replace("\r\n", "\n").replace("\r", "\n")


def _clean_paragraphs(paragraphs: List[str]) -> str:
    cleaned = []
    for para in paragraphs:
        collapsed = re.sub(r"[ \t]+", " ", para).strip()
        if collapsed:
            cleaned.append(collapsed)
    return "\n\n".join(cleaned)


def parse_txt(raw_text: str, source_name: str = "inline.txt") -> ImportedDocument:
    """Normaliza texto plano preservando saltos de párrafo."""
    normalized = _normalize_newlines(raw_text).strip()
    raw_paragraphs = re.split(r"\n\s*\n+", normalized) if normalized else []
    paragraphs: List[str] = []
    for block in raw_paragraphs:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if lines:
            paragraphs.append(" ".join(lines))
    final_text = _clean_paragraphs(paragraphs)
    warnings: List[str] = []
    if not final_text:
        warnings.append("El archivo TXT no contiene texto narrable.")
    return ImportedDocument(
        text=final_text,
        source_format="txt",
        source_name=source_name,
        paragraph_count=len(paragraphs),
        char_count=len(final_text),
        warnings=tuple(warnings),
    )


def parse_markdown(raw_text: str, source_name: str = "inline.md") -> ImportedDocument:
    """Extrae texto narrable desde Markdown eliminando sintaxis visual no hablada."""
    warnings: List[str] = []
    text = _normalize_newlines(raw_text)

    if _MD_FRONTMATTER_RE.match(text):
        text = _MD_FRONTMATTER_RE.sub("", text, count=1)
        warnings.append("Se omitió frontmatter YAML del Markdown.")

    if _MD_FENCED_CODE_RE.search(text):
        text = _MD_FENCED_CODE_RE.sub("\n\n", text)
        warnings.append("Se omitieron bloques de código delimitados (```).")

    text = _MD_HTML_COMMENT_RE.sub("", text)
    text = _MD_IMAGE_RE.sub("", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _MD_REF_DEF_RE.sub("", text)
    text = _MD_HR_RE.sub("\n\n", text)

    paragraphs: List[str] = []
    current_lines: List[str] = []

    def _flush() -> None:
        if current_lines:
            joined = " ".join(current_lines).strip()
            if joined:
                paragraphs.append(joined)
            current_lines.clear()

    for raw_line in text.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            _flush()
            continue

        # Ignorar separadores de tabla Markdown (| --- | --- |)
        if re.match(r"^\|?[\s:|-]+\|?$", stripped) and "-" in stripped and "|" in stripped:
            continue

        heading_match = _MD_HEADING_RE.match(raw_line)
        if heading_match:
            _flush()
            heading_text = _strip_inline_markdown(heading_match.group(1))
            if heading_text:
                if heading_text[-1] not in ".!?…:;":
                    heading_text += "."
                paragraphs.append(heading_text)
            continue

        line = _MD_BLOCKQUOTE_RE.sub("", raw_line)
        is_list_item = bool(_MD_LIST_MARKER_RE.match(line))
        if is_list_item:
            _flush()
            line = _MD_LIST_MARKER_RE.sub("", line)

        cleaned_line = _strip_inline_markdown(line)
        if cleaned_line:
            if is_list_item:
                paragraphs.append(cleaned_line)
            else:
                current_lines.append(cleaned_line)

    _flush()
    final_text = _clean_paragraphs(paragraphs)
    if not final_text:
        warnings.append("El archivo Markdown no contiene texto narrable.")

    return ImportedDocument(
        text=final_text,
        source_format="markdown",
        source_name=source_name,
        paragraph_count=len(paragraphs),
        char_count=len(final_text),
        warnings=tuple(warnings),
    )


def _strip_inline_markdown(line: str) -> str:
    text = line.strip()
    # Quitar pipes de tablas manteniendo celdas separadas por coma.
    if text.startswith("|") and text.endswith("|"):
        cells = [cell.strip() for cell in text.strip("|").split("|") if cell.strip()]
        text = ", ".join(cells)
    # Código en línea, negritas, cursivas y tachado.
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    text = re.sub(r"(\*|_)(.*?)\1", r"\2", text)
    text = re.sub(r"~~(.*?)~~", r"\1", text)
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _timestamp_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(
    raw_text: str,
    source_name: str = "inline.srt",
    paragraph_gap_s: float = 1.5,
) -> ImportedDocument:
    """Parsea subtítulos SubRip (.srt) limpiando marcas y detectando párrafos por pausa."""
    warnings: List[str] = []
    normalized = _normalize_newlines(raw_text).lstrip("\ufeff").strip()
    if not normalized:
        return ImportedDocument(
            text="",
            source_format="srt",
            source_name=source_name,
            paragraph_count=0,
            char_count=0,
            warnings=("El archivo SRT está vacío.",),
        )

    blocks = re.split(r"\n\s*\n+", normalized)
    cues: List[SrtCue] = []
    skipped_blocks = 0

    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue

        ts_idx = None
        ts_match = None
        for idx, line in enumerate(lines[:2]):
            match = _SRT_TIMESTAMP_RE.match(line)
            if match:
                ts_idx = idx
                ts_match = match
                break

        if ts_idx is None or ts_match is None:
            skipped_blocks += 1
            continue

        cue_index = len(cues) + 1
        if ts_idx == 1 and lines[0].isdigit():
            cue_index = int(lines[0])

        start_s = _timestamp_to_seconds(*ts_match.groups()[:4])
        end_s = _timestamp_to_seconds(*ts_match.groups()[4:8])

        raw_caption_lines = lines[ts_idx + 1 :]
        cleaned_lines: List[str] = []
        for cap_line in raw_caption_lines:
            cleaned = _ASS_TAG_RE.sub("", cap_line)
            cleaned = _HTML_TAG_RE.sub("", cleaned)
            cleaned = html.unescape(cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            if cleaned:
                cleaned_lines.append(cleaned)

        caption_text = " ".join(cleaned_lines).strip()
        if caption_text:
            cues.append(
                SrtCue(
                    index=cue_index,
                    start_s=start_s,
                    end_s=end_s,
                    text=caption_text,
                )
            )

    if skipped_blocks:
        warnings.append(
            f"Se omitieron {skipped_blocks} bloque(s) sin marca de tiempo SRT válida."
        )

    paragraphs: List[str] = []
    current_parts: List[str] = []
    prev_end_s: Optional[float] = None

    for cue in cues:
        if prev_end_s is not None and (cue.start_s - prev_end_s) >= paragraph_gap_s:
            if current_parts:
                paragraphs.append(" ".join(current_parts))
                current_parts = []
        current_parts.append(cue.text)
        prev_end_s = cue.end_s

    if current_parts:
        paragraphs.append(" ".join(current_parts))

    final_text = _clean_paragraphs(paragraphs)
    if not final_text:
        warnings.append("No se extrajo texto narrable del archivo SRT.")

    return ImportedDocument(
        text=final_text,
        source_format="srt",
        source_name=source_name,
        paragraph_count=len(paragraphs),
        char_count=len(final_text),
        warnings=tuple(warnings),
        srt_cues=tuple(cues),
    )


def _read_text_with_fallback(path: Path) -> Tuple[str, Optional[str]]:
    raw_bytes = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return raw_bytes.decode(encoding), None
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("latin-1"), "Archivo decodificado usando fallback latin-1."


def import_document(
    file_path: Path | str,
    *,
    explicit_format: Optional[str] = None,
    srt_paragraph_gap_s: float = 1.5,
) -> ImportedDocument:
    """Importa un archivo TXT, Markdown o SRT desde disco."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo a importar: {path}")

    fmt = (explicit_format or path.suffix).lower().lstrip(".")
    if fmt in {"md", "markdown"}:
        normalized_fmt = "markdown"
    elif fmt == "txt":
        normalized_fmt = "txt"
    elif fmt == "srt":
        normalized_fmt = "srt"
    else:
        raise ValueError(
            f"Formato de archivo no soportado: '{path.suffix}'. "
            "Formatos admitidos: .txt, .md, .markdown, .srt"
        )

    raw_text, encoding_warning = _read_text_with_fallback(path)
    if normalized_fmt == "txt":
        doc = parse_txt(raw_text, source_name=path.name)
    elif normalized_fmt == "markdown":
        doc = parse_markdown(raw_text, source_name=path.name)
    else:
        doc = parse_srt(
            raw_text,
            source_name=path.name,
            paragraph_gap_s=srt_paragraph_gap_s,
        )

    if encoding_warning:
        return ImportedDocument(
            text=doc.text,
            source_format=doc.source_format,
            source_name=doc.source_name,
            paragraph_count=doc.paragraph_count,
            char_count=doc.char_count,
            warnings=(encoding_warning, *doc.warnings),
            srt_cues=doc.srt_cues,
        )
    return doc
